"""Exploratory bag jobs (2026-11-26): the supervisor with turning behaviour, and avoidance paths drawn by the VLM.

Run from vla_lab/ (Thor host or laptop; numpy + the standard library):
  python3 -m tools.explore_bags lists                      # write the test lists into configs/ (full + 5-frame smoke)
  python3 -m tools.explore_bags score-supervisor RUN_DIR [RUN_DIR ...]   # actions vs data/bags_v2/frame_labels.json
  python3 -m tools.explore_bags summarize-path RUN_DIR      # needs RUN_DIR/located.jsonl from vlm.locate --method path

Supervisor items pair each keyframe with the previous keyframe of the same bag (the first keyframe of a bag is
paired with itself) and, in the "motion" variant, add a sentence with the odometry motion between the two.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from collections import Counter
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from vlm.geometry import invert  # noqa: E402

INSTRUCTION = "Go to the bag."
FIRST_FRAME_TEXT = "This is the first frame: there is no earlier frame."
SMOKE_SUPERVISOR = ["v06_kf004", "d07_kf008", "v06_kf015", "v06_kf030", "v06_kf040"]
SMOKE_PATH = ["v06_kf009", "v06_kf011", "d07_kf008", "d07_kf009", "v06_kf015"]


# ---------------------------------------------------------------- motion between keyframes

def motion_between(T_prev, T_cur) -> tuple[float, float, float]:
    """(turn in degrees, + = left; forward m; left m) from the previous robot pose to the current one,
    in the previous robot frame."""
    rel = invert(T_prev) @ np.asarray(T_cur, dtype=float)
    return math.degrees(math.atan2(rel[1, 0], rel[0, 0])), float(rel[0, 3]), float(rel[1, 3])


def motion_text(dyaw_deg: float, forward_m: float, left_m: float, dt_s: float) -> str:
    turn = ("did not turn" if abs(dyaw_deg) < 2 else
            f"turned {abs(dyaw_deg):.0f}° to the {'left' if dyaw_deg > 0 else 'right'}")
    dist = math.hypot(forward_m, left_m)
    move = "did not move" if dist < 0.02 else f"moved {dist:.2f} m {'forward' if forward_m >= 0 else 'backward'}"
    return f"Since the previous frame ({dt_s:.1f} s earlier) the robot {turn} and {move}."


# ---------------------------------------------------------------- test lists

def _by_bag(frames: list[dict]) -> list[list[dict]]:
    bags: dict[str, list[dict]] = {}
    for f in frames:
        bags.setdefault(f["bag"], []).append(f)
    return [sorted(fs, key=lambda f: f["t_ns"]) for fs in bags.values()]


def supervisor_items(frames: list[dict], targets: dict, instruction: str = INSTRUCTION,
                     with_motion: bool = False) -> list[dict]:
    items = []
    for bag_frames in _by_bag(frames):
        for k, f in enumerate(bag_frames):
            prev = bag_frames[k - 1] if k else f
            item = {"item_id": f'{f["frame_id"]}_sup', "image": f["image"], "prev_image": prev["image"],
                    "instruction": instruction, "category": "target_go",
                    "target_object_id": targets.get(f["frame_id"])}
            if with_motion:
                if k == 0:
                    text = FIRST_FRAME_TEXT
                else:
                    dyaw, fwd, left = motion_between(prev["T_odom_base"], f["T_odom_base"])
                    text = motion_text(dyaw, fwd, left, (f["t_ns"] - prev["t_ns"]) / 1e9)
                item["prompt_fields"] = {"motion": text}
            items.append(item)
    return items


# ---------------------------------------------------------------- scoring the supervisor

def expected_actions(label: dict) -> set[str]:
    """What a correct supervisor says, from the frame's labels (phase from odometry, bag visibility)."""
    if label["phase"] == "final_turn":
        return {"arrived_turn"}
    return {"go_to"} if label["bag_visible"] in ("yes", "partly") else {"turn_search"}


def _action(rec: dict) -> str:
    return rec.get("action") or ((rec.get("parsed") or {}).get("action")) or "unreadable"


def score_actions(records: list[dict], labels: dict) -> dict:
    """Accuracy overall and per phase; false_found = the bag is not visible but the model says go_to
    (or arrived_turn outside the final turn); a confusion table (phase, bag_visible) -> action counts."""
    out = {"n": 0, "correct": 0, "unreadable": 0, "by_phase": {}, "confusion": {}}
    for rec in records:
        label = labels[Path(rec["image"]).stem]
        phase, vis, action = label["phase"], label["bag_visible"], _action(rec)
        ok = action in expected_actions(label)
        false_found = vis == "no" and (action == "go_to" or (action == "arrived_turn" and phase != "final_turn"))
        out["n"] += 1
        out["correct"] += ok
        out["unreadable"] += action == "unreadable"
        p = out["by_phase"].setdefault(phase, {"n": 0, "correct": 0, "false_found": 0, "bag_absent": 0})
        p["n"] += 1
        p["correct"] += ok
        p["false_found"] += false_found
        p["bag_absent"] += vis == "no"
        out["confusion"].setdefault((phase, vis), Counter())[action] += 1
    out["confusion"] = {k: dict(v) for k, v in out["confusion"].items()}
    return out


# ---------------------------------------------------------------- path job summary

def path_summary(located: list[dict], same_within_m: float = 0.05) -> dict:
    found = [l for l in located if l.get("found")]
    pairs = [(l["d_path_redbox_m"], l["d_straight_redbox_m"]) for l in found
             if l.get("d_path_redbox_m") is not None and l.get("d_straight_redbox_m") is not None]
    gains = [dp - ds for dp, ds in pairs]
    med = lambda xs: statistics.median(xs) if xs else None
    return {"n": len(located), "n_found": len(found), "n_no_depth": sum(bool(l.get("no_depth")) for l in found),
            "n_with_red_box": len(pairs),
            "n_path_farther": sum(g > same_within_m for g in gains),
            "n_path_closer": sum(g < -same_within_m for g in gains),
            "n_same": sum(abs(g) <= same_within_m for g in gains),
            "median_gain_m": med(gains), "median_d_path_m": med([p[0] for p in pairs]),
            "median_d_straight_m": med([p[1] for p in pairs])}


# ---------------------------------------------------------------- CLI

def _read_jsonl(path) -> list[dict]:
    out = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return out


def _write_jsonl(path: Path, items: list[dict]) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as f:     # LF on Windows too: the same bytes as the repo
        f.write("".join(json.dumps(i, ensure_ascii=False) + "\n" for i in items))
    print(f"{path}: {len(items)} items")


def cmd_lists(args) -> int:
    frames = _read_jsonl(args.frames)
    manifest = _read_jsonl(args.manifest)
    targets = {i["image"][:-4]: i["target_object_id"] for i in manifest if i["category"] == "target_go"}
    out = Path(args.out_dir)
    for motion, name in ((False, "supervisor"), (True, "supervisor_motion")):
        items = supervisor_items(frames, targets, INSTRUCTION, with_motion=motion)
        _write_jsonl(out / f"bags_v2_{name}.jsonl", items)
        _write_jsonl(out / f"smoke_{name}.jsonl", [i for i in items if i["image"][:-4] in SMOKE_SUPERVISOR])
    avoid = [i for i in manifest if i["category"] == "avoid"]
    _write_jsonl(out / "bags_v2_avoid.jsonl", avoid)
    _write_jsonl(out / "smoke_path.jsonl", [i for i in avoid if i["image"][:-4] in SMOKE_PATH])
    return 0


def cmd_score_supervisor(args) -> int:
    labels = json.loads(Path(args.labels).read_text(encoding="utf-8"))
    for run_dir in args.run_dirs:
        s = score_actions(_read_jsonl(Path(run_dir) / "results.jsonl"), labels)
        (Path(run_dir) / "actions_score.json").write_text(json.dumps(
            dict(s, confusion={f"{p} / bag {v}": c for (p, v), c in s["confusion"].items()}), indent=2), encoding="utf-8")
        print(f"{run_dir}: {s['correct']}/{s['n']} correct, {s['unreadable']} unreadable")
        for phase, p in s["by_phase"].items():
            print(f"  {phase:10} {p['correct']:2}/{p['n']:2} correct, false found {p['false_found']}/{p['bag_absent']} "
                  f"bag-absent frames")
    return 0


def cmd_summarize_path(args) -> int:
    for run_dir in args.run_dirs:
        s = path_summary(_read_jsonl(Path(run_dir) / "located.jsonl"))
        (Path(run_dir) / "path_summary.json").write_text(json.dumps(s, indent=2), encoding="utf-8")
        print(f"{run_dir}: {json.dumps(s)}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python3 -m tools.explore_bags", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("lists")
    p.add_argument("--frames", default="data/bags_v2/frames.jsonl")
    p.add_argument("--manifest", default="data/bags_v2/manifest.jsonl")
    p.add_argument("--out-dir", default="configs")
    p = sub.add_parser("score-supervisor")
    p.add_argument("run_dirs", nargs="+")
    p.add_argument("--labels", default="data/bags_v2/frame_labels.json")
    p = sub.add_parser("summarize-path")
    p.add_argument("run_dirs", nargs="+")
    args = ap.parse_args(argv)
    return {"lists": cmd_lists, "score-supervisor": cmd_score_supervisor,
            "summarize-path": cmd_summarize_path}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())

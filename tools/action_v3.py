"""Master-prompt tests on data/action_v3: "go to X and do a motion on arrival" (2026-12-08).

Run from vla_lab/ (Thor host or laptop):
  python3 -m tools.action_v3 lists                    # configs/action_v3_m2.jsonl (+ {phase}), smoke lists (3 frames)
  python3 -m tools.action_v3 score --run M0=DIR --run M1=DIR --run M1-open=DIR --run M2=DIR [--out FILE.json]

Scores: search (found on visible frames, false found on not-visible ones, stop-point distance against M0),
the motion on arrival against expected_action (incl. "unsupported") next to plain keyword matching, and for M2's
"arrived" frames whether the object point lies inside the labelled box and has depth.
Label fields read from data/action_v3: frame_labels.json {frame_id: {"phase", <visibility>}}, manifest items with
"expected_action" and "target_object_id", objects.json boxes. The visibility key is the first of VISIBLE_KEYS found.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from vlm.actions import keyword_baseline, load_actions  # noqa: E402

VISIBLE_KEYS = ("target_visible", "object_visible", "visible", "redbox_visible", "bag_visible")


def _found(rec) -> bool:
    return bool(rec.get("parsed") and rec["parsed"].get("found"))


def score_search(recs: list[dict], visible: dict) -> dict:
    s = Counter(n_visible=0, found_visible=0, n_absent=0, false_found=0, unreadable=0)
    for r in recs:
        if r["item_id"] not in visible:
            continue
        s["unreadable"] += r.get("parsed") is None
        if visible[r["item_id"]]:
            s["n_visible"] += 1
            s["found_visible"] += _found(r)
        else:
            s["n_absent"] += 1
            s["false_found"] += _found(r)
    return dict(s)


def score_actions(recs: list[dict], expected: dict) -> dict:
    out = {"n": 0, "correct": 0, "by_expected": {}, "confusion": {}}
    for r in recs:
        exp = expected.get(r["item_id"])
        if exp is None:
            continue
        got = r.get("robot_action") or "unreadable"
        ok = got == exp
        out["n"] += 1
        out["correct"] += ok
        b = out["by_expected"].setdefault(exp, {"n": 0, "correct": 0})
        b["n"] += 1
        b["correct"] += ok
        out["confusion"].setdefault(exp, Counter())[got] += 1
    out["confusion"] = {k: dict(v) for k, v in out["confusion"].items()}
    return out


def score_keyword(items: list[dict], expected: dict, actions: dict) -> dict:
    recs = [{"item_id": i["item_id"], "robot_action": keyword_baseline(i["instruction"], actions)} for i in items]
    return score_actions(recs, expected)


def stop_distances(loc_a: dict, loc_b: dict) -> dict:
    d = [math.hypot(loc_a[k]["stop_base"][0] - loc_b[k]["stop_base"][0], loc_a[k]["stop_base"][1] - loc_b[k]["stop_base"][1])
         for k in loc_a if k in loc_b and loc_a[k].get("stop_base") and loc_b[k].get("stop_base")]
    return {"n": len(d), "median_m": statistics.median(d) if d else None,
            "p90_m": sorted(d)[max(int(0.9 * len(d)) - 1, 0)] if d else None, "max_m": max(d) if d else None}


def arrival_points(recs: dict, locs: dict, boxes: dict, arrived_ids: list[str]) -> dict:
    s = Counter(n_arrived=0, found=0, inside_box=0, with_depth=0)
    for iid in arrived_ids:
        r = recs.get(iid)
        if r is None:
            continue
        s["n_arrived"] += 1
        if not _found(r):
            continue
        s["found"] += 1
        p, b = r.get("point_px"), boxes.get(iid)
        s["inside_box"] += bool(p and b and b[0] <= p[0] <= b[2] and b[1] <= p[1] <= b[3])
        loc = locs.get(iid) or {}
        s["with_depth"] += loc.get("no_depth") is False and loc.get("depth_m") is not None
    return dict(s)


def pick_best(scores: dict) -> str:
    """The run with the best motion accuracy; ties broken by search quality (found on visible - false found)."""
    def key(name):
        s = scores[name]
        a = s.get("action") or {"correct": 0, "n": 1}
        return (a["correct"] / max(a["n"], 1), s["search"]["found_visible"] - s["search"]["false_found"])
    return max(scores, key=key)


def half_items(items: list[dict]) -> list[dict]:
    """Every second keyframe (kf000, kf002, ...), all instructions of each."""
    import re
    keep = lambda i: int(re.search(r"kf(\d+)", Path(i["image"]).stem).group(1)) % 2 == 0
    return [i for i in items if keep(i)]


def phase_items(items: list[dict], labels: dict) -> list[dict]:
    """Manifest items with prompt_fields {"phase": ...} from the frame labels (for M2's {phase} slot)."""
    return [dict(i, prompt_fields={**(i.get("prompt_fields") or {}), "phase": labels[Path(i["image"]).stem]["phase"]})
            for i in items]


# ---------------------------------------------------------------- CLI

def _read_jsonl(path) -> list[dict]:
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def _write_jsonl(path: Path, items: list[dict]) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("".join(json.dumps(i, ensure_ascii=False) + "\n" for i in items))
    print(f"{path}: {len(items)} items")


def _visible(label: dict) -> bool:
    key = next((k for k in VISIBLE_KEYS if k in label), None)
    if key is None:
        raise SystemExit(f"no visibility key ({VISIBLE_KEYS}) in frame label {label}")
    v = label[key]
    return v in ("yes", "partly") if isinstance(v, str) else bool(v)


def cmd_lists(args) -> int:
    data = Path(args.data)
    items = _read_jsonl(data / "manifest.jsonl")
    labels = json.loads((data / "frame_labels.json").read_text(encoding="utf-8"))
    out = Path(args.out_dir)
    m2 = phase_items(items, labels)
    _write_jsonl(out / "action_v3_m2.jsonl", m2)
    _write_jsonl(out / "action_v3_half.jsonl", half_items(items))
    _write_jsonl(out / "action_v3_m2_half.jsonl", half_items(m2))
    # smoke: 3 frames - target visible while approaching, not visible, arrived
    stem = lambda i: Path(i["image"]).stem
    pick = []
    for want in (lambda l: l["phase"] != "arrived" and _visible(l), lambda l: not _visible(l),
                 lambda l: l["phase"] == "arrived"):
        f = next((stem(i) for i in items if want(labels[stem(i)]) and stem(i) not in pick), None)
        if f:
            pick.append(f)
    print("smoke frames:", pick)
    _write_jsonl(out / "smoke_action_v3.jsonl", [i for i in items if stem(i) in pick])
    _write_jsonl(out / "smoke_action_v3_m2.jsonl", [i for i in m2 if stem(i) in pick])
    return 0


def cmd_score(args) -> int:
    data = Path(args.data)
    items = _read_jsonl(data / "manifest.jsonl")
    labels = json.loads((data / "frame_labels.json").read_text(encoding="utf-8"))
    objects = json.loads((data / "objects.json").read_text(encoding="utf-8"))["images"]
    boxes_by_id = {o["object_id"]: o["bbox_px"] for v in objects.values() for o in v}
    stem = lambda i: Path(i["image"]).stem
    visible = {i["item_id"]: i.get("target_object_id") is not None for i in items}   # null target = not in view
    expected = {i["item_id"]: i["expected_action"] for i in items if "expected_action" in i}
    boxes = {i["item_id"]: boxes_by_id.get(i.get("target_object_id")) for i in items}
    arrived = [i["item_id"] for i in items if labels[stem(i)].get("phase") == "arrived"]
    actions = load_actions(args.actions)
    runs = dict(r.split("=", 1) for r in args.run)
    result = {"keyword_baseline": score_keyword(items, expected, actions), "runs": {}}
    locs = {}
    for name, d in runs.items():
        recs = _read_jsonl(Path(d) / "results.jsonl")
        loc_path = Path(d) / "located.jsonl"
        locs[name] = {l["item_id"]: l for l in _read_jsonl(loc_path)} if loc_path.is_file() else {}
        r = {"search": score_search(recs, visible), "no_depth": sum(bool(l.get("no_depth")) for l in locs[name].values())}
        if any("robot_action" in x for x in recs):
            r["action"] = score_actions(recs, expected)
        if name.startswith("M2"):
            r["arrival_points"] = arrival_points({x["item_id"]: x for x in recs}, locs[name], boxes, arrived)
        lat = sorted(x["latency_s"] for x in recs)
        r["median_latency_s"] = lat[len(lat) // 2] if lat else None
        result["runs"][name] = r
    ref = args.ref or ("M0" if "M0" in locs else next(iter(runs)))
    for name in runs:
        if name != ref and ref in locs:
            approach = {k: v for k, v in locs[name].items() if v.get("method") == "B"}
            result["runs"][name]["stop_vs_" + ref] = stop_distances(approach, locs[ref])
    text = json.dumps(result, indent=2)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    print(text)
    return 0


# ---------------------------------------------------------------- prompts-and-results page

PROMPT_INFO = {
    "M0": ("point_floor_v1.txt", "The deployed prompt B (floor point, avoid paragraph). No motion."),
    "M1": ("master_action_v1.txt", "B's find-and-stop paragraph, plus a motion paragraph with the list of robot motions."),
    "M1-open": ("master_action_open_v1.txt", "Like M1 but without a list: the model describes the motion in its own words, "
                                             "and our alias code maps it afterwards."),
    "M2": ("master_action_phase_v1.txt", "Like M1, plus the robot's phase. Approach: floor stop point + on_arrival. "
                                         "Arrived: a point on the object (the motion centre) + action."),
    "M1-strict": ("master_action_strict_v1.txt", "M1 with the stricter rule: only if sure; a wrong found is worse."),
    "M1-object": ("master_action_object_v1.txt", "M1, but the point goes on the object itself instead of the floor."),
    "M1-aliases": ("master_action_aliases_v1.txt", "M1, but the list also shows each motion's other names."),
    "M2-strict": ("master_action_phase_strict_v1.txt", "M2 with the stricter rule."),
}


def _base_name(run_name: str) -> str:
    for suffix in ("-think", "-27b"):
        if run_name.endswith(suffix):
            return run_name[: -len(suffix)]
    return run_name


def _filled(text: str, actions: dict) -> str:
    from vlm.actions import actions_alias_slot_text, actions_slot_text
    return text.replace("{actions_aliases}", actions_alias_slot_text(actions)).replace("{actions}", actions_slot_text(actions))


def _sentences(text: str) -> list[str]:
    import re
    return [s.strip() for s in re.split(r"(?<=[.:])\s+|\n", text) if s.strip()]


def prompts_html(score: dict, actions: dict, prompts_dir: str = "prompts", title: str = "action_v3 prompts and results") -> str:
    import difflib
    import html as h
    e = h.escape
    runs = score["runs"]
    frac = lambda c, n: f"{c}/{n}"
    rows, by_exp = [], []
    cols = ["motion correct", "unsupported right", "found (visible)", "false found (not visible)", "no depth",
            "arrived point in box", "stop vs ref, median"]
    vals = {}
    for name, r in runs.items():
        a, s = r.get("action") or {}, r["search"]
        ap = r.get("arrival_points")
        sv = next((v for k, v in r.items() if k.startswith("stop_vs_")), None)
        un = (a.get("by_expected") or {}).get("unsupported")
        vals[name] = [(a.get("correct"), a.get("n")), (un and un["correct"], un and un["n"]),
                      (s["found_visible"], s["n_visible"]), (s["false_found"], s["n_absent"]), (r.get("no_depth"), None),
                      (ap and ap["inside_box"], ap and ap["n_arrived"]),
                      (sv and sv.get("median_m"), None)]
    best = {}
    for j in range(len(cols)):
        nums = [v[j][0] for v in vals.values() if v[j][0] is not None]
        if nums:
            best[j] = min(nums) if j in (3, 4, 6) else max(nums)
    for name, v in vals.items():
        cells = []
        for j, (c, n) in enumerate(v):
            text = "–" if c is None else (f"{c:.2f} m" if j == 6 else (frac(c, n) if n is not None else str(c)))
            mark = ' class="best"' if (c is not None and best.get(j) == c) else ""
            cells.append(f"<td{mark}>{e(text)}</td>")
        links = f'<a href="{e(name)}.html">page</a> · <a href="{e(name)}.mp4">video</a>'
        rows.append(f"<tr><th>{e(name)}</th>{''.join(cells)}<td>{links}</td></tr>")
        be = (runs[name].get("action") or {}).get("by_expected") or {}
        by_exp.append(f"<tr><th>{e(name)}</th>" + "".join(
            f"<td>{e(frac(be[k]['correct'], be[k]['n']))}</td>" if k in be else "<td>–</td>"
            for k in ("circle", "star", "snake", "none", "unsupported")) + "</tr>")
    kb = score.get("keyword_baseline") or {}
    if kb:
        rows.append(f"<tr class=\"kb\"><th>keyword baseline</th><td>{e(frac(kb['correct'], kb['n']))}</td>"
                    + "<td>–</td>" * (len(cols) - 1) + "<td></td></tr>")
    m1_text = (Path(prompts_dir) / PROMPT_INFO["M1"][0]).read_text(encoding="utf-8") if (Path(prompts_dir) / PROMPT_INFO["M1"][0]).is_file() else ""
    blocks, seen = [], set()
    for name in list(runs) + [n for n in PROMPT_INFO if n not in runs]:
        base = _base_name(name)
        if base in seen or base not in PROMPT_INFO:
            continue
        seen.add(base)
        file, what = PROMPT_INFO[base]
        p = Path(prompts_dir) / file
        if not p.is_file():
            continue
        text = p.read_text(encoding="utf-8")
        diff = ""
        if base != "M1" and m1_text:
            lines = [l for l in difflib.ndiff(_sentences(m1_text), _sentences(text)) if l[:2] in ("- ", "+ ")]
            diff = ('<details><summary>Difference from M1</summary><pre class="diff">'
                    + "".join(f'<span class="{"del" if l[0] == "-" else "add"}">{e(l)}</span>\n' for l in lines)
                    + "</pre></details>")
        used = [n for n in runs if _base_name(n) == base]
        blocks.append(f'<div class="prompt"><h3>{e(base)} <span class="file">prompts/{e(file)}</span></h3>'
                      f'<p>{e(what)}</p>{("<p class=used>runs: " + e(", ".join(used)) + "</p>") if used else ""}'
                      f'{diff}<details open><summary>Full text (as the model sees it; {{instruction}} and {{phase}} are '
                      f'filled per item)</summary><pre>{e(_filled(text, actions))}</pre></details></div>')
    css = ("body{font-family:Arial,sans-serif;font-size:14px;margin:16px 30px;color:#222;max-width:1200px}"
           "table{border-collapse:collapse;margin:8px 0 18px}td,th{border:1px solid #ccc;padding:4px 10px;text-align:left}"
           "td.best{background:#d8f5d8;font-weight:bold}tr.kb{color:#666}.prompt{border:1px solid #bbb;padding:8px 12px;"
           "margin:12px 0}.file{font-weight:normal;color:#666;font-size:13px}pre{white-space:pre-wrap;background:#f7f7f7;"
           "padding:8px}.diff .del{color:#b00}.diff .add{color:#070}.used{color:#555}")
    head = "".join(f"<th>{e(c)}</th>" for c in cols)
    return (f'<!DOCTYPE html><html><head><meta charset="utf-8"><title>{e(title)}</title><style>{css}</style></head><body>'
            f"<h2>{e(title)}</h2><p>Qwen3.5-9B unless the run name says otherwise. 558 items = 62 keyframes × 9 "
            f"instructions (target: the red box; 216 items without the box in view; 99 'arrived' items). "
            f"Green = best in the column.</p>"
            f"<table><tr><th>prompt</th>{head}<th>look</th></tr>{''.join(rows)}</table>"
            f"<h3>Motion correct, by expected motion</h3><table><tr><th>prompt</th><th>circle</th><th>star</th>"
            f"<th>snake</th><th>none</th><th>unsupported</th></tr>{''.join(by_exp)}</table>"
            f"<h2>The prompts</h2>{''.join(blocks)}</body></html>")


def cmd_prompts_html(args) -> int:
    score = json.loads(Path(args.score).read_text(encoding="utf-8"))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(prompts_html(score, load_actions(args.actions), args.prompts), encoding="utf-8")
    print(out)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python3 -m tools.action_v3", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("lists")
    p.add_argument("--data", default="data/action_v3")
    p.add_argument("--out-dir", default="configs")
    p = sub.add_parser("score")
    p.add_argument("--data", default="data/action_v3")
    p.add_argument("--actions", default="configs/actions.json")
    p.add_argument("--run", action="append", required=True, metavar="NAME=RUN_DIR")
    p.add_argument("--out", default=None)
    p.add_argument("--ref", default=None, help="run to compare stop points with (default M0, else the first run)")
    p = sub.add_parser("prompts-html", help="one page: the prompts, their differences and the score table")
    p.add_argument("--score", required=True)
    p.add_argument("--actions", default="configs/actions.json")
    p.add_argument("--prompts", default="prompts")
    p.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    return {"lists": cmd_lists, "score": cmd_score, "prompts-html": cmd_prompts_html}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())

"""Score recorded grounding runs against the frozen test list.

Library: center_in_box, iou, score_item, summarize, load_results.

CLI (refuses to score unless data/FROZEN.md's sha256s match the data files and each run's
config.json names the frozen manifest_sha256; also refuses duplicate (item_id, seed) answers):
    python3 -m eval.score RUN_DIR [RUN_DIR...] --objects data/objects.json \
        --manifest data/manifest.jsonl --out reports/eval/<name>/ [--images data/images]
writes <out>/metrics.json, <out>/summary.md and
<out>/overlays/<item_id>_<model>_<mode>_s<seed>.png (green = correct box, red = predicted box).

Scoring rule (plan, Global Constraints): a present target is correct iff the answer parsed,
found is true and the centre of the predicted pixel box lies inside the correct box (edges
count as inside); a predicted box with zero width or height is a miss. An absent target is correct iff the answer parsed and found is false.
Any answer cut off by the token limit (finish_reason "length") is "truncated" and incorrect,
whether or not a box could be read from it; other unparsed answers are "parse_fail".
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

OUTCOMES = ("hit", "miss", "missed_detection", "true_reject", "false_alarm", "parse_fail", "truncated")
CORRECT_OUTCOMES = {"hit", "true_reject"}
CATEGORY_ORDER = ("direct", "appearance", "spatial", "similar", "paraphrase", "absent")


class ScoreError(Exception):
    """The inputs can't be scored as they are: unfrozen data, foreign items, a broken file."""


# ---------------------------------------------------------------- geometry

def center_in_box(pred: list[float], gt: list[float]) -> bool:
    """True if the centre of pred lies inside gt; the boundary counts as inside."""
    cx = (pred[0] + pred[2]) / 2
    cy = (pred[1] + pred[3]) / 2
    return gt[0] <= cx <= gt[2] and gt[1] <= cy <= gt[3]


def iou(a: list[float], b: list[float]) -> float:
    """Intersection over union of two [x1, y1, x2, y2] boxes (0.0 if both are empty)."""
    inter = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


# ---------------------------------------------------------------- one answer

def _result(outcome: str, iou_value: float | None = None) -> dict:
    return {"outcome": outcome, "correct": outcome in CORRECT_OUTCOMES, "iou": iou_value}


def score_item(rec: dict, gt_box: list[float] | None) -> dict:
    """Score one results.jsonl record; gt_box is None when the target is absent.

    Uses the record's bbox_px (pixel box, already reordered and clamped by the runner),
    never parsed.bbox, which is in the model's own coordinates.
    """
    if rec.get("finish_reason") == "length":
        return _result("truncated")
    parsed = rec.get("parsed")
    if parsed is None:
        return _result("parse_fail")
    found = bool(parsed.get("found"))
    if gt_box is None:
        return _result("false_alarm" if found else "true_reject")
    if not found:
        return _result("missed_detection")
    pred = rec.get("bbox_px")
    if pred is None:
        return _result("miss")
    if pred[2] <= pred[0] or pred[3] <= pred[1]:
        return _result("miss", 0.0)  # zero area (e.g. clamped to a line on the image edge): not a detection
    return _result("hit" if center_in_box(pred, gt_box) else "miss", iou(pred, gt_box))


# ---------------------------------------------------------------- summary

def _ratio(num: int, den: int) -> float | None:
    return num / den if den else None


def _quantile(values: list[float], q: float) -> float | None:
    """Linear interpolation between closest ranks (numpy's default); None for no values."""
    if not values:
        return None
    s = sorted(values)
    pos = (len(s) - 1) * q
    lo, hi = math.floor(pos), math.ceil(pos)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def _consistency(rows: list[dict]) -> float | None:
    """Share of items whose `correct` is the same for every seed, over items with 2+ seeds."""
    by_item: dict[str, dict] = defaultdict(dict)
    for r in rows:
        by_item[r["item_id"]][r["seed"]] = r["correct"]
    multi = [seeds for seeds in by_item.values() if len(seeds) >= 2]
    if not multi:
        return None
    return sum(len(set(seeds.values())) == 1 for seeds in multi) / len(multi)


def _metrics(rows: list[dict]) -> dict:
    counts = {o: 0 for o in OUTCOMES}
    for r in rows:
        counts[r["outcome"]] += 1
    present = [r for r in rows if r["category"] != "absent"]
    absent = [r for r in rows if r["category"] == "absent"]
    hits = [r for r in present if r["outcome"] == "hit"]
    n_correct = sum(1 for r in rows if r["correct"])
    n_reject = sum(1 for r in absent if r["outcome"] == "true_reject")
    latencies = [r["latency_s"] for r in rows if r.get("latency_s") is not None]
    tokens = [r["n_output_tokens"] for r in rows if r.get("n_output_tokens") is not None]
    return {
        "n": len(rows),
        "n_items": len({r["item_id"] for r in rows}),
        "seeds": sorted({r["seed"] for r in rows}),
        "n_correct": n_correct,
        "accuracy": _ratio(n_correct, len(rows)),
        "n_present": len(present),
        "n_hit": len(hits),
        "hit_rate": _ratio(len(hits), len(present)),
        "n_absent": len(absent),
        "n_true_reject": n_reject,
        "rejection_rate": _ratio(n_reject, len(absent)),
        "mean_iou_hits": statistics.fmean(r["iou"] for r in hits) if hits else None,
        "parse_fail": counts["parse_fail"],
        "truncated": counts["truncated"],
        "outcomes": counts,
        "latency_s_median": _quantile(latencies, 0.5),
        "latency_s_p90": _quantile(latencies, 0.9),
        "output_tokens_median": _quantile(tokens, 0.5),
        "consistency": _consistency(rows),
    }


def _category_key(category: str) -> tuple:
    return (CATEGORY_ORDER.index(category), "") if category in CATEGORY_ORDER else (len(CATEGORY_ORDER), category)


def summarize(scored: list[dict]) -> dict:
    """Metrics per (model, mode), keyed "<model>_<mode>", overall and per category.

    Each scored row needs: model, mode, category, item_id, seed, outcome, correct, iou,
    latency_s, n_output_tokens. Category "absent" marks an absent target.
    """
    groups: dict[tuple, list] = defaultdict(list)
    for r in scored:
        groups[(r["model"], r["mode"])].append(r)
    out = {}
    for (model, mode), rows in sorted(groups.items()):
        by_cat: dict[str, list] = defaultdict(list)
        for r in rows:
            by_cat[r["category"]].append(r)
        out[f"{model}_{mode}"] = {
            "model": model,
            "mode": mode,
            "overall": _metrics(rows),
            "by_category": {c: _metrics(by_cat[c]) for c in sorted(by_cat, key=_category_key)},
        }
    return out


# ---------------------------------------------------------------- inputs

def load_results(path) -> tuple[list[dict], int]:
    """Read results.jsonl. Returns (records, number of broken lines skipped).

    A run interrupted mid-write leaves a half-written line; after --resume that line
    sits in the middle of the file and the answer was recorded again below it. Broken
    lines are skipped wherever they are, and the count is reported with the run.
    """
    records, n_broken = [], 0
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            n_broken += 1
    return records, n_broken


_HEX64 = re.compile(r"\b[0-9a-fA-F]{64}\b")


def _sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check_frozen(frozen_path, *data_paths) -> dict[str, str]:
    """Check each data file's sha256 against FROZEN.md; return {file name: sha256}.

    FROZEN.md gives each hash as a 64-hex string on a line that names the file
    (e.g. "- objects.json sha256: <hex>" or sha256sum's "<hex>  data/objects.json").
    """
    frozen_path = Path(frozen_path)
    if not frozen_path.is_file():
        raise ScoreError(f"{frozen_path} not found: the test list has not been frozen")
    lines = frozen_path.read_text(encoding="utf-8").splitlines()
    hashes = {}
    for path in data_paths:
        name = Path(path).name
        recorded = {h.lower() for line in lines if name in line for h in _HEX64.findall(line)}
        if len(recorded) != 1:
            raise ScoreError(f"{frozen_path} must give exactly one sha256 for {name} on a line that "
                             f"names the file; found {len(recorded)}")
        actual = _sha256(path)
        if actual not in recorded:
            raise ScoreError(f"{name} changed after it was frozen: sha256 is {actual}, "
                             f"{frozen_path.name} has {recorded.pop()}")
        hashes[name] = actual
    return hashes


def load_test_list(objects_path, manifest_path) -> tuple[dict, dict]:
    """Returns ({item_id: manifest item}, {item_id: correct pixel box or None if absent})."""
    objects = json.loads(Path(objects_path).read_text(encoding="utf-8"))
    boxes = {o["object_id"]: o["bbox_px"] for objs in objects["images"].values() for o in objs}
    items = {}
    for line in Path(manifest_path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            item = json.loads(line)
            items[item["item_id"]] = item
    gt = {i: (boxes[it["target_object_id"]] if it["target_object_id"] else None) for i, it in items.items()}
    return items, gt


def _scored_row(rec: dict, item: dict, gt_box: list[float] | None) -> dict:
    row = {k: rec.get(k) for k in ("run_id", "item_id", "model", "mode", "seed", "prompt_version",
                                   "finish_reason", "latency_s", "n_output_tokens", "bbox_px")}
    row.update(image=item["image"], category=item["category"], instruction=item["instruction"], gt_box=gt_box)
    row.update(score_item(rec, gt_box))
    return row


def _load_config(run_dir, manifest_sha: str) -> dict:
    """The run's config.json, refused unless its manifest_sha256 is the frozen manifest's."""
    path = Path(run_dir) / "config.json"
    if not path.is_file():
        raise ScoreError(f"{path} not found: can't check that the run used the frozen manifest")
    config = json.loads(path.read_text(encoding="utf-8"))
    if config.get("manifest_sha256") != manifest_sha:
        raise ScoreError(f"{path}: manifest_sha256 {config.get('manifest_sha256')} is not the frozen "
                         f"manifest's {manifest_sha}; the run used another version of the test list")
    return config


def _check_duplicates(run_dir, records: list[dict]) -> None:
    counts: dict[tuple, int] = defaultdict(int)
    for rec in records:
        counts[(rec["item_id"], rec["seed"])] += 1
    doubled = sorted(k for k, n in counts.items() if n > 1)
    if doubled:
        n_extra = sum(counts[k] - 1 for k in doubled)
        examples = ", ".join(f"{i} seed {s}" for i, s in doubled[:3])
        raise ScoreError(f"{run_dir}: {n_extra} duplicate answer(s) for {len(doubled)} (item_id, seed) "
                         f"pair(s), e.g. {examples}; a run must hold one answer per pair")


def _load_runs(run_dirs: list[str], items: dict, gt: dict, manifest_sha: str) -> tuple[list[dict], list[dict]]:
    """Score every record of every run; refuse runs and records that don't match the frozen list."""
    rows, runs, seen = [], [], {}
    for run_dir in run_dirs:
        config = _load_config(run_dir, manifest_sha)
        records, n_broken = load_results(Path(run_dir) / "results.jsonl")
        if n_broken:
            print(f"warning: {run_dir}: skipped {n_broken} broken line(s) (interrupted run?)", file=sys.stderr)
        _check_duplicates(run_dir, records)
        for rec in records:
            item = items.get(rec["item_id"])
            if item is None:
                raise ScoreError(f"{run_dir}: item {rec['item_id']} is not in the frozen manifest")
            if rec.get("instruction") != item["instruction"]:
                raise ScoreError(f"{run_dir}: item {rec['item_id']} was run with a different instruction "
                                 f"({rec.get('instruction')!r}) than the frozen manifest's "
                                 f"({item['instruction']!r})")
        for key in sorted({(r["model"], r["mode"]) for r in records}):
            if key in seen:
                raise ScoreError(f"{seen[key]} and {run_dir} are both {key[0]} {key[1]}; "
                                 "score them in separate --out folders")
            seen[key] = run_dir
        rows += [_scored_row(rec, items[rec["item_id"]], gt[rec["item_id"]]) for rec in records]
        seeds = config.get("seeds") or sorted({r["seed"] for r in records})
        runs.append({
            "run_dir": str(run_dir),
            "run_ids": sorted({r.get("run_id") for r in records if r.get("run_id")}),
            "models_modes": [f"{m} {d}" for m, d in sorted({(r["model"], r["mode"]) for r in records})],
            "prompt_versions": sorted({r.get("prompt_version") for r in records if r.get("prompt_version")}),
            "prompt_sha256": config.get("prompt_sha256"),
            "seeds": seeds,
            "n_records": len(records),
            "n_expected": len(items) * len(seeds),  # every frozen item once per seed
            "broken_lines_skipped": n_broken,
        })
    return rows, runs


# ---------------------------------------------------------------- outputs

def _pct(num: int, den: int) -> str:
    return f"{num / den:.1%} ({num}/{den})" if den else "–"


def _num(value, fmt: str) -> str:
    return "–" if value is None else format(value, fmt)


def render_summary(metrics: dict) -> str:
    lines = ["# Scoring summary", ""]
    lines += ["Frozen data: " + ", ".join(f"{n} `{h[:12]}…`" for n, h in metrics["data"].items()), ""]
    lines += ["## Runs", "",
              "| Run folder | Model, mode | Prompt | Prompt sha256 | Seeds | Answers (recorded of expected) | Note |",
              "|---|---|---|---|---|---|---|"]
    for r in metrics["runs"]:
        notes = []
        if r["n_records"] < r["n_expected"]:
            notes.append(f"{r['n_expected'] - r['n_records']} missing")
        if r["broken_lines_skipped"]:
            notes.append(f"{r['broken_lines_skipped']} broken line(s) skipped (interrupted run?)")
        prompt_sha = f"`{r['prompt_sha256'][:12]}…`" if r["prompt_sha256"] else "–"
        lines.append(f"| `{r['run_dir']}` | {', '.join(r['models_modes'])} | {', '.join(r['prompt_versions'])} "
                     f"| {prompt_sha} | {' '.join(map(str, r['seeds']))} | {r['n_records']} of {r['n_expected']} "
                     f"| {'; '.join(notes)} |")

    lines += ["", "## Overall", "",
              "| Model | Mode | Answers | Items | Seeds | Accuracy | Hit rate (present) | Rejection rate (absent) "
              "| Mean IoU of hits | Parse fail | Truncated | Latency median / p90 (s) | Output tokens median "
              "| Consistency across seeds |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for g in metrics["groups"].values():
        o = g["overall"]
        lines.append(
            f"| {g['model']} | {g['mode']} | {o['n']} | {o['n_items']} | {' '.join(map(str, o['seeds']))} "
            f"| {_pct(o['n_correct'], o['n'])} | {_pct(o['n_hit'], o['n_present'])} "
            f"| {_pct(o['n_true_reject'], o['n_absent'])} | {_num(o['mean_iou_hits'], '.2f')} "
            f"| {o['parse_fail']} | {o['truncated']} "
            f"| {_num(o['latency_s_median'], '.1f')} / {_num(o['latency_s_p90'], '.1f')} "
            f"| {_num(o['output_tokens_median'], '.0f')} | {_num(o['consistency'], '.0%')} |")

    lines += ["", "## By instruction category", "",
              "| Model | Mode | Category | Answers | Accuracy | Hit rate (present) | Rejection rate (absent) "
              "| Mean IoU of hits | Parse fail | Truncated | Latency median (s) | Consistency across seeds |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for g in metrics["groups"].values():
        for cat, c in g["by_category"].items():
            lines.append(
                f"| {g['model']} | {g['mode']} | {cat} | {c['n']} | {_pct(c['n_correct'], c['n'])} "
                f"| {_pct(c['n_hit'], c['n_present'])} | {_pct(c['n_true_reject'], c['n_absent'])} "
                f"| {_num(c['mean_iou_hits'], '.2f')} | {c['parse_fail']} | {c['truncated']} "
                f"| {_num(c['latency_s_median'], '.1f')} | {_num(c['consistency'], '.0%')} |")

    lines += ["", "## Outcomes", "", "| Model | Mode | " + " | ".join(OUTCOMES) + " |",
              "|---|---|" + "---|" * len(OUTCOMES)]
    for g in metrics["groups"].values():
        counts = g["overall"]["outcomes"]
        lines.append(f"| {g['model']} | {g['mode']} | " + " | ".join(str(counts[o]) for o in OUTCOMES) + " |")
    lines += ["", "Overlays: `overlays/<item_id>_<model>_<mode>_s<seed>.png`, green = correct box, "
              "red = predicted box (cross = its centre).", ""]
    return "\n".join(lines)


def _write_overlays(rows: list[dict], images_dir: Path, out_dir: Path) -> None:
    from eval.overlay import draw_overlay  # Pillow is only needed here

    if out_dir.is_dir():  # overlays from an earlier scoring into the same --out must not linger
        for old in out_dir.glob("*.png"):
            old.unlink()
    for r in rows:
        head = f"{r['item_id']} [{r['category']}] {r['model']} {r['mode']} s{r['seed']}: {r['outcome']}"
        if r["iou"] is not None:
            head += f"  IoU {r['iou']:.2f}"
        draw_overlay(images_dir / r["image"], out_dir / f"{r['item_id']}_{r['model']}_{r['mode']}_s{r['seed']}.png",
                     r["gt_box"], r["bbox_px"], [head, r["instruction"]])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python3 -m eval.score", description=__doc__.split("\n\n")[0])
    ap.add_argument("run_dirs", nargs="+", metavar="RUN_DIR", help="runs/<model>_<mode>/<timestamp>/")
    ap.add_argument("--objects", required=True, help="data/objects.json (FROZEN.md must sit beside it)")
    ap.add_argument("--manifest", required=True, help="data/manifest.jsonl")
    ap.add_argument("--out", required=True, help="output folder, e.g. reports/eval/<name>/")
    ap.add_argument("--images", help="image folder (default: images/ beside --objects)")
    args = ap.parse_args(argv)

    objects = Path(args.objects)
    try:
        hashes = check_frozen(objects.parent / "FROZEN.md", objects, args.manifest)
        items, gt = load_test_list(objects, args.manifest)
        rows, runs = _load_runs(args.run_dirs, items, gt, hashes[Path(args.manifest).name])
    except ScoreError as e:
        print(f"refusing to score: {e}", file=sys.stderr)
        return 1

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    metrics = {"schema": "eval_metrics/v1", "data": hashes, "runs": runs, "groups": summarize(rows), "items": rows}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    (out / "summary.md").write_text(render_summary(metrics), encoding="utf-8")
    _write_overlays(rows, Path(args.images) if args.images else objects.parent / "images", out / "overlays")
    print(f"scored {len(rows)} answers from {len(runs)} run(s) -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Compact run viewer: one box per test item, with the image, every run's box and one row per run and seed.

Bag point runs: --run-a RUN_A --run-b RUN_B [--out runs/bags_v2_viewer] writes one page per bag (keyframes
in time order; A's point and box, B's floor point, avoid points, found / not found, stop point, no_depth).

Usage (laptop or Thor, from vla_lab/; standard library only):
  python tools/run_viewer.py RUN_DIR [RUN_DIR ...] [--out runs/viewer.html]
      [--objects data/objects.json] [--manifest M] [--images data/images]

Open the output in a browser (works from disk; the images are embedded).
In each box: dashed green = correct box, other colours = each row's box (same colour as its label).
Answers are green when right and red when wrong, using the evaluator's eval.score.score_item.
--manifest defaults to the manifest the first run used (config.json "manifest_path").
"""
from __future__ import annotations

import argparse
import base64
import html
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from eval.score import load_results, load_test_list, score_item  # noqa: E402
from vlm.parse import _json_candidates  # noqa: E402  (same JSON search the runner's parser uses)

e = html.escape
COLORS = ["#1f6fd1", "#f07f0e", "#9b3fc4", "#14a3b8", "#d6338f", "#8c564b", "#5c6bc0", "#b8860b"]
ANSWER_TEXT = {"truncated": "cut off", "parse_fail": "unreadable"}

CSS = """
body { font-family: Arial, sans-serif; font-size: 13px; margin: 16px 40px; color: #222; }
table.score { border-collapse: collapse; margin-bottom: 14px; }
table.score td { border: 1px solid #ccc; padding: 3px 12px; }
.item { border: 1px solid #bbb; padding: 10px 14px; margin: 12px 0; }
.item h3 { margin: 0 0 4px; font-size: 14px; }
.item p { margin: 0 0 8px; }
.item .body { display: flex; gap: 12px; align-items: flex-start; }
.item svg { width: 360px; flex: none; }
rect { fill: none; vector-effect: non-scaling-stroke; stroke-width: 2.5; }
rect.gt { stroke: #00d000; stroke-width: 3; stroke-dasharray: 6 4; }
table.rows { border-collapse: collapse; flex: 1; }
table.rows td { border-top: 1px solid #ddd; padding: 4px 8px; vertical-align: top; }
td.who { width: 170px; } td.ans { width: 80px; font-weight: bold; }
td.ok { color: #138a13; } td.bad { color: #c81e1e; }
td.think { white-space: pre-wrap; } td.think div { max-height: 14em; overflow: auto; white-space: pre-wrap; }
td.think p.why { margin: 0 0 4px; }
"""


def _model_name(config: dict) -> str:
    hf_id = (config.get("model") or {}).get("hf_id")
    return hf_id.split("/")[-1] if hf_id else str(config.get("model_key", "model"))


def make_rows(runs: list[tuple[dict, list[dict]]]) -> list[dict]:
    """One row per (run, seed), in the given run order: {"label", "color", "mode", "records": {item_id: rec}}."""
    rows = []
    for config, records in runs:
        name = f'{_model_name(config)} think {"on" if config.get("mode") == "think" else "off"}'
        for seed in sorted({r["seed"] for r in records}):
            rows.append({"label": f"{name} s{seed}", "color": COLORS[len(rows) % len(COLORS)],
                         "mode": config.get("mode"),
                         "records": {r["item_id"]: r for r in records if r["seed"] == seed}})
    return rows


def _rect(attr: str, box) -> str:
    x1, y1, x2, y2 = (float(v) for v in box)
    return f'<rect {attr} x="{x1:.1f}" y="{y1:.1f}" width="{x2 - x1:.1f}" height="{y2 - y1:.1f}"/>'


def _answer(rec: dict, outcome: dict) -> str:
    word = ANSWER_TEXT.get(outcome["outcome"]) or ("found" if (rec.get("parsed") or {}).get("found") else "not found")
    return f'<td class="ans {"ok" if outcome["correct"] else "bad"}">{word}</td>'


def _reason(rec: dict) -> str | None:
    """The "reason" the answer JSON gives (prompts that ask for one), also in Qwen's native list form."""
    for value in _json_candidates(rec.get("answer_text") or ""):
        if isinstance(value, list) and value and isinstance(value[0], dict):
            value = value[0]
        if isinstance(value, dict) and isinstance(value.get("reason"), str):
            return value["reason"]
    return None


def _think(row: dict, rec: dict) -> str:
    reason = _reason(rec)
    parts = [f'<p class="why"><b>Explanation:</b> {e(reason)}</p>'] if reason else []
    if row["mode"] == "think":
        text = rec.get("thinking_text") or ""
        parts.append(f'<div>{e(text) if text else "(no thinking recorded)"}</div>')
    return f'<td class="think">{"".join(parts) or "–"}</td>'


def render_viewer(rows: list[dict], items: dict, gt: dict, images: dict) -> str:
    """The HTML page. images: {image file name: data URI}."""
    item_ids = sorted({iid for row in rows for iid in row["records"]})
    right = {row["label"]: 0 for row in rows}
    total = {row["label"]: 0 for row in rows}
    boxes_html = []
    for iid in item_ids:
        item = items.get(iid, {})
        gt_box = gt.get(iid)
        first = next(row["records"][iid] for row in rows if iid in row["records"])
        w, h = first.get("image_wh") or [640, 480]
        rects = [_rect('class="gt"', gt_box)] if gt_box else []
        lines = []
        for row in rows:
            rec = row["records"].get(iid)
            if rec is None:
                continue
            outcome = score_item(rec, gt_box)
            right[row["label"]] += int(outcome["correct"])
            total[row["label"]] += 1
            if rec.get("bbox_px"):
                rects.append(_rect(f'stroke="{row["color"]}"', rec["bbox_px"]))
            lines.append(f'<tr class="row"><td class="who" style="color:{row["color"]}">{e(row["label"])}</td>'
                         f'{_answer(rec, outcome)}{_think(row, rec)}</tr>')
        absent = "" if gt_box else " <i>(not in the image)</i>"
        boxes_html.append(
            f'<div class="item"><h3>{e(iid)}</h3>'
            f'<p>{e(item.get("instruction") or first.get("instruction", ""))}{absent}</p>'
            f'<div class="body"><svg viewBox="0 0 {w} {h}"><image data-img="{e(first["image"])}" width="{w}" '
            f'height="{h}"/>{"".join(rects)}</svg><table class="rows">{"".join(lines)}</table></div></div>')
    score_rows = "".join(f'<tr><td style="color:{row["color"]}">{e(row["label"])}</td>'
                         f'<td>{right[row["label"]]}/{total[row["label"]]}</td></tr>' for row in rows)
    script = ("for (const i of document.querySelectorAll('image[data-img]')) {"
              " const s = IMAGES[i.dataset.img]; if (s) i.setAttribute('href', s); }")
    return (f'<!DOCTYPE html><html><head><meta charset="utf-8"><title>Run viewer</title><style>{CSS}</style>'
            f'</head><body><table class="score">{score_rows}</table>{"".join(boxes_html)}'
            f'<script>const IMAGES = {json.dumps(images)};{script}</script></body></html>')


def _resolve(path) -> Path:
    p = Path(path)
    return p if p.is_absolute() or p.exists() else REPO / p


def build_viewer(run_dirs: list[str], out: str = "runs/viewer.html", objects_path=None, manifest_path=None,
                 images_dir=None) -> Path:
    runs = []
    for run_dir in run_dirs:
        cfg_path = Path(run_dir) / "config.json"
        cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.is_file() else {}
        records, _ = load_results(Path(run_dir) / "results.jsonl")
        runs.append((cfg, records))
    first_cfg = runs[0][0]
    items, gt = load_test_list(_resolve(objects_path or "data/objects.json"),
                               _resolve(manifest_path or first_cfg.get("manifest_path", "data/manifest.jsonl")))
    images_root = _resolve(images_dir or first_cfg.get("images_dir", "data/images"))
    names = sorted({r["image"] for _, records in runs for r in records})
    images = {n: "data:image/jpeg;base64," + base64.b64encode((images_root / n).read_bytes()).decode("ascii")
              for n in names}
    out_path = Path(out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(render_viewer(make_rows(runs), items, gt, images), encoding="utf-8")
    return out_path


# ---------------------------------------------------------------- bag point runs (prompts A and B)

CATEGORY_ORDER = ("target_go", "target_where", "avoid")

BAG_CSS = """
body { font-family: Arial, sans-serif; font-size: 13px; margin: 16px 30px; color: #222; }
.legend span { margin-right: 14px; }
.kf { border: 1px solid #bbb; padding: 8px 10px; margin: 10px 0; }
.kf h3 { margin: 0 0 6px; font-size: 14px; }
.cards { display: flex; gap: 10px; flex-wrap: wrap; }
.card { width: 330px; }
.card svg { width: 330px; display: block; background: #000; }
.card p { margin: 4px 0; min-height: 2.4em; }
.card table { border-collapse: collapse; width: 100%; }
.card td { padding: 1px 4px; border-top: 1px solid #eee; }
td.m { width: 18px; font-weight: bold; } td.nd { color: #c81e1e; font-weight: bold; }
circle, rect { fill: none; vector-effect: non-scaling-stroke; }
rect.a { stroke: #ffd400; stroke-width: 2; }
circle.a { stroke: #00dcff; stroke-width: 3; } circle.b { stroke: #ff3cf0; stroke-width: 3; }
circle.avoid-a { stroke: #ff2020; stroke-width: 2.5; } circle.avoid-b { stroke: #ff9a00; stroke-width: 2.5; }
.ca { color: #0096b4; } .cb { color: #c800b4; }
"""


def _circle(cls: str, p, r: float = 9.0) -> str:
    return f'<circle class="{cls}" cx="{float(p[0]):.1f}" cy="{float(p[1]):.1f}" r="{r}"/>'


def _answer_word(rec) -> str:
    if rec is None:
        return "-"
    if rec.get("parsed") is None:
        return "unreadable"
    return "found" if rec["parsed"].get("found") else "not found"


def _method_row(name: str, cls: str, rec, loc) -> str:
    stop = ""
    if loc and loc.get("stop_base"):
        stop = f'stop ({loc["stop_base"][0]:.2f}, {loc["stop_base"][1]:.2f}) m'
    nd = '<td class="nd">no depth</td>' if loc and loc.get("no_depth") else "<td></td>"
    return (f'<tr><td class="m {cls}">{name}</td><td class="{cls}">{_answer_word(rec)}</td>'
            f'<td>{stop}</td>{nd}</tr>')


def _bag_card(frame: dict, a, b, la, lb) -> str:
    any_rec = a or b
    w, h = frame.get("color_wh") or [640, 480]
    marks = []
    if a:
        if a.get("bbox_px"):
            marks.append(_rect('class="a"', a["bbox_px"]))
        if a.get("point_px"):
            marks.append(_circle("a", a["point_px"]))
        marks += [_circle("avoid-a", x["point_px"], 7) for x in a.get("avoid_px") or [] if x.get("point_px")]
    if b:
        if b.get("point_px"):
            marks.append(_circle("b", b["point_px"]))
        marks += [_circle("avoid-b", x["point_px"], 7) for x in b.get("avoid_px") or [] if x.get("point_px")]
    return (f'<div class="card"><svg viewBox="0 0 {w} {h}"><image data-img="{e(frame["image"])}" width="{w}" '
            f'height="{h}"/>{"".join(marks)}</svg>'
            f'<p><b>{e(any_rec.get("category", ""))}</b>: {e(any_rec.get("instruction", ""))}</p>'
            f'<table>{_method_row("A", "ca", a, la)}{_method_row("B", "cb", b, lb)}</table></div>')


def render_bag_viewer(bag: str, frames: list[dict], recs_a: dict, recs_b: dict, loc_a: dict, loc_b: dict,
                      images: dict) -> str:
    """One bag's page: keyframes in time order, one card per instruction with A's and B's answers.
    recs_*/loc_*: {item_id: results record / located line}. images: {file name: data URI}."""
    def order(item_id):
        cat = (recs_a.get(item_id) or recs_b.get(item_id)).get("category", "")
        return (CATEGORY_ORDER.index(cat) if cat in CATEGORY_ORDER else 99, item_id)

    sections = []
    for frame in sorted(frames, key=lambda f: f["t_ns"]):
        fid = frame["frame_id"]
        ids = sorted({i for i in list(recs_a) + list(recs_b) if i.startswith(fid + "_")}, key=order)
        if not ids:
            continue                                  # keyframe not (yet) answered in either run
        cards ="".join(_bag_card(frame, recs_a.get(i), recs_b.get(i), loc_a.get(i), loc_b.get(i)) for i in ids)
        sections.append(f'<div class="kf"><h3>{e(fid)} · t = {frame.get("t_rel_s", 0):.0f} s</h3>'
                        f'<div class="cards">{cards}</div></div>')
    legend = ('<p class="legend"><span class="ca">A: cyan = point on the bag, yellow = its box, red = avoid</span>'
              '<span class="cb">B: magenta = floor point, orange = avoid</span>'
              '<span>stop = (x forward, y left) in metres from the robot</span></p>')
    script = ("for (const i of document.querySelectorAll('image[data-img]')) {"
              " const s = IMAGES[i.dataset.img]; if (s) i.setAttribute('href', s); }")
    return (f'<!DOCTYPE html><html><head><meta charset="utf-8"><title>{e(bag)}</title><style>{BAG_CSS}</style>'
            f'</head><body><h2>{e(bag)}</h2>{legend}{"".join(sections)}'
            f'<script>const IMAGES = {json.dumps(images)};{script}</script></body></html>')


def _by_item(path: Path) -> dict:
    return {r["item_id"]: r for r in load_results(path)[0]} if path.is_file() else {}


def build_bag_viewers(run_a: str, run_b: str, frames_path: str = "data/bags_v2/frames.jsonl",
                      images_dir: str = "data/bags_v2/images", out_dir: str = "runs/bags_v2_viewer") -> list[Path]:
    """One HTML file per bag (<out_dir>/<bag>.html). located.jsonl is used when it exists."""
    frames = [json.loads(l) for l in _resolve(frames_path).read_text(encoding="utf-8").splitlines() if l.strip()]
    recs_a, recs_b = _by_item(Path(run_a) / "results.jsonl"), _by_item(Path(run_b) / "results.jsonl")
    loc_a, loc_b = _by_item(Path(run_a) / "located.jsonl"), _by_item(Path(run_b) / "located.jsonl")
    images_root = _resolve(images_dir)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    written = []
    for bag in sorted({f["bag"] for f in frames}):
        bag_frames = [f for f in frames if f["bag"] == bag]
        images = {f["image"]: "data:image/jpeg;base64,"
                  + base64.b64encode((images_root / f["image"]).read_bytes()).decode("ascii") for f in bag_frames}
        path = out / f"{bag}.html"
        path.write_text(render_bag_viewer(bag, bag_frames, recs_a, recs_b, loc_a, loc_b, images), encoding="utf-8")
        written.append(path)
    return written


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dirs", nargs="*", help="pilot box runs (one page across runs)")
    ap.add_argument("--out", default=None, help="output file (box runs) or folder (bag runs)")
    ap.add_argument("--objects", default=None)
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--images", default=None)
    ap.add_argument("--run-a", default=None, help="bag runs: the prompt-A run folder")
    ap.add_argument("--run-b", default=None, help="bag runs: the prompt-B run folder")
    ap.add_argument("--frames", default="data/bags_v2/frames.jsonl")
    args = ap.parse_args(argv)
    if args.run_a or args.run_b:
        if not (args.run_a and args.run_b):
            ap.error("bag mode needs both --run-a and --run-b")
        for p in build_bag_viewers(args.run_a, args.run_b, args.frames, args.images or "data/bags_v2/images",
                                   args.out or "runs/bags_v2_viewer"):
            print(p)
        return 0
    if not args.run_dirs:
        ap.error("give RUN_DIR(s), or --run-a and --run-b for the bag runs")
    print(build_viewer(args.run_dirs, args.out or "runs/viewer.html", args.objects, args.manifest, args.images))
    return 0


if __name__ == "__main__":
    sys.exit(main())

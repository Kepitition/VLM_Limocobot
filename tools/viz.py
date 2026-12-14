"""Draw run answers on their images: an HTML page (prev/next) or a video (MP4 with ffmpeg, otherwise GIF).

Run from vla_lab/ on the Thor host or the laptop (Pillow + the standard library):
  python3 -m tools.viz html  RUN_DIR [RUN_DIR ...] [options] --out page.html
  python3 -m tools.viz video RUN_DIR [RUN_DIR ...] [options] --out clip.mp4 [--fps 2]

Works for box runs (the pilot) and point runs (prompts A/B). Every run (and seed) gets its own colour; the
correct box (with --objects) is dashed green. Under each frame: the instruction, and per run found / not found,
"no depth" and the stop point (x forward, y left, metres) when the run folder has a located.jsonl.
Options: --manifest, --images (default: what the first run's config.json used), --objects, --gt target|all,
--filter key=value (category, instruction, image, item; repeatable), --labels, --title. See tools/VIZ.md.
"""
from __future__ import annotations

import argparse
import base64
import html
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

COLORS = ["#1f6fd1", "#e8590c", "#c2255c", "#7048e8", "#0c8599", "#f59f00", "#5c940d", "#495057"]
GT_COLOR = "#00c800"
FILTER_KEYS = ("category", "instruction", "image", "item")
e = html.escape


# ---------------------------------------------------------------- loading and selection

def _resolve(path) -> Path:
    p = Path(path)
    return p if p.is_absolute() or p.exists() else REPO / p


def _read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue                     # a half-written last line of an interrupted run
    return out


def _run_name(cfg: dict, run_dir: str) -> str:
    hf_id = (cfg.get("model") or {}).get("hf_id")
    model = hf_id.split("/")[-1] if hf_id else cfg.get("model_key") or Path(run_dir).name
    parts = [model, cfg.get("mode"), cfg.get("prompt_version")]
    return " ".join(str(p) for p in parts if p)


def load_rows(run_dirs: list[str], labels: list[str] | None = None) -> list[dict]:
    """One row per (run, seed): {"label", "color", "records": {item_id: rec}, "located": {item_id: line}}."""
    if labels and len(labels) != len(run_dirs):
        raise ValueError(f"--labels needs one label per run ({len(run_dirs)}), got {len(labels)}")
    rows = []
    for k, run_dir in enumerate(run_dirs):
        cfg_path = Path(run_dir) / "config.json"
        cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.is_file() else {}
        records = _read_jsonl(Path(run_dir) / "results.jsonl")
        located = _read_jsonl(Path(run_dir) / "located.jsonl")
        seeds = sorted({r.get("seed", 0) for r in records})
        name = labels[k] if labels else _run_name(cfg, run_dir)
        for seed in seeds:
            rows.append({
                "label": f"{name} s{seed}" if len(seeds) > 1 else name,
                "color": COLORS[len(rows) % len(COLORS)],
                "run_dir": str(run_dir), "config": cfg,
                "records": {r["item_id"]: r for r in records if r.get("seed", 0) == seed},
                "located": {l["item_id"]: l for l in located if l.get("seed", 0) == seed},
            })
    return rows


def parse_filters(specs: list[str]) -> dict:
    filters = {}
    for spec in specs or []:
        key, sep, value = spec.partition("=")
        if not sep or key not in FILTER_KEYS:
            raise ValueError(f"--filter needs key=value with key in {FILTER_KEYS}, got {spec!r}")
        filters[key] = set(value.split(",")) if key == "category" else value.lower()
    return filters


def select_items(manifest: list[dict], present: set, filters: dict) -> list[dict]:
    """Manifest items (in manifest order) that some run answered and that pass every filter."""
    def ok(item):
        if item["item_id"] not in present:
            return False
        if "category" in filters and item.get("category") not in filters["category"]:
            return False
        for key, field in (("instruction", "instruction"), ("image", "image"), ("item", "item_id")):
            if key in filters and filters[key] not in str(item.get(field, "")).lower():
                return False
        return True
    return [i for i in manifest if ok(i)]


def gt_boxes(objects: dict | None, item: dict, mode: str = "target") -> list[dict]:
    """[{"label", "bbox_px", "target": bool}] for the item's image: the target only, or every object."""
    if not objects:
        return []
    out = []
    for obj in objects.get("images", {}).get(item["image"], []):
        target = obj["object_id"] == item.get("target_object_id")
        if target or mode == "all":
            out.append({"label": obj.get("label") or obj["object_id"], "bbox_px": obj["bbox_px"], "target": target})
    return out


# ---------------------------------------------------------------- what to draw and say

def frame_info_text(frame_info: dict | None, item: dict) -> str:
    """'key: value · …' for the item's image from a {image stem: {key: value}} file (e.g. frame_labels.json)."""
    entry = (frame_info or {}).get(Path(item["image"]).stem)
    return " · ".join(f"{k}: {v}" for k, v in entry.items()) if isinstance(entry, dict) else ""


def status_text(rec: dict | None, loc: dict | None) -> str:
    if rec is None:
        return "-"
    if rec.get("parsed") is None:
        word = "cut off" if rec.get("finish_reason") == "length" else "unreadable"
    elif rec.get("action") or rec["parsed"].get("action"):          # supervisor runs: the chosen action
        word = rec.get("action") or rec["parsed"]["action"]
    else:
        word = "found" if rec["parsed"].get("found") else "not found"
    parts = [word]
    if loc and loc.get("no_depth"):
        parts.append("no depth")
    if loc and loc.get("stop_base"):
        parts.append(f'stop ({loc["stop_base"][0]:.2f}, {loc["stop_base"][1]:.2f}) m')
    if rec.get("robot_action"):                                       # master prompts: the motion on arrival
        raw = rec.get("arrival_raw")
        extra = f" ({raw})" if raw and raw.strip().lower() != rec["robot_action"] else ""
        parts.append(f'on arrival: {rec["robot_action"]}{extra}')
    if loc and loc.get("d_path_redbox_m") is not None:                # path runs: distance kept from the red box
        parts.append(f'path {loc["d_path_redbox_m"]:.2f} m from red box '
                     f'(straight line {loc["d_straight_redbox_m"]:.2f} m)')
    return " · ".join(parts)


def marks(rec: dict | None) -> list[tuple]:
    """Shapes for one answer: ("path", [xy, ...]), ("box", bbox), ("point", xy), ("avoid_point", xy),
    ("avoid_box", bbox)."""
    if not rec:
        return []
    out = [("path", rec["path_px"])] if rec.get("path_px") else []
    if rec.get("bbox_px"):
        out.append(("box", rec["bbox_px"]))
    if rec.get("point_px"):
        out.append(("point", rec["point_px"]))
    for a in rec.get("avoid_px") or []:
        if a.get("bbox_px"):
            out.append(("avoid_box", a["bbox_px"]))
        if a.get("point_px"):
            out.append(("avoid_point", a["point_px"]))
    return out


# ---------------------------------------------------------------- HTML

CSS = """
body { font-family: Arial, sans-serif; font-size: 14px; margin: 12px 24px; color: #222; }
header { display: flex; gap: 12px; align-items: center; flex-wrap: wrap; margin-bottom: 8px; }
header button { padding: 4px 12px; font-size: 14px; }
.legend span { margin-right: 12px; white-space: nowrap; }
.legend i { display: inline-block; width: 12px; height: 12px; margin-right: 4px; vertical-align: -1px; }
.view h3 { margin: 4px 0; font-size: 15px; }
.view svg { width: 800px; max-width: 100%; display: block; background: #000; }
.view p.instr { font-size: 16px; font-weight: 600; margin: 6px 0; }
.view p.info { color: #555; margin: 2px 0 6px; }
.view table td { padding: 2px 8px 2px 0; }
circle, rect, polyline { fill: none; vector-effect: non-scaling-stroke; }
"""

JS = """
const views = document.querySelectorAll('.view');
let cur = 0;
function show(i) {
  cur = Math.max(0, Math.min(views.length - 1, i));
  views.forEach((v, k) => v.style.display = (k === cur ? 'block' : 'none'));
  document.getElementById('counter').textContent = (cur + 1) + ' / ' + views.length;
  history.replaceState(null, '', '#' + (cur + 1));
}
document.addEventListener('keydown', ev => {
  if (ev.key === 'ArrowRight' || ev.key === 'PageDown' || ev.key === ' ') { show(cur + 1); ev.preventDefault(); }
  if (ev.key === 'ArrowLeft' || ev.key === 'PageUp') { show(cur - 1); ev.preventDefault(); }
  if (ev.key === 'Home') show(0);
  if (ev.key === 'End') show(views.length - 1);
});
for (const im of document.querySelectorAll('image[data-img]')) im.setAttribute('href', IMAGES[im.dataset.img]);
show((parseInt(location.hash.slice(1)) || 1) - 1);
"""


def _svg_rect(box, color: str, extra: str = "") -> str:
    x1, y1, x2, y2 = (float(v) for v in box)
    return (f'<rect x="{x1:.1f}" y="{y1:.1f}" width="{x2 - x1:.1f}" height="{y2 - y1:.1f}" stroke="{color}"'
            f' stroke-width="2.5"{extra}/>')


def _svg_marks(rec, color: str) -> str:
    out = []
    for kind, v in marks(rec):
        if kind == "path":
            pts = " ".join(f"{float(x):.1f},{float(y):.1f}" for x, y in v)
            out.append(f'<polyline points="{pts}" stroke="{color}" stroke-width="3" stroke-linejoin="round"/>')
        elif kind == "box":
            out.append(_svg_rect(v, color))
        elif kind == "point":
            out.append(f'<circle cx="{float(v[0]):.1f}" cy="{float(v[1]):.1f}" r="9" stroke="{color}" stroke-width="3"/>'
                       f'<circle cx="{float(v[0]):.1f}" cy="{float(v[1]):.1f}" r="1.5" stroke="{color}" stroke-width="3"/>')
        elif kind == "avoid_box":
            out.append(_svg_rect(v, color, ' stroke-dasharray="4 3"'))
        elif kind == "avoid_point":
            out.append(f'<circle cx="{float(v[0]):.1f}" cy="{float(v[1]):.1f}" r="6" stroke="{color}" '
                       f'stroke-width="2.5" stroke-dasharray="3 2"/>')
    return "".join(out)


def render_html(items: list[dict], rows: list[dict], images: dict, objects=None, gt_mode="target",
                title="Run viewer", image_wh=(640, 480), frame_info=None) -> str:
    legend = "".join(f'<span><i style="background:{r["color"]}"></i>{e(r["label"])}</span>' for r in rows)
    if objects:
        legend += f'<span><i style="background:{GT_COLOR}"></i>correct box (dashed)</span>'
    legend += ('<span>circle = point, box = box, line = path, dashed = object to avoid</span>'
               '<span>stop = (x forward, y left) m from the robot</span>')
    views = []
    for item in items:
        iid = item["item_id"]
        w, h = image_wh
        for r in rows:
            rec = r["records"].get(iid)
            if rec and rec.get("image_wh"):
                w, h = rec["image_wh"]
                break
        gts = gt_boxes(objects, item, gt_mode)
        drawn = "".join(_svg_rect(g["bbox_px"], GT_COLOR, ' stroke-dasharray="7 5"' if g["target"] else
                                  ' stroke-dasharray="2 4"') for g in gts)
        drawn += "".join(_svg_marks(r["records"].get(iid), r["color"]) for r in rows)
        note = "" if item.get("target_object_id") or not objects else " <i>(target not in the image)</i>"
        lines = "".join(f'<tr><td style="color:{r["color"]}">{e(r["label"])}</td>'
                        f'<td>{e(status_text(r["records"].get(iid), r["located"].get(iid)))}</td></tr>' for r in rows)
        info = frame_info_text(frame_info, item)
        info_html = f'<p class="info">{e(info)}</p>' if info else ""
        views.append(f'<div class="view" style="display:none"><h3>{e(iid)} · {e(item.get("category", ""))}</h3>{info_html}'
                     f'<svg viewBox="0 0 {w} {h}"><image data-img="{e(item["image"])}" width="{w}" height="{h}"/>'
                     f'{drawn}</svg><p class="instr">{e(item.get("instruction", ""))}{note}</p>'
                     f'<table>{lines}</table></div>')
    return (f'<!DOCTYPE html><html><head><meta charset="utf-8"><title>{e(title)}</title><style>{CSS}</style>'
            f'</head><body><header><b>{e(title)}</b><button onclick="show(cur - 1)">&#9664; prev</button>'
            f'<span id="counter"></span><button onclick="show(cur + 1)">next &#9654;</button>'
            f'<span>keys: &larr; &rarr; Home End</span></header><div class="legend">{legend}</div>'
            f'{"".join(views)}<script>const IMAGES = {json.dumps(images)};{JS}</script></body></html>')


# ---------------------------------------------------------------- video frames (Pillow)

def _font(size: int):
    from PIL import ImageFont
    try:
        return ImageFont.load_default(size=size)
    except TypeError:                        # Pillow < 10.1
        return ImageFont.load_default()


def _wrap(draw, text: str, font, width: int) -> list[str]:
    lines, line = [], ""
    for word in text.split():
        trial = f"{line} {word}".strip()
        if line and draw.textlength(trial, font=font) > width:
            lines.append(line)
            line = word
        else:
            line = trial
    return lines + ([line] if line else [])


def _rgb(color: str) -> tuple[int, int, int]:
    return tuple(int(color[i:i + 2], 16) for i in (1, 3, 5))


def frame_layout(rows: list[dict], items: list[dict], width: int = 640, image_h: int = 480) -> dict:
    """One size for every frame of a video: legend strip on top, the image, a text bar below."""
    from PIL import Image, ImageDraw
    d = ImageDraw.Draw(Image.new("RGB", (8, 8)))
    font = _font(15)
    n_instr = max((len(_wrap(d, i.get("instruction", ""), font, width - 16)) for i in items), default=1)
    legend_entries = len(rows) + 1
    legend_h = 8 + 20 * math.ceil(legend_entries / 2)
    bar_h = 10 + 20 * (1 + n_instr) + 19 * len(rows)
    height = legend_h + image_h + bar_h
    return {"width": width, "image_h": image_h, "legend_h": legend_h, "bar_h": bar_h, "height": height + height % 2}


def _dashed_rect(d, box, color, width=2, dash=7, gap=5):
    x1, y1, x2, y2 = box
    for (ax, ay, bx, by) in ((x1, y1, x2, y1), (x2, y1, x2, y2), (x2, y2, x1, y2), (x1, y2, x1, y1)):
        length = math.hypot(bx - ax, by - ay)
        n = max(int(length // (dash + gap)), 1)
        for k in range(n + 1):
            s, t = k * (dash + gap) / length if length else 0, min((k * (dash + gap) + dash) / length, 1) if length else 1
            if s >= 1:
                break
            d.line([(ax + (bx - ax) * s, ay + (by - ay) * s), (ax + (bx - ax) * t, ay + (by - ay) * t)],
                   fill=color, width=width)


def render_frame(item: dict, rows: list[dict], image, gt_boxes: list[dict], layout: dict, info: str = ""):
    """One video frame: legend, the image with every run's marks (and the correct box), the text bar."""
    from PIL import Image, ImageDraw
    W, top = layout["width"], layout["legend_h"]
    canvas = Image.new("RGB", (W, layout["height"]), (255, 255, 255))
    img = image.convert("RGB")
    if img.size != (W, layout["image_h"]):
        img = img.resize((W, layout["image_h"]))
    canvas.paste(img, (0, top))
    d = ImageDraw.Draw(canvas)
    font, small = _font(15), _font(13)
    # legend: two entries per line
    entries = [(r["color"], r["label"]) for r in rows] + [(GT_COLOR, "correct box (dashed)")]
    for k, (color, label) in enumerate(entries):
        x, y = 8 + (k % 2) * (W // 2), 6 + 20 * (k // 2)
        d.rectangle([x, y + 2, x + 12, y + 14], fill=color)
        d.text((x + 18, y), label, fill="black", font=small)
    shift = lambda p: (float(p[0]), float(p[1]) + top)
    for g in gt_boxes:
        x1, y1, x2, y2 = g["bbox_px"]
        _dashed_rect(d, (x1, y1 + top, x2, y2 + top), GT_COLOR, width=3 if g["target"] else 1)
    for r in rows:
        color = r["color"]
        for kind, v in marks(r["records"].get(item["item_id"])):
            if kind == "path":
                d.line([shift(q) for q in v], fill=color, width=3, joint="curve")
                continue
            if kind in ("box", "avoid_box"):
                x1, y1, x2, y2 = (float(c) for c in v)
                if kind == "box":
                    d.rectangle([x1, y1 + top, x2, y2 + top], outline=color, width=3)
                else:
                    _dashed_rect(d, (x1, y1 + top, x2, y2 + top), color, width=2, dash=4, gap=3)
            else:
                x, y = shift(v)
                rad = 9 if kind == "point" else 6
                d.ellipse([x - rad, y - rad, x + rad, y + rad], outline=color, width=3 if kind == "point" else 2)
                if kind == "point":
                    d.ellipse([x - 2, y - 2, x + 2, y + 2], fill=color)
    # text bar
    y = top + layout["image_h"] + 6
    head = f'{item["item_id"]} · {item.get("category", "")}' + (f"   [{info}]" if info else "")
    d.text((8, y), head, fill=(90, 90, 90), font=small)
    y += 20
    for line in _wrap(d, item.get("instruction", ""), font, W - 16):
        d.text((8, y), line, fill="black", font=font)
        y += 20
    for r in rows:
        iid = item["item_id"]
        d.text((8, y), f'{r["label"]}: {status_text(r["records"].get(iid), r["located"].get(iid))}',
               fill=_rgb(r["color"]), font=small)
        y += 19
    return canvas


def ffmpeg_command(pattern: str, fps: float, out: str, exe: str = "ffmpeg") -> list[str]:
    return [exe, "-y", "-loglevel", "error", "-framerate", f"{fps:g}", "-i", pattern,
            "-c:v", "libx264", "-pix_fmt", "yuv420p", str(out)]


def find_ffmpeg(home: Path | None = None) -> str | None:
    """The ffmpeg to use: $VIZ_FFMPEG, else ffmpeg on the PATH, else the usual user install folders
    (~/.local/bin on the Thor, which a non-login ssh command doesn't have on its PATH; winget's folder on
    Windows, for shells started before the install)."""
    explicit = os.environ.get("VIZ_FFMPEG")
    if explicit and Path(explicit).is_file():
        return explicit
    on_path = shutil.which("ffmpeg")
    if on_path:
        return on_path
    home = Path(home) if home is not None else Path.home()
    candidates = [home / ".local" / "bin" / "ffmpeg"]
    local_appdata = os.environ.get("LOCALAPPDATA")
    if local_appdata and home == Path.home():
        candidates += sorted(Path(local_appdata).glob("Microsoft/WinGet/Packages/Gyan.FFmpeg*/*/bin/ffmpeg.exe"))
    return next((str(c) for c in candidates if c.is_file()), None)


def write_video(frames: list, out, fps: float = 2.0, ffmpeg: str | None = None) -> Path:
    """MP4 through ffmpeg when it can be found and --out isn't .gif; otherwise an animated GIF (Pillow)."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    exe = ffmpeg or (find_ffmpeg() if out.suffix.lower() != ".gif" else None)
    if out.suffix.lower() != ".gif" and exe:
        mp4 = out.with_suffix(".mp4")
        with tempfile.TemporaryDirectory() as tmp:
            for k, f in enumerate(frames):
                f.save(Path(tmp) / f"{k:05d}.png")
            subprocess.run(ffmpeg_command(str(Path(tmp) / "%05d.png"), fps, str(mp4), exe=exe), check=True)
        return mp4
    gif = out.with_suffix(".gif")
    if out.suffix.lower() not in (".gif", ""):
        print(f"ffmpeg not found: writing a GIF instead of {out.name}", file=sys.stderr)
    from PIL import Image
    pal = [f.convert("P", palette=Image.Palette.ADAPTIVE, colors=255) for f in frames]
    pal[0].save(gif, save_all=True, append_images=pal[1:], duration=int(round(1000 / fps)), loop=0)
    return gif


# ---------------------------------------------------------------- CLI

def _load_inputs(args):
    rows = load_rows(args.run_dirs, args.labels)
    cfg = next((r["config"] for r in rows if r["config"]), {})
    manifest_path = _resolve(args.manifest or cfg.get("manifest_path") or "data/manifest.jsonl")
    images_dir = _resolve(args.images or cfg.get("images_dir") or "data/images")
    manifest = _read_jsonl(manifest_path)
    present = {iid for r in rows for iid in r["records"]}
    items = select_items(manifest, present, parse_filters(args.filter))
    objects = json.loads(_resolve(args.objects).read_text(encoding="utf-8")) if args.objects else None
    if not items:
        raise SystemExit(f"nothing to show: no item of {manifest_path} is in the runs and passes the filters")
    return rows, items, images_dir, objects


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python3 -m tools.viz", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("html", "video"):
        p = sub.add_parser(name, help=f"write an {name.upper() if name == 'html' else name}")
        p.add_argument("run_dirs", nargs="+", help="run folders (each with results.jsonl, optional located.jsonl)")
        p.add_argument("--manifest", help="test list (default: the one the first run used)")
        p.add_argument("--images", help="image folder (default: the one the first run used)")
        p.add_argument("--objects", help="objects.json: draw the correct boxes")
        p.add_argument("--gt", choices=("target", "all"), default="target",
                       help="with --objects: only the target's box, or every labelled object")
        p.add_argument("--filter", action="append", default=[], metavar="KEY=VALUE",
                       help="category=avoid (comma list), instruction=TEXT, image=TEXT, item=TEXT; repeatable")
        p.add_argument("--labels", nargs="+", help="one name per run folder, in order")
        p.add_argument("--title", default=None)
        p.add_argument("--frame-info", default=None, metavar="JSON",
                       help="per-frame facts to show, {image stem: {key: value}}, e.g. data/bags_v2/frame_labels.json")
        p.add_argument("--out", required=True, help="output file")
        if name == "video":
            p.add_argument("--fps", type=float, default=2.0, help="frames per second (default 2)")
            p.add_argument("--ffmpeg", default=None, help="path to ffmpeg (default: $VIZ_FFMPEG, the PATH, "
                                                         "~/.local/bin, winget's folder)")
    args = ap.parse_args(argv)
    rows, items, images_dir, objects = _load_inputs(args)
    frame_info = json.loads(_resolve(args.frame_info).read_text(encoding="utf-8")) if args.frame_info else None
    title = args.title or Path(args.out).stem

    if args.cmd == "html":
        names = sorted({i["image"] for i in items})
        images = {n: f"data:image/{'png' if n.lower().endswith('.png') else 'jpeg'};base64,"
                     + base64.b64encode((images_dir / n).read_bytes()).decode("ascii") for n in names}
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(render_html(items, rows, images, objects, args.gt, title, frame_info=frame_info),
                       encoding="utf-8")
        print(f"{out}: {len(items)} frames, {len(rows)} runs")
        return 0

    from PIL import Image
    first = Image.open(images_dir / items[0]["image"])
    layout = frame_layout(rows, items, width=first.size[0], image_h=first.size[1])
    frames = []
    for item in items:
        with Image.open(images_dir / item["image"]) as im:
            frames.append(render_frame(item, rows, im, gt_boxes(objects, item, args.gt), layout,
                                       info=frame_info_text(frame_info, item)))
    out = write_video(frames, args.out, args.fps, args.ffmpeg)
    print(f"{out}: {len(frames)} frames at {args.fps:g} fps, {len(rows)} runs")
    return 0


if __name__ == "__main__":
    sys.exit(main())

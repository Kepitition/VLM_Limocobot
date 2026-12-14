"""Overlays for point runs (prompts A and B): the point, the box, the avoid objects and the stop point.

Usage (Thor host or laptop, from vla_lab/; numpy + Pillow):
  python3 tools/point_overlay.py RUN_DIR --frames data/bags_v2/frames.jsonl --images data/bags_v2/images \
      --out reports/dev/V8 [--prefix A_]

Reads RUN_DIR/results.jsonl and, if present, RUN_DIR/located.jsonl (from vlm.locate). Per record it writes
<out>/<prefix><item_id>_s<seed>.png:
- cyan cross + circle = the model's point, yellow = its target box
- red = avoid objects (box and point)
- green dot = the stop point projected back into the image (on the floor), when it is in view
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vlm.geometry import apply, cam_to_pixel, invert  # noqa: E402

PANEL_H = 110
CYAN, YELLOW, RED, GREEN = (0, 220, 255), (255, 220, 0), (255, 40, 40), (0, 230, 0)


def stop_pixel(stop_base, T_base_cam, K, camera_height_m=None):
    """The stop point's (u, v) on the floor, or None if it is behind the camera.
    The floor is camera_height_m below the camera when known, else base_link z = 0."""
    floor_z = float(T_base_cam[2][3]) - camera_height_m if camera_height_m else 0.0
    p_cam = apply(invert(T_base_cam), [stop_base[0], stop_base[1], floor_z])
    return cam_to_pixel(p_cam, K)


def _read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return out


def _font(size: int):
    from PIL import ImageFont
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _cross(d, p, color, r=9):
    x, y = p
    d.line([(x - r, y), (x + r, y)], fill=color, width=3)
    d.line([(x, y - r), (x, y + r)], fill=color, width=3)
    d.ellipse([x - r, y - r, x + r, y + r], outline=color, width=2)


def _fmt(v):
    return "-" if v is None else "[" + ", ".join(f"{x:.2f}" for x in v) + "]"


def make_point_overlays(run_dir: str, frames_path: str, images_dir: str, out_dir: str, prefix: str = "") -> list[str]:
    from PIL import Image, ImageDraw

    run = Path(run_dir)
    frames = {f["frame_id"]: f for f in _read_jsonl(Path(frames_path))}
    located = {(r["item_id"], r.get("seed", 0)): r for r in _read_jsonl(run / "located.jsonl")}
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    font, small = _font(15), _font(13)
    written = []
    for rec in _read_jsonl(run / "results.jsonl"):
        frame_id = Path(rec["image"]).stem
        with Image.open(Path(images_dir) / rec["image"]) as im:
            img = im.convert("RGB")
        w, h = img.size
        canvas = Image.new("RGB", (w, h + PANEL_H), "white")
        canvas.paste(img, (0, 0))
        d = ImageDraw.Draw(canvas)
        if rec.get("bbox_px"):
            d.rectangle(rec["bbox_px"], outline=YELLOW, width=2)
        for a in rec.get("avoid_px") or []:
            if a.get("bbox_px"):
                d.rectangle(a["bbox_px"], outline=RED, width=2)
            if a.get("point_px"):
                _cross(d, a["point_px"], RED, r=7)
        if rec.get("point_px"):
            _cross(d, rec["point_px"], CYAN)
        loc = located.get((rec["item_id"], rec.get("seed", 0)), {})
        stop_note = "stop: -"
        frame = frames.get(frame_id)
        if loc.get("stop_base") and frame:
            px = stop_pixel(loc["stop_base"], frame["T_base_cam"], frame["K"], loc.get("camera_height_m"))
            if px and 0 <= px[0] < w and 0 <= px[1] < h:
                d.ellipse([px[0] - 7, px[1] - 7, px[0] + 7, px[1] + 7], fill=GREEN, outline="black")
                stop_note = f"stop (green) at pixel ({px[0]:.0f}, {px[1]:.0f})"
            else:
                stop_note = "stop point out of view"
        parsed = rec.get("parsed")
        answer = ("unreadable" if parsed is None else "found" if parsed.get("found") else "not found")
        depth = ("no_depth" if loc.get("no_depth") else loc.get("depth_source") or "-")
        lines = [
            f"{rec['item_id']}  seed {rec.get('seed', 0)}  answer: {answer}  depth: {depth}",
            f"\"{rec.get('instruction', '')}\"",
            f"p_base {_fmt(loc.get('p_base'))}  stop_base {_fmt(loc.get('stop_base'))}  "
            f"camera height {loc.get('camera_height_m') if loc.get('camera_height_m') is None else round(loc['camera_height_m'], 3)}",
            f"avoid: {len(rec.get('avoid_px') or [])}  {stop_note}",
        ]
        for i, text in enumerate(lines):
            d.text((8, h + 6 + 25 * i), text, fill="black", font=font if i < 2 else small)
        path = out / f"{prefix}{rec['item_id']}_s{rec.get('seed', 0)}.png"
        canvas.save(path)
        written.append(str(path))
    return written


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir")
    ap.add_argument("--frames", default="data/bags_v2/frames.jsonl")
    ap.add_argument("--images", default="data/bags_v2/images")
    ap.add_argument("--out", required=True)
    ap.add_argument("--prefix", default="")
    args = ap.parse_args(argv)
    for p in make_point_overlays(args.run_dir, args.frames, args.images, args.out, args.prefix):
        print(p)
    return 0


if __name__ == "__main__":
    sys.exit(main())

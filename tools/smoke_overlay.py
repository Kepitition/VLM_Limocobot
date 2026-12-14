"""Smoke-test overlays: draw each recorded box read as norm1000 (blue) and as model_px (orange).

Usage (Thor host or laptop, from vla_lab/):
  python3 tools/smoke_overlay.py RUN_DIR [--images data/images] [--objects data/objects.json] \
      [--manifest configs/smoke.jsonl]

Writes RUN_DIR/overlays/<item_id>_s<seed>.png. With --objects and --manifest, the (draft) correct
box is drawn in green, and the script prints for each reading whether the box centre lies inside it.
Whichever reading lands on the object is the model's real coordinate format.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vlm.coords import to_pixels  # noqa: E402

COLORS = {"norm1000": (0, 120, 255), "model_px": (255, 140, 0), "correct": (0, 200, 0)}
PANEL_H = 120


def candidate_boxes(rec: dict) -> dict:
    """{"norm1000": box, "model_px": box} in original-image pixels, or {} if there is no box."""
    parsed = rec.get("parsed")
    if not parsed or not parsed.get("found") or parsed.get("bbox") is None:
        return {}
    image_wh = tuple(rec["image_wh"])
    return {"norm1000": to_pixels(parsed["bbox"], "norm1000", image_wh),
            "model_px": to_pixels(parsed["bbox"], "model_px", image_wh, tuple(rec["model_image_wh"]))}


def _center_inside(box, gt) -> bool:
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    return gt[0] <= cx <= gt[2] and gt[1] <= cy <= gt[3]


def _font(size: int):
    from PIL import ImageFont
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # Pillow < 10.1
        return ImageFont.load_default()


def _correct_boxes(objects_path, manifest_path) -> dict:
    """{item_id: correct bbox_px or None}, from the objects file and the manifest that was run."""
    if not objects_path or not manifest_path:
        return {}
    objects = json.loads(Path(objects_path).read_text(encoding="utf-8"))
    boxes = {o["object_id"]: o["bbox_px"] for objs in objects["images"].values() for o in objs}
    out = {}
    for line in Path(manifest_path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            item = json.loads(line)
            out[item["item_id"]] = boxes.get(item["target_object_id"]) if item["target_object_id"] else None
    return out


def make_overlays(run_dir: str, images_dir: str, objects_path=None, manifest_path=None) -> list[str]:
    """Draw one overlay PNG per results.jsonl record; return the written paths in file order."""
    from PIL import Image, ImageDraw

    run = Path(run_dir)
    out_dir = run / "overlays"
    out_dir.mkdir(exist_ok=True)
    correct = _correct_boxes(objects_path, manifest_path)
    font, small = _font(16), _font(13)
    written = []
    for line in (run / "results.jsonl").read_text(encoding="utf-8").splitlines():
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        with Image.open(Path(images_dir) / rec["image"]) as im:
            img = im.convert("RGB")
        w, h = img.size
        canvas = Image.new("RGB", (w, h + PANEL_H), "white")
        canvas.paste(img, (0, 0))
        d = ImageDraw.Draw(canvas)
        gt = correct.get(rec["item_id"])
        if gt:
            d.rectangle(gt, outline=COLORS["correct"], width=2)
        boxes = candidate_boxes(rec)
        verdict = []
        for name, box in boxes.items():
            d.rectangle(box, outline=COLORS[name], width=3)
            d.text((box[0] + 3, max(box[1] - 16, 0) if name == "norm1000" else min(box[3] + 2, h - 16)),
                   name, fill=COLORS[name], font=small)
            if gt:
                verdict.append(f"{name}: centre {'IN' if _center_inside(box, gt) else 'outside'} correct box")
        parsed = rec.get("parsed")
        lines = [
            f"{rec['item_id']}  seed {rec['seed']}  {rec['model']} {rec['mode']}  finish={rec['finish_reason']}",
            f"\"{rec['instruction']}\"",
            ("parse error" if parsed is None else
             f"found={parsed['found']} label={parsed.get('label')!r} raw bbox={parsed.get('bbox')} "
             f"model_image_wh={rec.get('model_image_wh')}"),
            "  ".join(verdict) or ("blue = norm1000, orange = model_px, green = correct (draft)" if boxes else
                                   "no box"),
        ]
        for i, text in enumerate(lines):
            d.text((8, h + 6 + 27 * i), text, fill="black", font=font if i < 2 else small)
        path = out_dir / f"{rec['item_id']}_s{rec['seed']}.png"
        canvas.save(path)
        written.append(str(path))
        print(f"{path.name}: {boxes or 'no box'}" + (f"  [{'; '.join(verdict)}]" if verdict else ""))
    return written


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir")
    ap.add_argument("--images", default="data/images")
    ap.add_argument("--objects", default=None)
    ap.add_argument("--manifest", default=None)
    args = ap.parse_args(argv)
    make_overlays(args.run_dir, args.images, args.objects, args.manifest)
    return 0


if __name__ == "__main__":
    sys.exit(main())

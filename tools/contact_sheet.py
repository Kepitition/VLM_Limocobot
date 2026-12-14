"""Draw every image with its boxes and object_ids, and list its instructions beside it.

    python tools/contact_sheet.py [--objects P] [--manifest P] [--images DIR] [--out PNG]

Default output: reports/data/contact_sheet.png. This is the sheet the user checks before
the test list is frozen. Boxes of objects that an instruction targets are drawn thicker.
Needs Pillow only.
"""
import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
IMG_W, IMG_H = 640, 480
PAD, TITLE_H, TEXT_W, LINE_H = 16, 28, 720, 18
ROW_H = TITLE_H + IMG_H + PAD
COLORS = ["#e6194b", "#3cb44b", "#4363d8", "#f58231", "#911eb4", "#42d4f4",
          "#f032e6", "#9a9a00", "#000075", "#800000"]
ABSENT_COLOR = "#777777"


def image_origin(index: int) -> tuple[int, int]:
    """Top-left corner of image number `index` (objects.json order) on the sheet."""
    return PAD, PAD + index * ROW_H + TITLE_H


def item_lines(manifest_rows: list[dict], image: str) -> list[str]:
    """One text line per instruction on `image`: short id, category, instruction, target."""
    lines = []
    for r in manifest_rows:
        if r["image"] == image:
            target = r["target_object_id"] or "(absent)"
            lines.append(f"{r['item_id'].rsplit('_', 1)[-1]} [{r['category']}] {r['instruction']} -> {target}")
    return lines


def _font(size, bold=False):
    names = ["arialbd.ttf", "DejaVuSans-Bold.ttf"] if bold else ["arial.ttf", "DejaVuSans.ttf"]
    for name in names:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    try:
        return ImageFont.load_default(size)
    except TypeError:  # Pillow < 10.1
        return ImageFont.load_default()


def _wrap(draw, text, font, width):
    words, lines, cur = text.split(" "), [], ""
    for w in words:
        trial = w if not cur else cur + " " + w
        if draw.textlength(trial, font=font) <= width or not cur:
            cur = trial
        else:
            lines.append(cur)
            cur = "    " + w
    return lines + [cur]


def _draw_box(draw, box, color, width, text, font, origin):
    """Draw a box (sheet coordinates) with its label kept inside the image at `origin`."""
    x1, y1, x2, y2 = box
    ox, oy = origin
    draw.rectangle([x1, y1, x2 - 1, y2 - 1], outline=color, width=width)
    tw = draw.textlength(text, font=font) + 6
    ty = y1 - 16 if y1 - oy >= 16 else y1
    lx = max(ox, min(x1, ox + IMG_W - 1 - tw))
    draw.rectangle([lx, ty, lx + tw, ty + 15], fill=color)
    draw.text((lx + 3, ty + 1), text, fill="white", font=font)


def make_contact_sheet(objects_path, manifest_path, images_dir, out_png) -> None:
    with open(objects_path, encoding="utf-8") as f:
        objects = json.load(f)
    with open(manifest_path, encoding="utf-8") as f:
        manifest = [json.loads(line) for line in f if line.strip()]
    names = list(objects["images"])
    sheet = Image.new("RGB", (PAD + IMG_W + PAD + TEXT_W + PAD, PAD + len(names) * ROW_H), "white")
    draw = ImageDraw.Draw(sheet)
    f_text, f_bold, f_box = _font(13), _font(15, bold=True), _font(12)
    text_x = PAD + IMG_W + PAD

    for index, name in enumerate(names):
        ox, oy = image_origin(index)
        objs = objects["images"][name]
        items = [r for r in manifest if r["image"] == name]
        targets = {r["target_object_id"] for r in items}
        color_of = {o["object_id"]: COLORS[i % len(COLORS)] for i, o in enumerate(objs)}

        draw.text((ox, oy - TITLE_H + 4), f"{name}: {len(objs)} objects, {len(items)} instructions",
                  fill="black", font=f_bold)
        with Image.open(Path(images_dir) / name) as im:
            sheet.paste(im.convert("RGB").resize((IMG_W, IMG_H)), (ox, oy))
        for o in objs:
            x1, y1, x2, y2 = o["bbox_px"]
            _draw_box(draw, [ox + x1, oy + y1, ox + x2, oy + y2], color_of[o["object_id"]],
                      3 if o["object_id"] in targets else 2, o["object_id"], f_box, (ox, oy))

        y = oy
        draw.text((text_x, y), "Objects (thick box = target of an instruction)", fill="black", font=f_bold)
        y += LINE_H + 2
        for o in objs:
            line = f"{o['object_id']}  [{', '.join(map(str, o['bbox_px']))}]  {o['label']}"
            draw.rectangle([text_x, y + 3, text_x + 10, y + 13], fill=color_of[o["object_id"]])
            for part in _wrap(draw, line, f_text, TEXT_W - 18):
                draw.text((text_x + 16, y), part, fill="black", font=f_text)
                y += LINE_H
        y += 6
        draw.text((text_x, y), "Instructions", fill="black", font=f_bold)
        y += LINE_H + 2
        for r, line in zip(items, item_lines(manifest, name)):
            color = color_of.get(r["target_object_id"], ABSENT_COLOR)
            for part in _wrap(draw, line, f_text, TEXT_W - 18):
                draw.text((text_x + 16, y), part, fill=color, font=f_text)
                y += LINE_H
        if y > oy + IMG_H + PAD:
            raise ValueError(f"{name}: the text column does not fit beside the image; shorten labels "
                             f"or raise ROW_H in tools/contact_sheet.py")

    Path(out_png).parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_png, format="PNG")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--objects", default=str(ROOT / "data" / "objects.json"))
    ap.add_argument("--manifest", default=str(ROOT / "data" / "manifest.jsonl"))
    ap.add_argument("--images", default=str(ROOT / "data" / "images"))
    ap.add_argument("--out", default=str(ROOT / "reports" / "data" / "contact_sheet.png"))
    args = ap.parse_args(argv)
    make_contact_sheet(args.objects, args.manifest, args.images, args.out)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

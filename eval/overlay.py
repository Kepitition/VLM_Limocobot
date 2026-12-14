"""Draw one scored answer on its image: green = correct box, red = predicted box (Pillow only)."""
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

GT_COLOR = (0, 255, 0)
PRED_COLOR = (255, 0, 0)
LINE_WIDTH = 2
CAPTION_LINE_H = 14


def draw_overlay(image_path, out_path, gt_box: list[float] | None, pred_box: list[float] | None,
                 caption: list[str]) -> None:
    """Write a PNG of the image with both boxes and the caption lines in a strip below it.

    Boxes are pixel boxes [x1, y1, x2, y2] in the image's own coordinates. The predicted
    box's centre, which decides hit or miss, is marked with a small cross.
    """
    img = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(img)  # drawing on the image itself clips boxes to it
    if gt_box is not None:
        draw.rectangle([round(v) for v in gt_box], outline=GT_COLOR, width=LINE_WIDTH)
    if pred_box is not None:
        draw.rectangle([round(v) for v in pred_box], outline=PRED_COLOR, width=LINE_WIDTH)
        cx, cy = round((pred_box[0] + pred_box[2]) / 2), round((pred_box[1] + pred_box[3]) / 2)
        draw.line([(cx - 5, cy), (cx + 5, cy)], fill=PRED_COLOR, width=LINE_WIDTH)
        draw.line([(cx, cy - 5), (cx, cy + 5)], fill=PRED_COLOR, width=LINE_WIDTH)

    w, h = img.size
    canvas = Image.new("RGB", (w, h + CAPTION_LINE_H * len(caption) + 6), (0, 0, 0))
    canvas.paste(img, (0, 0))
    text = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    for i, line in enumerate(caption):
        text.text((4, h + 3 + i * CAPTION_LINE_H), line, fill=(255, 255, 255), font=font)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)

"""Convert a model's box coordinates to pixels in the original image. Pure Python."""
from __future__ import annotations

MODES = ("norm1000", "model_px")


def to_pixels(bbox: list[float], mode: str, image_wh: tuple[int, int],
              model_wh: tuple[int, int] | None = None) -> list[float]:
    """Return [x1, y1, x2, y2] in original-image pixels, with x1 <= x2, y1 <= y2, clamped to the image.

    mode="norm1000": the model's coordinates are 0-1000 relative to the image (x*W/1000, y*H/1000).
    mode="model_px": the model's coordinates are pixels of the resized image it saw (model_wh).
    """
    if len(bbox) != 4:
        raise ValueError(f"bbox must have 4 numbers, got {bbox!r}")
    w, h = image_wh
    if mode == "norm1000":
        sx_num, sx_den, sy_num, sy_den = w, 1000, h, 1000
    elif mode == "model_px":
        if model_wh is None:
            raise ValueError("mode 'model_px' needs model_wh")
        sx_num, sx_den, sy_num, sy_den = w, model_wh[0], h, model_wh[1]
    else:
        raise ValueError(f"unknown coord mode {mode!r}; expected one of {MODES}")

    x1, y1, x2, y2 = (float(v) for v in bbox)
    x1, x2 = x1 * sx_num / sx_den, x2 * sx_num / sx_den
    y1, y2 = y1 * sy_num / sy_den, y2 * sy_num / sy_den
    x1, x2 = min(x1, x2), max(x1, x2)
    y1, y2 = min(y1, y2), max(y1, y2)
    clamp = lambda v, hi: min(max(v, 0.0), float(hi))
    return [clamp(x1, w), clamp(y1, h), clamp(x2, w), clamp(y2, h)]


def point_to_pixels(pt: list[float], mode: str, image_wh: tuple[int, int],
                    model_wh: tuple[int, int] | None = None) -> list[float]:
    """Return [x, y] in original-image pixels, clamped to the image; same modes as to_pixels."""
    if len(pt) != 2:
        raise ValueError(f"point must have 2 numbers, got {pt!r}")
    x1, y1, _, _ = to_pixels([pt[0], pt[1], pt[0], pt[1]], mode, image_wh, model_wh)
    return [x1, y1]

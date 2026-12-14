"""Tests for vlm.coords.to_pixels: model box coordinates -> pixel box in the original image."""
import pytest

from vlm.coords import to_pixels


def test_to_pixels_norm1000():
    assert to_pixels([0, 0, 1000, 1000], "norm1000", (640, 480)) == [0, 0, 640, 480]


def test_to_pixels_norm1000_interior():
    # 250/1000 of 640 = 160, 500/1000 of 480 = 240, 750/1000 of 640 = 480, 1000/1000 of 480 = 480
    assert to_pixels([250, 500, 750, 1000], "norm1000", (640, 480)) == [160, 240, 480, 480]


def test_to_pixels_model_px():
    assert to_pixels([0, 0, 320, 240], "model_px", (640, 480), model_wh=(320, 240)) == [0, 0, 640, 480]


def test_to_pixels_model_px_non_uniform():
    # Model saw 640x448 (height rounded to a multiple of 32): y is scaled by 480/448.
    assert to_pixels([64, 112, 128, 224], "model_px", (640, 480), model_wh=(640, 448)) == [64, 120, 128, 240]


def test_to_pixels_swapped_and_clamped():
    assert to_pixels([1100, 500, -5, 100], "norm1000", (640, 480)) == [0, 48, 640, 240]


def test_to_pixels_model_px_needs_model_wh():
    with pytest.raises(ValueError):
        to_pixels([0, 0, 10, 10], "model_px", (640, 480))


def test_to_pixels_unknown_mode():
    with pytest.raises(ValueError):
        to_pixels([0, 0, 10, 10], "norm1", (640, 480))


# --- V6: points ---------------------------------------------------------------------------------

from vlm.coords import point_to_pixels  # noqa: E402


def test_point_to_pixels_norm1000():
    assert point_to_pixels([500, 500], "norm1000", (640, 480)) == [320, 240]


def test_point_to_pixels_model_px():
    assert point_to_pixels([320, 224], "model_px", (640, 480), model_wh=(640, 448)) == [320, 240]


def test_point_to_pixels_clamped():
    assert point_to_pixels([1200, -10], "norm1000", (640, 480)) == [640, 0]

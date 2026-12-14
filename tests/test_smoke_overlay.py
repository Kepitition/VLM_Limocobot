"""Tests for tools/smoke_overlay.py: both coordinate readings of a recorded box, and the overlay PNG."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from smoke_overlay import candidate_boxes, make_overlays  # noqa: E402


def rec(bbox, found=True, model_wh=(640, 480), item_id="smoke_018_q01", seed=0):
    parsed = {"found": found, "bbox": bbox, "label": "bag" if found else None, "n_boxes": 1 if found else 0}
    return {"item_id": item_id, "image": "img_018.jpg", "instruction": "Go to the black bag on the floor.",
            "seed": seed, "model": "qwen3.5-9b", "mode": "nothink", "parsed": parsed,
            "model_image_wh": list(model_wh), "image_wh": [640, 480], "finish_reason": "stop"}


def test_candidate_boxes_reads_the_box_both_ways():
    # norm1000: 500/1000 of 640 = 320, of 480 = 240. model_px (model saw 640x480): 500 px, y clamped to 480.
    assert candidate_boxes(rec([0, 0, 500, 500])) == {"norm1000": [0, 0, 320, 240], "model_px": [0, 0, 500, 480]}


def test_candidate_boxes_none_when_not_found_or_unparsed():
    assert candidate_boxes(rec(None, found=False)) == {}
    assert candidate_boxes(dict(rec([0, 0, 1, 1]), parsed=None)) == {}


def test_make_overlays_writes_one_png_per_record(tmp_path):
    Image = pytest.importorskip("PIL.Image")
    run = tmp_path / "run"
    run.mkdir()
    images = tmp_path / "images"
    images.mkdir()
    Image.new("RGB", (640, 480), "gray").save(images / "img_018.jpg")
    lines = [rec([100, 200, 300, 400]), rec(None, found=False, item_id="smoke_018_q03")]
    (run / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in lines), encoding="utf-8")
    written = make_overlays(str(run), str(images), objects_path=None)
    assert sorted(Path(p).name for p in written) == ["smoke_018_q01_s0.png", "smoke_018_q03_s0.png"]
    with Image.open(written[0]) as im:
        assert im.size[0] >= 640 and im.size[1] >= 480

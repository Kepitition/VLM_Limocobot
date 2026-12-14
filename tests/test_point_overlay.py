"""Tests for tools/point_overlay.py: overlays for point runs (points, boxes, avoid, projected stop point)."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from point_overlay import make_point_overlays, stop_pixel  # noqa: E402

FX = FY = 489.27
CX, CY = 325.64, 213.73
K = [FX, 0.0, CX, 0.0, FY, CY, 0.0, 0.0, 1.0]
T_BASE_CAM = [[0, 0, 1, 0.18], [-1, 0, 0, 0], [0, -1, 0, 0.2], [0, 0, 0, 1]]


def test_stop_pixel_projects_a_floor_point_ahead():
    # Stop 2.0 m ahead in base_link on a floor 0.3 m below the camera (camera at base z 0.2 -> floor z -0.1).
    # Optical point (0, 0.3, 1.82): u = cx, v = cy + fy * 0.3 / 1.82.
    u, v = stop_pixel([2.0, 0.0, 0.0], T_BASE_CAM, K, camera_height_m=0.3)
    assert u == pytest.approx(CX) and v == pytest.approx(CY + FY * 0.3 / 1.82)


def test_stop_pixel_behind_the_robot_is_none():
    assert stop_pixel([-1.0, 0.0, 3.14], T_BASE_CAM, K, camera_height_m=0.3) is None


def test_make_point_overlays_writes_one_png_per_record(tmp_path):
    Image = pytest.importorskip("PIL.Image")
    images = tmp_path / "images"
    images.mkdir()
    Image.new("RGB", (640, 480), "gray").save(images / "v06_kf008.jpg")
    frames = tmp_path / "frames.jsonl"
    frames.write_text(json.dumps({"frame_id": "v06_kf008", "K": K, "T_base_cam": T_BASE_CAM}) + "\n", encoding="utf-8")
    run = tmp_path / "run"
    run.mkdir()
    recs = [{"item_id": "v06_kf008_avoid", "image": "v06_kf008.jpg", "seed": 0,
             "instruction": "Go to the bag, but keep as far as possible from the red box.",
             "parsed": {"found": True}, "point_px": [600, 260], "bbox_px": [560, 210, 640, 270],
             "avoid_px": [{"label": "red box", "point_px": [495, 300], "bbox_px": [460, 285, 535, 318]}]},
            {"item_id": "v06_kf008_target_go", "image": "v06_kf008.jpg", "seed": 0, "instruction": "Go to the bag.",
             "parsed": None, "point_px": None, "bbox_px": None, "avoid_px": []}]
    (run / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs), encoding="utf-8")
    located = [{"item_id": "v06_kf008_avoid", "found": True, "no_depth": False, "depth_source": "depth",
                "p_base": [2.5, -0.8, 0.0], "stop_base": [2.0, -0.6, -0.3], "camera_height_m": None, "avoid": []},
               {"item_id": "v06_kf008_target_go", "found": False, "no_depth": False, "depth_source": None,
                "p_base": None, "stop_base": None, "camera_height_m": None, "avoid": []}]
    (run / "located.jsonl").write_text("".join(json.dumps(r) + "\n" for r in located), encoding="utf-8")
    out = tmp_path / "out"
    written = make_point_overlays(str(run), str(frames), str(images), str(out), prefix="A_")
    assert sorted(Path(p).name for p in written) == ["A_v06_kf008_avoid_s0.png", "A_v06_kf008_target_go_s0.png"]
    with Image.open(written[0]) as im:
        assert im.size[0] == 640 and im.size[1] > 480

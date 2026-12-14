"""Tests for vlm.locate: run records + frames.jsonl + depth PNGs -> located.jsonl (numpy + Pillow, host)."""
import json
import math

import numpy as np
import pytest
from PIL import Image

from vlm.locate import main

FX = FY = 489.27
CX, CY = 325.64, 213.73
K = [FX, 0.0, CX, 0.0, FY, CY, 0.0, 0.0, 1.0]
# Camera optical frame -> base_link: optical z = base x, optical x = -base y, optical y = -base z; at (0.18, 0, 0.2).
T_BASE_CAM = [[0, 0, 1, 0.18], [-1, 0, 0, 0], [0, -1, 0, 0.2], [0, 0, 0, 1]]
# base_link -> odom: robot at (1, 2), facing +y (yaw 90 deg).
T_ODOM_BASE = [[0, -1, 0, 1], [1, 0, 0, 2], [0, 0, 1, 0], [0, 0, 0, 1]]


def frame(frame_id):
    return {"frame_id": frame_id, "bag": "drive_test_video_06", "t_ns": 0, "t_rel_s": 0.0,
            "image": f"{frame_id}.jpg", "depth": f"depth/{frame_id}.png", "depth_dt_ms": 5.0, "K": K,
            "color_wh": [640, 480], "depth_wh": [640, 400], "depth_offset_uv": [0, 0],
            "T_base_cam": T_BASE_CAM, "T_odom_base": T_ODOM_BASE, "sha256_image": "x", "sha256_depth": "x"}


def floor_depth_mm(height_m=0.30):
    v = np.arange(400, dtype=float)[:, None] * np.ones((1, 640))
    with np.errstate(divide="ignore"):
        z = np.where(v > CY, height_m * FY / (v - CY), 0.0)
    return np.round(np.where((z >= 0.1) & (z <= 8.0), z, 0.0) * 1000).astype(np.uint16)


def rec(item_id, point_px, found=True, bbox_px=None, avoid_px=(), parsed=True):
    frame_id = "_".join(item_id.split("_")[:2])          # v06_kf000_target_go -> v06_kf000
    p = {"found": found, "point": [0, 0] if found else None, "bbox": None, "label": None, "avoid": [],
         "n_points": int(found)} if parsed else None
    return {"item_id": item_id, "image": f"{frame_id}.jpg", "seed": 0, "parsed": p,
            "point_px": point_px if (parsed and found) else None, "bbox_px": bbox_px, "avoid_px": list(avoid_px)}


@pytest.fixture
def setup(tmp_path):
    """Frame kf000: a wall of 2.0 m everywhere. Frame kf001: a floor 0.30 m below the camera,
    with no depth in a 21x21 hole around the B query pixel."""
    root = tmp_path / "bags_v2"
    (root / "depth").mkdir(parents=True)
    Image.fromarray(np.full((400, 640), 2000, dtype=np.uint16)).save(root / "depth" / "v06_kf000.png")
    floor = floor_depth_mm(0.30)
    qv = int(round(CY + 0.15 * FY))
    floor[qv - 10:qv + 11, int(CX) - 10:int(CX) + 11] = 0
    Image.fromarray(floor).save(root / "depth" / "v06_kf001.png")
    frames = root / "frames.jsonl"
    frames.write_text("".join(json.dumps(frame(f)) + "\n" for f in ("v06_kf000", "v06_kf001")), encoding="utf-8")
    run = tmp_path / "run"
    run.mkdir()
    return root, frames, run


def run_locate(setup, records, method):
    root, frames, run = setup
    (run / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    assert main([str(run), "--frames", str(frames), "--data-root", str(root), "--method", method]) == 0
    return [json.loads(l) for l in (run / "located.jsonl").read_text(encoding="utf-8").splitlines()]


def test_locate_A_found(setup):
    [out] = run_locate(setup, [rec("v06_kf000_target_go", [CX, CY], bbox_px=[300, 190, 350, 240])], "A")
    assert out["frame_id"] == "v06_kf000" and out["method"] == "A" and out["found"] is True
    assert out["depth_source"] == "depth" and out["no_depth"] is False and out["depth_m"] == pytest.approx(2.0)
    assert out["p_cam"] == pytest.approx([0, 0, 2.0], abs=1e-6)
    assert out["p_base"] == pytest.approx([2.18, 0, 0.2], abs=1e-6)
    assert out["p_odom"] == pytest.approx([1.0, 4.18, 0.2], abs=1e-6)
    assert out["stop_base"] == pytest.approx([1.68, 0, 0], abs=1e-6)
    assert out["stop_odom"] == pytest.approx([1.0, 3.68, math.pi / 2], abs=1e-6)
    assert out["depth_box_m"] == pytest.approx(2.0)
    assert out["camera_height_m"] is None


def test_locate_A_no_depth(setup):
    [out] = run_locate(setup, [rec("v06_kf000_target_go", [CX, 450])], "A")   # below the depth rows
    assert out["found"] is True and out["no_depth"] is True and out["depth_source"] is None
    assert out["p_cam"] is None and out["p_base"] is None and out["stop_base"] is None and out["stop_odom"] is None


def test_locate_B_floor_plane_fallback(setup):
    [out] = run_locate(setup, [rec("v06_kf001_target_where", [CX, CY + 0.15 * FY])], "B")
    assert out["depth_source"] == "floor_plane" and out["no_depth"] is False
    assert out["camera_height_m"] == pytest.approx(0.30, abs=0.01)
    assert out["p_cam"] == pytest.approx([0.0, 0.3, 2.0], abs=0.03)
    assert out["p_base"] == pytest.approx([2.18, 0.0, -0.1], abs=0.03)
    assert out["stop_base"] == pytest.approx([1.68, 0.0, 0.0], abs=0.03)   # 0.5 m before the floor point


def test_locate_B_direct_floor_depth(setup):
    [out] = run_locate(setup, [rec("v06_kf001_target_where", [CX, CY + 0.15 * FY + 30])], "B")  # outside the hole
    assert out["depth_source"] == "depth"
    assert out["camera_height_m"] == pytest.approx(0.30, abs=0.01)


def test_locate_not_found_record(setup):
    outs = run_locate(setup, [rec("v06_kf000_target_go", None, found=False),
                              rec("v06_kf000_target_where", None, parsed=False)], "A")
    for out in outs:
        assert out["found"] is False and out["no_depth"] is False
        assert all(out[k] is None for k in ("depth_m", "depth_source", "p_cam", "p_base", "p_odom",
                                            "stop_base", "stop_odom", "depth_box_m"))


def test_locate_avoid_entries(setup):
    avoid = [{"label": "red box", "point_px": [CX, CY], "bbox_px": None},
             {"label": "red box", "point_px": None, "bbox_px": [CX - 10, CY - 10, CX + 10, CY + 10]},
             {"label": "red box", "point_px": [CX, 450], "bbox_px": None}]
    # The bag is out of view, the red box isn't: avoid entries are located anyway.
    [out] = run_locate(setup, [rec("v06_kf000_avoid", None, found=False, avoid_px=avoid)], "A")
    a, b, c = out["avoid"]
    assert a["label"] == "red box" and a["no_depth"] is False
    assert a["p_base"] == pytest.approx([2.18, 0, 0.2], abs=1e-6) and a["p_odom"] == pytest.approx([1, 4.18, 0.2], abs=1e-6)
    assert b["p_base"] == pytest.approx([2.18, 0, 0.2], abs=1e-6)          # box centre when there is no point
    assert c["no_depth"] is True and c["p_base"] is None and c["p_odom"] is None


def test_locate_refuses_unknown_frame(setup):
    with pytest.raises(SystemExit):
        run_locate(setup, [rec("d07_kf999_target_go", [CX, CY])], "A")


def test_locate_B_stop_has_the_same_standoff_as_A(setup):
    # B's floor point is where the bag meets the floor, so B stops 0.5 m before it too.
    [out] = run_locate(setup, [rec("v06_kf000_target_where", [CX, CY])], "B")   # 2 m wall: p_base (2.18, 0, 0.2)
    assert out["p_base"] == pytest.approx([2.18, 0, 0.2], abs=1e-6)
    assert out["stop_base"] == pytest.approx([1.68, 0, 0], abs=1e-6)
    assert out["stop_odom"] == pytest.approx([1.0, 3.68, math.pi / 2], abs=1e-6)


# --- exploratory path job: method "path" -------------------------------------------------------------

def path_rec(item_id, path_px, red_px, found=True):
    return {"item_id": item_id, "image": "v06_kf002.jpg", "seed": 0,
            "parsed": {"found": found, "point": [0, 0] if found else None} if found is not None else None,
            "point_px": path_px[-1] if (found and path_px) else None, "bbox_px": None,
            "path_px": path_px if found else None,
            "avoid_px": [{"label": "red box", "point_px": red_px, "bbox_px": None}] if red_px else []}


@pytest.fixture
def floor_setup(tmp_path):
    root = tmp_path / "bags_v2"
    (root / "depth").mkdir(parents=True)
    Image.fromarray(floor_depth_mm(0.30)).save(root / "depth" / "v06_kf002.png")
    frames = root / "frames.jsonl"
    frames.write_text(json.dumps(frame("v06_kf002")) + "\n", encoding="utf-8")
    run = tmp_path / "run"
    run.mkdir()
    return root, frames, run


def px(z, lateral_right=0.0):
    """The image pixel of the floor point z m ahead (optical) and lateral_right m to the right."""
    return [CX + FX * lateral_right / z, CY + FY * 0.30 / z]


def test_locate_path_measures_the_detour_around_the_red_box(floor_setup):
    # Path: 1.0 m ahead, then 1.5 m ahead and 0.3 m to the right, then the stop 2.0 m ahead. Red box 1.5 m straight ahead.
    path = [px(1.0), px(1.5, 0.3), px(2.0)]
    [out] = run_locate(floor_setup, [path_rec("v06_kf002_avoid", path, px(1.5))], "path")
    assert out["method"] == "path" and out["found"] is True and out["no_depth"] is False
    assert [c for p in out["path_base"] for c in p[:2]] == pytest.approx([1.18, 0.0, 1.68, -0.3, 2.18, 0.0], abs=0.03)
    assert out["redbox_base"][:2] == pytest.approx([1.68, 0.0], abs=0.03)
    assert out["stop_base"][:2] == pytest.approx([2.18, 0.0], abs=0.03)
    assert out["d_straight_redbox_m"] == pytest.approx(0.0, abs=0.03)       # the straight line runs over the box
    assert out["d_path_redbox_m"] == pytest.approx(0.257, abs=0.03)         # the path keeps ~0.26 m away
    assert out["camera_height_m"] == pytest.approx(0.30, abs=0.01)


def test_locate_path_not_found_and_no_red_box(floor_setup):
    outs = run_locate(floor_setup, [path_rec("v06_kf002_avoid", None, None, found=False),
                                    path_rec("v06_kf002_target_go", [px(1.0), px(2.0)], None)], "path")
    assert outs[0]["found"] is False and outs[0]["path_base"] is None and outs[0]["d_path_redbox_m"] is None
    assert outs[1]["found"] is True and outs[1]["redbox_base"] is None and outs[1]["d_path_redbox_m"] is None


def test_locate_path_uses_depth_first_then_the_floor_plane(tmp_path):
    # The model ends its path ON the bag (above the horizon): depth there gives the bag's distance.
    # A floor point inside a depth hole falls back to the floor plane.
    root = tmp_path / "bags_v2"
    (root / "depth").mkdir(parents=True)
    d = floor_depth_mm(0.30)
    d[180:231, 300:351] = 2000                                   # an object 2 m ahead, above the horizon
    hole_v, hole_u = int(round(CY + FY * 0.30 / 1.5)), int(CX)
    d[hole_v - 10:hole_v + 11, hole_u - 10:hole_u + 11] = 0      # no depth around the 1.5 m floor point
    Image.fromarray(d).save(root / "depth" / "v06_kf002.png")
    frames = root / "frames.jsonl"
    frames.write_text(json.dumps(frame("v06_kf002")) + "\n", encoding="utf-8")
    run = tmp_path / "run"
    run.mkdir()
    path = [px(1.0), px(1.5), [CX, 200.0]]                       # floor (depth), floor (hole -> plane), on the object
    [out] = run_locate((root, frames, run), [path_rec("v06_kf002_avoid", path, None)], "path")
    assert out["no_depth"] is False and out["path_source"] == ["depth", "floor_plane", "depth"]
    assert [c for p in out["path_base"] for c in p[:2]] == pytest.approx([1.18, 0.0, 1.68, 0.0, 2.18, 0.0], abs=0.03)


def test_locate_record_without_robot_pose_gives_relative_positions_only():
    from vlm.locate import locate_record
    f = {k: v for k, v in frame("v06_kf000").items() if k != "T_odom_base"}
    out = locate_record(rec("v06_kf000_target_go", [CX, CY]), f, np.full((400, 640), 2000, dtype=np.uint16), "A")
    assert out["stop_base"] == pytest.approx([1.68, 0, 0], abs=1e-6)
    assert out["p_odom"] is None and out["stop_odom"] is None


def test_locate_auto_picks_method_per_record(setup):
    a = dict(rec("v06_kf000_target_go", [CX, CY]), point_kind="object")
    b = dict(rec("v06_kf000_avoid", [CX, CY]), point_kind="floor")
    outs = run_locate(setup, [a, b], "auto")
    assert [o["method"] for o in outs] == ["A", "B"]

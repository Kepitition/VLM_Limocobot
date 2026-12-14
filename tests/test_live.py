"""Tests for vlm.live: one robot frame (RGB + depth + K + camera pose) -> a goal relative to the robot (host, no torch)."""
import math

import numpy as np
import pytest

from vlm.live import LiveVLM, depth_to_mm, goal_from_answer

FX = FY = 489.27
CX, CY = 325.64, 213.73
K = [FX, 0.0, CX, 0.0, FY, CY, 0.0, 0.0, 1.0]
# optical z = base x, optical x = -base y, optical y = -base z; camera at (0.18, 0, 0.2) in base_link
T_BASE_CAM = [[0, 0, 1, 0.18], [-1, 0, 0, 0], [0, -1, 0, 0.2], [0, 0, 0, 1]]
WALL = np.full((400, 640), 2000, dtype=np.uint16)      # everything 2 m ahead


def norm1000(u, v):
    return [u * 1000 / 640, v * 1000 / 480]


def answer(u, v, found=True):
    if not found:
        return '{"found": false, "point_2d": null, "bbox_2d": null, "label": null}'
    x, y = norm1000(u, v)
    return f'```json\n{{"found": true, "point_2d": [{x}, {y}], "bbox_2d": [400, 300, 600, 500], "label": "chair"}}\n```'


def test_goal_relative_to_the_robot():
    g = goal_from_answer(answer(CX, CY), WALL, K, T_BASE_CAM)
    assert g["found"] is True and g["no_depth"] is False and g["frame"] == "base_link" and g["label"] == "chair"
    assert g["object_base"] == pytest.approx([2.18, 0.0, 0.2], abs=1e-3)
    assert (g["x"], g["y"], g["yaw"]) == pytest.approx((1.68, 0.0, 0.0), abs=1e-3)   # 0.5 m before it, facing it
    assert g["distance_m"] == pytest.approx(2.18, abs=1e-3)
    assert g["point_px"] == pytest.approx([CX, CY], abs=0.01)
    assert g["goal_odom"] is None                                       # no robot pose given: relative only


def test_goal_in_odom_when_the_robot_pose_is_given():
    T_odom_base = [[0, -1, 0, 1], [1, 0, 0, 2], [0, 0, 1, 0], [0, 0, 0, 1]]   # at (1, 2), facing +y
    g = goal_from_answer(answer(CX, CY), WALL, K, T_BASE_CAM, T_odom_base=T_odom_base)
    assert g["goal_odom"] == pytest.approx([1.0, 3.68, math.pi / 2], abs=1e-3)


def test_not_found_unreadable_and_no_depth():
    nf = goal_from_answer(answer(0, 0, found=False), WALL, K, T_BASE_CAM)
    assert nf["found"] is False and nf["x"] is None and nf["parse_error"] is None
    bad = goal_from_answer("I see a chair somewhere.", WALL, K, T_BASE_CAM)
    assert bad["found"] is False and bad["parse_error"]
    nd = goal_from_answer(answer(CX, 450), WALL, K, T_BASE_CAM)          # below the depth rows
    assert nd["found"] is True and nd["no_depth"] is True and nd["x"] is None


def test_depth_in_metres_is_converted_to_millimetres():
    assert depth_to_mm(np.full((2, 2), 1.5, dtype=np.float32)).tolist() == [[1500, 1500], [1500, 1500]]
    assert depth_to_mm(np.full((2, 2), np.nan, dtype=np.float32)).tolist() == [[0, 0], [0, 0]]
    mm = np.full((2, 2), 1234, dtype=np.uint16)
    assert depth_to_mm(mm) is mm


class FakeEngine:
    def __init__(self, raw):
        self.raw, self.calls = raw, []

    def generate(self, image, system, user, think, gen, seed):
        self.calls.append({"image": image, "user": user, "think": think, "gen": gen, "seed": seed})
        return {"raw_text": self.raw, "n_input_tokens": 400, "n_output_tokens": 40, "finish_reason": "stop",
                "latency_s": 3.2, "model_image_wh": [640, 480]}


def test_live_vlm_wires_prompt_engine_and_geometry(tmp_path):
    Image = pytest.importorskip("PIL.Image")
    prompt = tmp_path / "p.txt"
    prompt.write_text("{instruction}\nReply with JSON.", encoding="utf-8")
    eng = FakeEngine(answer(CX, CY))
    vlm = LiveVLM(prompt_path=str(prompt), engine=eng)
    g = vlm.infer(Image.new("RGB", (640, 480)), WALL, K, T_BASE_CAM, "Go to the chair.")
    call = eng.calls[0]
    assert call["user"] == "Go to the chair.\nReply with JSON." and call["think"] is False and call["seed"] == 0
    assert call["gen"]["max_new_tokens"] == 2048 and call["gen"]["temperature"] == 0.7   # 9B thinking-off settings
    assert g["found"] is True and (g["x"], g["y"]) == pytest.approx((1.68, 0.0), abs=1e-3)
    assert g["latency_s"] == 3.2 and g["raw_text"] == eng.raw and g["prompt_sha256"]


# --- search version (2026-12-02): an action for the robot -------------------------------------------

@pytest.mark.parametrize("raw,depth,action", [
    (answer(CX, CY), WALL, "go_to"),                         # found, with depth: drive there
    (answer(0, 0, found=False), WALL, "search"),             # sure it is not in view: turn and look again
    ("I think there is a chair.", WALL, "none"),            # unreadable: don't move
    (answer(CX, 450), WALL, "none"),                         # found but no depth at the point: don't move
])
def test_goal_action(raw, depth, action):
    assert goal_from_answer(raw, depth, K, T_BASE_CAM)["action"] == action


# --- method B (floor point, as prompt B / go_to_object_search_v4): floor-plane fallback ----------------

def floor_with_hole(height_m=0.30, hole_v=None, hole_u=None):
    v = np.arange(400, dtype=float)[:, None] * np.ones((1, 640))
    with np.errstate(divide="ignore"):
        z = np.where(v > CY, height_m * FY / (v - CY), 0.0)
    d = np.round(np.where((z >= 0.1) & (z <= 8.0), z, 0.0) * 1000).astype(np.uint16)
    if hole_v is not None:
        d[hole_v - 10:hole_v + 11, hole_u - 10:hole_u + 11] = 0
    return d


def test_method_b_floor_point_uses_the_floor_plane_where_depth_is_missing():
    u, v = CX, CY + 0.15 * FY                                   # the floor 2.0 m ahead (optical)
    depth = floor_with_hole(hole_v=int(round(v)), hole_u=int(CX))
    a = goal_from_answer(answer(u, v), depth, K, T_BASE_CAM)                  # method A: no depth -> none
    assert a["action"] == "none" and a["no_depth"] is True
    b = goal_from_answer(answer(u, v), depth, K, T_BASE_CAM, method="B")
    assert b["action"] == "go_to" and b["depth_source"] == "floor_plane" and b["method"] == "B"
    assert (b["x"], b["y"], b["yaw"]) == pytest.approx((1.68, 0.0, 0.0), abs=0.03)   # 0.5 m before the floor point


def test_live_vlm_passes_the_method_on(tmp_path):
    Image = pytest.importorskip("PIL.Image")
    prompt = tmp_path / "p.txt"
    prompt.write_text("{instruction}", encoding="utf-8")
    u, v = CX, CY + 0.15 * FY
    vlm = LiveVLM(prompt_path=str(prompt), engine=FakeEngine(answer(u, v)), method="B")
    g = vlm.infer(Image.new("RGB", (640, 480)), floor_with_hole(hole_v=int(round(v)), hole_u=int(CX)), K,
                  T_BASE_CAM, "Go to the chair.")
    assert g["method"] == "B" and g["action"] == "go_to"

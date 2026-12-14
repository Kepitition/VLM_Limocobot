"""Tests for the action version of vlm.live (master prompt M2, master_action_phase_v1): the robot passes the phase,
the VLM answers the motion to do on arrival. Host, no torch."""
import json
import math

import numpy as np
import pytest

from vlm.live import LiveVLM, master_goal_from_answer

FX = FY = 489.27
CX, CY = 325.64, 213.73
K = [FX, 0.0, CX, 0.0, FY, CY, 0.0, 0.0, 1.0]
T_BASE_CAM = [[0, 0, 1, 0.18], [-1, 0, 0, 0], [0, -1, 0, 0.2], [0, 0, 0, 1]]
WALL = np.full((400, 640), 2000, dtype=np.uint16)      # everything 2 m ahead
ACTIONS = {"circle": ["circle", "go around"], "star": ["star"], "snake": ["snake", "zigzag"]}


def floor(height_m=0.20):
    """A flat floor, camera height_m above it, nothing else."""
    v = np.arange(400, dtype=float)[:, None] * np.ones((1, 640))
    with np.errstate(divide="ignore"):
        z = np.where(v > CY, height_m * FY / (v - CY), 0.0)
    return np.round(np.where((z >= 0.1) & (z <= 8.0), z, 0.0) * 1000).astype(np.uint16)


def n1000(u, v):
    return [round(u * 1000 / 640, 2), round(v * 1000 / 480, 2)]


def approach(u=None, v=None, motion="circle"):
    if u is None:
        return json.dumps({"found": False, "point_2d": None, "label": None, "on_arrival": motion})
    return json.dumps({"found": True, "point_2d": n1000(u, v), "label": "red box", "on_arrival": motion})


def arrived(u=None, v=None, motion="circle"):
    if u is None:
        return json.dumps({"action": motion, "found": False, "point_2d": None, "label": None})
    return json.dumps({"action": motion, "found": True, "point_2d": n1000(u, v), "label": "red box"})


def go(raw, depth, phase, **kw):
    return master_goal_from_answer(raw, depth, K, T_BASE_CAM, phase=phase, actions=ACTIONS, **kw)


# --- approach: a floor stop point (method B), plus the motion for later ----------------------------------

def test_approach_found_drives_to_the_floor_point_and_reports_the_motion():
    v = CY + 0.20 * FY / 1.5                                    # floor 1.5 m ahead (optical z)
    g = go(approach(CX, v, "go around"), floor(), "approach")
    assert g["action"] == "go_to" and g["phase"] == "approach" and g["method"] == "B"
    assert g["motion"] == "circle" and g["motion_raw"] == "go around"
    assert (g["x"], g["y"], g["yaw"]) == pytest.approx((1.18, 0.0, 0.0), abs=0.03)   # 0.5 m before the point
    assert g["center"] is None and g["bbox_px"] is None and g["frame"] == "base_link"


def test_approach_not_found_is_search_and_still_reports_the_motion():
    g = go(approach(motion="star"), floor(), "approach")
    assert g["action"] == "search" and g["found"] is False and g["motion"] == "star" and g["x"] is None


def test_approach_close_enough_is_reached():
    v = CY + 0.20 * FY / 0.85                                   # floor point 0.85 m ahead of the camera
    g = go(approach(CX, v), floor(), "approach")                # stop 0.18 + 0.85 - 0.5 = 0.53 m ahead
    assert g["action"] == "go_to"
    g = go(approach(CX, v), floor(), "approach", reach_m=0.6)
    assert g["action"] == "reached" and g["x"] == pytest.approx(0.53, abs=0.03)


def test_approach_unreadable_or_no_position_is_none():
    assert go("I see a box.", floor(), "approach")["action"] == "none"
    assert go(approach(CX, 470), np.zeros((400, 640), np.uint16), "approach")["action"] == "none"


# --- arrived: the motion and its centre, a point on the object (method A) ---------------------------------

def test_arrived_motion_around_the_object_centre():
    g = go(arrived(CX, CY, "zigzag"), WALL, "arrived")
    assert g["action"] == "do_motion" and g["motion"] == "snake" and g["method"] == "A"
    assert g["center"] == pytest.approx([2.18, 0.0], abs=1e-3) and g["center_source"] == "object"
    assert g["distance_m"] == pytest.approx(2.18, abs=1e-3)
    assert g["x"] is None and g["y"] is None and g["yaw"] is None         # no drive goal when arrived


def test_arrived_center_in_odom_when_the_robot_pose_is_given():
    T_odom_base = [[0, -1, 0, 1], [1, 0, 0, 2], [0, 0, 1, 0], [0, 0, 0, 1]]   # at (1, 2), facing +y
    g = go(arrived(CX, CY), WALL, "arrived", T_odom_base=T_odom_base)
    assert g["center_odom"] == pytest.approx([1.0, 4.18], abs=1e-3)


@pytest.mark.parametrize("raw,action,center_source", [
    (arrived(motion="circle"), "do_motion", "default"),        # object not found: the default centre ahead
    (arrived(CX, 470, "circle"), "do_motion", "default"),      # found, no depth there: the default centre
    (arrived(CX, CY, "none"), "done", None),                   # no motion asked: done
    (arrived(CX, CY, "stop there"), "done", None),
    (arrived(CX, CY, "spin twice"), "unsupported", None),      # a motion the robot can't do
    (arrived(CX, CY, "unsupported"), "unsupported", None),
    ("not json", "none", None),                                # unreadable: ask again
])
def test_arrived_actions(raw, action, center_source):
    g = go(raw, WALL, "arrived", default_center_ahead_m=0.8)
    assert g["action"] == action and g["center_source"] == center_source
    if center_source == "default":
        assert g["center"] == [0.8, 0.0]


def test_phase_is_checked():
    with pytest.raises(ValueError):
        go(arrived(CX, CY), WALL, "driving")


# --- LiveVLM: deploy.json, the {phase} and {actions} slots ----------------------------------------------

class FakeEngine:
    def __init__(self, raw):
        self.raw, self.calls = raw, []

    def generate(self, image, system, user, think, gen, seed):
        self.calls.append({"user": user, "think": think, "seed": seed})
        return {"raw_text": self.raw, "n_input_tokens": 400, "n_output_tokens": 30, "finish_reason": "stop",
                "latency_s": 2.5, "model_image_wh": [640, 480]}


def make_deploy(tmp_path):
    (tmp_path / "prompts").mkdir()
    (tmp_path / "configs").mkdir()
    (tmp_path / "prompts" / "m2.txt").write_text("{instruction}\nphase={phase}\nmotions: {actions}", encoding="utf-8")
    (tmp_path / "configs" / "actions.json").write_text(json.dumps(ACTIONS), encoding="utf-8")
    (tmp_path / "configs" / "models.json").write_text(json.dumps({"qwen3.5-9b": {
        "hf_id": "Qwen/Qwen3.5-9B", "coord_mode": "norm1000",
        "gen": {"nothink": {"max_new_tokens": 2048, "temperature": 0.7}}}}), encoding="utf-8")
    (tmp_path / "deploy.json").write_text(json.dumps({
        "name": "t", "prompt": "prompts/m2.txt", "models": "configs/models.json", "method": "auto",
        "answer_format": "master", "actions": "configs/actions.json", "reach_m": 0.3,
        "default_center_ahead_m": 0.8}), encoding="utf-8")
    return tmp_path


def test_from_deploy_fills_phase_and_actions(tmp_path):
    Image = pytest.importorskip("PIL.Image")
    eng = FakeEngine(arrived(CX, CY, "star"))
    vlm = LiveVLM.from_deploy(make_deploy(tmp_path), engine=eng)
    assert vlm.answer_format == "master" and vlm.actions == ACTIONS
    g = vlm.infer(Image.new("RGB", (640, 480)), WALL, K, T_BASE_CAM, "Go to the red box and do a star.",
                  phase="arrived")
    assert eng.calls[0]["user"] == ('Go to the red box and do a star.\nphase=arrived\n'
                                    'motions: "circle", "star", "snake"')
    assert g["action"] == "do_motion" and g["motion"] == "star" and g["phase"] == "arrived"
    assert g["latency_s"] == 2.5 and g["prompt_sha256"] and g["actions_sha256"]


def test_from_deploy_old_style_deploy_still_works(tmp_path):
    Image = pytest.importorskip("PIL.Image")
    d = make_deploy(tmp_path)
    (d / "prompts" / "b.txt").write_text("{instruction}", encoding="utf-8")
    (d / "deploy.json").write_text(json.dumps({"name": "old", "prompt": "prompts/b.txt",
                                               "models": "configs/models.json", "method": "B"}), encoding="utf-8")
    vlm = LiveVLM.from_deploy(d, engine=FakeEngine('{"found": false, "point_2d": null}'))
    assert vlm.answer_format == "point" and vlm.method == "B"
    g = vlm.infer(Image.new("RGB", (640, 480)), WALL, K, T_BASE_CAM, "Go to the bag.", phase="approach")
    assert g["action"] == "search"

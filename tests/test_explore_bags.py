"""Tests for tools/explore_bags.py: the exploratory supervisor and path jobs (test lists, motion text, scoring)."""
import math

import pytest

from tools.explore_bags import (
    expected_actions, motion_between, motion_text, score_actions, supervisor_items,
)


def pose(x, y, yaw_deg):
    c, s = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    return [[c, -s, 0, x], [s, c, 0, y], [0, 0, 1, 0], [0, 0, 0, 1]]


# --- motion between keyframes ---------------------------------------------------------------------

def test_motion_between_turn_in_place_left():
    dyaw, fwd, left = motion_between(pose(1, 2, 10), pose(1, 2, 42))
    assert dyaw == pytest.approx(32) and fwd == pytest.approx(0) and left == pytest.approx(0)


def test_motion_between_is_in_the_previous_robot_frame():
    # Facing +y (yaw 90), the robot moves 0.5 m along +y: that is 0.5 m forward for the robot.
    dyaw, fwd, left = motion_between(pose(0, 0, 90), pose(0, 0.5, 90))
    assert dyaw == pytest.approx(0) and fwd == pytest.approx(0.5) and left == pytest.approx(0, abs=1e-9)


def test_motion_between_wraps_the_yaw():
    assert motion_between(pose(0, 0, 170), pose(0, 0, -170))[0] == pytest.approx(20)


@pytest.mark.parametrize("dyaw,fwd,left,text", [
    (32.4, 0.05, 0.0, "Since the previous frame (1.0 s earlier) the robot turned 32° to the left and moved 0.05 m forward."),
    (-15.0, 0.0, 0.0, "Since the previous frame (1.0 s earlier) the robot turned 15° to the right and did not move."),
    (0.5, 0.31, 0.02, "Since the previous frame (1.0 s earlier) the robot did not turn and moved 0.31 m forward."),
    (0.0, -0.10, 0.0, "Since the previous frame (1.0 s earlier) the robot did not turn and moved 0.10 m backward."),
])
def test_motion_text(dyaw, fwd, left, text):
    assert motion_text(dyaw, fwd, left, dt_s=1.0) == text


# --- supervisor test list ---------------------------------------------------------------------------

FRAMES = [
    {"frame_id": "v06_kf000", "bag": "drive_test_video_06", "t_ns": 0, "image": "v06_kf000.jpg", "T_odom_base": pose(0, 0, 0)},
    {"frame_id": "v06_kf001", "bag": "drive_test_video_06", "t_ns": 1_000_000_000, "image": "v06_kf001.jpg",
     "T_odom_base": pose(0, 0, 30)},
    {"frame_id": "d07_kf000", "bag": "drive_test_drive_07", "t_ns": 5_000_000_000, "image": "d07_kf000.jpg",
     "T_odom_base": pose(3, 0, 0)},
]
TARGETS = {"v06_kf000": None, "v06_kf001": "v06_kf001_bag", "d07_kf000": None}


def test_supervisor_items_pair_each_keyframe_with_the_previous_one_of_its_bag():
    items = supervisor_items(FRAMES, TARGETS, "Go to the bag.", with_motion=False)
    assert [(i["item_id"], i["prev_image"], i["image"]) for i in items] == [
        ("v06_kf000_sup", "v06_kf000.jpg", "v06_kf000.jpg"),          # first frame of a bag: itself
        ("v06_kf001_sup", "v06_kf000.jpg", "v06_kf001.jpg"),
        ("d07_kf000_sup", "d07_kf000.jpg", "d07_kf000.jpg")]          # never the other bag's last frame
    assert items[1]["target_object_id"] == "v06_kf001_bag" and items[1]["category"] == "target_go"
    assert "prompt_fields" not in items[1]


def test_supervisor_items_with_motion_text():
    items = supervisor_items(FRAMES, TARGETS, "Go to the bag.", with_motion=True)
    assert items[1]["prompt_fields"]["motion"] == \
        "Since the previous frame (1.0 s earlier) the robot turned 30° to the left and did not move."
    assert items[0]["prompt_fields"]["motion"] == "This is the first frame: there is no earlier frame."


# --- scoring the actions ----------------------------------------------------------------------------

def test_expected_actions():
    assert expected_actions({"phase": "search", "bag_visible": "no"}) == {"turn_search"}
    assert expected_actions({"phase": "search", "bag_visible": "partly"}) == {"go_to"}
    assert expected_actions({"phase": "drive", "bag_visible": "yes"}) == {"go_to"}
    assert expected_actions({"phase": "drive", "bag_visible": "no"}) == {"turn_search"}
    assert expected_actions({"phase": "final_turn", "bag_visible": "no"}) == {"arrived_turn"}


def rec(fid, action):
    parsed = None if action is None else {"action": action, "found": action != "turn_search"}
    return {"item_id": f"{fid}_sup", "image": f"{fid}.jpg", "parsed": parsed, "action": action}


def test_score_actions_counts_false_found_per_phase():
    labels = {"a": {"phase": "search", "bag_visible": "no"}, "b": {"phase": "search", "bag_visible": "no"},
              "c": {"phase": "drive", "bag_visible": "yes"}, "d": {"phase": "final_turn", "bag_visible": "no"},
              "e": {"phase": "drive", "bag_visible": "no"}}
    s = score_actions([rec("a", "turn_search"), rec("b", "go_to"), rec("c", "go_to"), rec("d", "turn_search"),
                       rec("e", None)], labels)
    assert s["n"] == 5 and s["correct"] == 2 and s["unreadable"] == 1
    assert s["by_phase"]["search"] == {"n": 2, "correct": 1, "false_found": 1, "bag_absent": 2}
    assert s["by_phase"]["final_turn"]["correct"] == 0
    assert s["by_phase"]["drive"] == {"n": 2, "correct": 1, "false_found": 0, "bag_absent": 1}
    assert s["confusion"][("search", "no")] == {"turn_search": 1, "go_to": 1}
    assert s["confusion"][("drive", "no")] == {"unreadable": 1}


# --- path job summary ---------------------------------------------------------------------------------

from tools.explore_bags import path_summary  # noqa: E402


def test_path_summary():
    lines = [{"found": True, "d_path_redbox_m": 0.30, "d_straight_redbox_m": 0.00},    # curves 0.30 m around
             {"found": True, "d_path_redbox_m": 0.10, "d_straight_redbox_m": 0.20},    # closer than straight
             {"found": True, "d_path_redbox_m": 0.52, "d_straight_redbox_m": 0.50},    # same (within 0.05 m)
             {"found": True, "d_path_redbox_m": None, "d_straight_redbox_m": None},    # no red box located
             {"found": False, "d_path_redbox_m": None, "d_straight_redbox_m": None}]
    s = path_summary(lines)
    assert s["n_found"] == 4 and s["n_with_red_box"] == 3
    assert s["n_path_farther"] == 1 and s["n_path_closer"] == 1 and s["n_same"] == 1
    assert s["median_gain_m"] == pytest.approx(0.02)
    assert s["median_d_path_m"] == pytest.approx(0.30) and s["median_d_straight_m"] == pytest.approx(0.20)

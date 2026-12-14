import math
import os
import sys

import cv2
import numpy as np
import pytest
from pytest import approx

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bridge_core import (MAX_APPROACH_STEPS, MAX_SEARCH_TURNS, MIN_CENTER_DIST_M, MOTION_RADIUS_M, MOTIONS,  # noqa: E402,E501
                         SearchCounter, check_drive, check_motion, check_turn, encode_png, goal_base_to_odom,
                         image_to_numpy, is_still, nearest_by_stamp, plan_motion, pose_delta, transform_to_mat)


def yaw_q(deg):
    h = math.radians(deg) / 2
    return (0.0, 0.0, math.sin(h), math.cos(h))


# --- transforms -------------------------------------------------------------------------------

def test_goal_identity():
    assert goal_base_to_odom(np.eye(4), 0.5, 0.2, -0.3) == approx((0.5, 0.2, -0.3))


def test_goal_robot_turned_90():
    T = transform_to_mat((1, 2, 0), yaw_q(90))
    assert goal_base_to_odom(T, 0.5, 0.0, 0.0) == approx((1.0, 2.5, math.pi / 2))


def test_goal_yaw_wraps():
    T = transform_to_mat((0, 0, 0), yaw_q(170))
    assert goal_base_to_odom(T, 0, 0, math.radians(20))[2] == approx(math.radians(-170))


def test_pose_delta():
    a = transform_to_mat((0, 0, 0), yaw_q(0))
    b = transform_to_mat((0.03, 0.04, 0), yaw_q(2))
    assert pose_delta(a, b) == approx((0.05, math.radians(2)))


def test_pose_delta_wraps():
    a = transform_to_mat((0, 0, 0), yaw_q(179))
    b = transform_to_mat((0, 0, 0), yaw_q(-179))
    assert pose_delta(a, b)[1] == approx(math.radians(2))


# --- images -----------------------------------------------------------------------------------

def test_rgb8():
    img = np.arange(2 * 3 * 3, dtype=np.uint8).reshape(2, 3, 3)
    out = image_to_numpy("rgb8", 2, 3, 9, img.tobytes(), 0)
    assert out.shape == (2, 3, 3) and out.dtype == np.uint8 and (out == img).all()


def test_bgr8_becomes_rgb():
    bgr = np.zeros((1, 1, 3), np.uint8)
    bgr[0, 0] = (10, 20, 30)
    out = image_to_numpy("bgr8", 1, 1, 3, bgr.tobytes(), 0)
    assert tuple(out[0, 0]) == (30, 20, 10)


def test_row_padding():
    img = np.arange(2 * 3 * 3, dtype=np.uint8).reshape(2, 3, 3)
    padded = b"".join(row.tobytes() + b"\xff" * 4 for row in img)
    out = image_to_numpy("rgb8", 2, 3, 13, padded, 0)
    assert (out == img).all()


def test_16uc1():
    d = np.array([[0, 1234], [65535, 7]], np.uint16)
    out = image_to_numpy("16UC1", 2, 2, 4, d.tobytes(), 0)
    assert out.dtype == np.uint16 and (out == d).all()


def test_16uc1_bigendian():
    d = np.array([[0, 1234]], np.uint16)
    out = image_to_numpy("16UC1", 1, 2, 4, d.astype(">u2").tobytes(), 1)
    assert (out == d).all()


def test_32fc1_nan_to_zero_mm():
    d = np.array([[1.234, np.nan, -1.0, np.inf]], np.float32)
    out = image_to_numpy("32FC1", 1, 4, 16, d.tobytes(), 0)
    assert out.dtype == np.uint16 and out.tolist() == [[1234, 0, 0, 0]]


def test_unknown_encoding_raises():
    with pytest.raises(ValueError):
        image_to_numpy("yuv422", 1, 1, 2, b"\x00\x00", 0)


def test_png_roundtrip_rgb():
    img = np.random.RandomState(0).randint(0, 255, (480, 640, 3)).astype(np.uint8)
    back = cv2.imdecode(np.frombuffer(encode_png(img), np.uint8), cv2.IMREAD_UNCHANGED)
    assert (cv2.cvtColor(back, cv2.COLOR_BGR2RGB) == img).all()


def test_png_roundtrip_uint16():
    d = np.random.RandomState(0).randint(0, 65535, (400, 640)).astype(np.uint16)
    back = cv2.imdecode(np.frombuffer(encode_png(d), np.uint8), cv2.IMREAD_UNCHANGED)
    assert back.dtype == np.uint16 and (back == d).all()


# --- matching ---------------------------------------------------------------------------------

def test_nearest_by_stamp():
    items = [(10.0, "a"), (10.05, "b"), (10.2, "c")]
    assert nearest_by_stamp(10.06, items, 0.1) == "b"
    assert nearest_by_stamp(11.0, items, 0.1) is None
    assert nearest_by_stamp(10.0, [], 0.1) is None


# --- drive decision ---------------------------------------------------------------------------

GOOD = {"found": True, "no_depth": False, "x": 0.8, "y": -0.1, "yaw": -0.2}


def drive(req_id="r7", **goal):
    g = dict(GOOD)
    g.update(goal)
    return {"cmd": "drive", "req_id": req_id, "goal": g}


def test_check_drive_ok():
    assert check_drive(drive(), "r7", (0.01, 0.01), True) == (True, "ok")


def test_check_drive_no_frame():
    assert check_drive(drive(), None, None, True) == (False, "no frame sent yet")


def test_check_drive_old_req_id():
    assert check_drive(drive("r6"), "r7", (0, 0), True) == (False, "req_id r6 is not the last frame (r7)")


def test_check_drive_not_found():
    assert check_drive(drive(found=False), "r7", (0, 0), True) == (False, "object not found")


def test_check_drive_no_depth():
    assert check_drive(drive(no_depth=True), "r7", (0, 0), True) == (False, "no depth at the object")


def test_check_drive_null_x():
    assert check_drive(drive(x=None), "r7", (0, 0), True) == (False, "goal has no x/y/yaw")


def test_check_drive_missing_goal():
    assert check_drive({"cmd": "drive", "req_id": "r7"}, "r7", (0, 0), True) == (False, "object not found")


def test_check_drive_moved():
    ok, reason = check_drive(drive(), "r7", (0.12, math.radians(4)), True)
    assert (ok, reason) == (False, "robot moved 0.12 m / 4.0 deg since the frame")


def test_check_drive_turned_only():
    assert check_drive(drive(), "r7", (0.0, math.radians(3.5)), True)[0] is False


def test_check_drive_nav_not_ready():
    assert check_drive(drive(), "r7", (0, 0), False) == (False, "Nav2 not ready")


def test_check_drive_new_model_go_to_ok():
    assert check_drive(drive(action="go_to"), "r7", (0, 0), True) == (True, "ok")


def test_check_drive_old_model_null_action_ok():
    # the Thor server sends every goal key; the old VLM folder has no action, so it arrives as null
    assert check_drive(drive(action=None), "r7", (0, 0), True) == (True, "ok")


def test_check_drive_refuses_search_action():
    assert check_drive(drive(action="search"), "r7", (0, 0), True) == (False, "action is search, not go_to")


def test_check_drive_refuses_none_action():
    assert check_drive(drive(action="none"), "r7", (0, 0), True) == (False, "action is none, not go_to")


# --- search turns -----------------------------------------------------------------------------

def turn(req_id="r7", action="search", search_id="r1", n=1):
    return {"cmd": "turn", "req_id": req_id, "search_id": search_id, "turn": n,
            "goal": {"action": action, "found": False, "no_depth": None, "x": None, "y": None, "yaw": None}}


def test_check_turn_ok():
    assert check_turn(turn(), "r7", 0, True) == (True, "ok")


def test_check_turn_no_frame():
    assert check_turn(turn(), None, 0, True) == (False, "no frame sent yet")


def test_check_turn_old_req_id():
    assert check_turn(turn("r6"), "r7", 0, True) == (False, "req_id r6 is not the last frame (r7)")


@pytest.mark.parametrize("action", ["go_to", "none", None])
def test_check_turn_needs_search_action(action):
    assert check_turn(turn(action=action), "r7", 0, True) == (False, "action is %s, not search" % action)


def test_check_turn_missing_goal():
    assert check_turn({"cmd": "turn", "req_id": "r7"}, "r7", 0, True) == (False, "action is None, not search")


def test_check_turn_nav_not_ready():
    assert check_turn(turn(), "r7", 0, False) == (False, "Nav2 not ready (no spin action server)")


def test_check_turn_limit():
    assert MAX_SEARCH_TURNS == 12
    assert check_turn(turn(), "r7", 11, True) == (True, "ok")
    assert check_turn(turn(), "r7", 12, True) == (False, "not found after a full turn (12 x 30 deg)")


def test_search_counter_counts_per_search():
    c = SearchCounter()
    assert c.done_for("r1") == 0
    c.record("r1")
    c.record("r1")
    assert c.done_for("r1") == 2
    assert c.done_for("r9") == 0          # a new instruction starts a new search
    c.record("r9")
    assert c.done_for("r9") == 1 and c.done_for("r1") == 0


def test_search_stops_after_twelve_turns():
    c, done = SearchCounter(), 0
    while check_turn(turn(), "r7", c.done_for("r1"), True)[0]:
        c.record("r1")
        done += 1
        assert done <= 20
    assert done == 12
    assert check_turn(turn(), "r7", c.done_for("r1"), True)[1].startswith("not found after a full turn")


def test_is_still():
    a = transform_to_mat((1, 2, 0), yaw_q(30))
    assert is_still(a, transform_to_mat((1.002, 2, 0), yaw_q(30.3))) is True
    assert is_still(a, transform_to_mat((1.02, 2, 0), yaw_q(30))) is False
    assert is_still(a, transform_to_mat((1, 2, 0), yaw_q(31.5))) is False


# --- approach steps (action version) -------------------------------------------------------------

def test_check_drive_approach_step_limit():
    assert MAX_APPROACH_STEPS == 8
    assert check_drive(drive(action="go_to"), "r7", (0, 0), True, steps_done=7) == (True, "ok")
    assert check_drive(drive(action="go_to"), "r7", (0, 0), True, steps_done=8) == (
        False, "not reached after 8 approach steps")


def test_check_drive_refuses_reached():
    assert check_drive(drive(action="reached"), "r7", (0, 0), True) == (False, "action is reached, not go_to")


# --- motions at the object --------------------------------------------------------------------------

def motion(req_id="r7", action="do_motion", name="circle", center=(0.75, 0.0)):
    return {"cmd": "motion", "req_id": req_id, "search_id": "r1",
            "goal": {"action": action, "phase": "arrived", "motion": name, "motion_raw": name,
                     "center": None if center is None else list(center), "center_source": "object"}}


def test_motions_table():
    assert set(MOTIONS) == {"circle", "star", "snake"}


def test_check_motion_ok():
    assert check_motion(motion(), "r7", (0.01, 0.01), True) == (True, "ok")


@pytest.mark.parametrize("cmd,last,moved,nav,reason", [
    (motion(), None, (0, 0), True, "no frame sent yet"),
    (motion("r6"), "r7", (0, 0), True, "req_id r6 is not the last frame (r7)"),
    (motion(action="done"), "r7", (0, 0), True, "action is done, not do_motion"),
    (motion(action="unsupported", name="unsupported"), "r7", (0, 0), True, "action is unsupported, not do_motion"),
    (motion(name="spin_twice"), "r7", (0, 0), True, "the robot has no motion 'spin_twice' (it has circle, snake, star)"),
    (motion(center=None), "r7", (0, 0), True, "no centre for the motion"),
    (motion(), "r7", None, True, "robot pose unknown"),
    (motion(), "r7", (0.2, 0.0), True, "robot moved 0.20 m / 0.0 deg since the frame"),
    (motion(), "r7", (0, 0), False, "Nav2 not ready"),
])
def test_check_motion_refusals(cmd, last, moved, nav, reason):
    assert check_motion(cmd, last, moved, nav) == (False, reason)


def seg_dist(p, a, b):
    """distance from point p to segment ab"""
    ax, ay, bx, by = a[0], a[1], b[0], b[1]
    dx, dy = bx - ax, by - ay
    t = 0.0 if dx == dy == 0 else max(0.0, min(1.0, ((p[0] - ax) * dx + (p[1] - ay) * dy) / (dx * dx + dy * dy)))
    return math.hypot(ax + t * dx - p[0], ay + t * dy - p[1])


def path_min_dist(start, wps, c):
    pts = [start] + [(w[0], w[1]) for w in wps]
    return min(seg_dist(c, pts[i], pts[i + 1]) for i in range(len(pts) - 1))


@pytest.mark.parametrize("name", ["circle", "star", "snake"])
@pytest.mark.parametrize("dist", [0.45, 0.55, 0.75, 1.0, 1.4])
@pytest.mark.parametrize("heading", [0, 70, -135])
def test_motion_never_closer_than_half_a_metre(name, dist, heading):
    c = (2.0, -1.0)
    h = math.radians(heading)
    start = (c[0] - dist * math.cos(h), c[1] - dist * math.sin(h))   # robot in front of the centre, facing it
    wps = plan_motion(name, start, c)
    assert len(wps) >= 6 and MIN_CENTER_DIST_M == 0.5
    # the whole path stays >= 0.5 m from the centre; a robot that starts closer only moves outwards from there
    assert path_min_dist(start, wps, c) >= min(dist, MIN_CENTER_DIST_M) - 1e-9
    assert path_min_dist(wps[0][:2], wps[1:], c) >= MIN_CENTER_DIST_M - 1e-9
    assert max(math.hypot(w[0] - c[0], w[1] - c[1]) for w in wps) <= 1.8
    prev = start
    for w in wps:                                     # each waypoint faces along the leg that reaches it
        assert w[2] == approx(math.atan2(w[1] - prev[1], w[0] - prev[0]))
        prev = w


@pytest.mark.parametrize("dist", [0.6, 0.75, 0.9])
def test_circle_fixed_radius_one_full_loop(dist):
    assert MOTION_RADIUS_M == 0.6
    c, start = (0.0, 0.0), (-dist, 0.0)
    wps = plan_motion("circle", start, c)
    assert len(wps) == 16
    assert all(math.hypot(w[0], w[1]) == approx(0.6) for w in wps)      # fixed radius, not the start distance
    assert (wps[-1][0], wps[-1][1]) == approx((-0.6, 0.0))              # ends on the circle at the start angle
    angles = [math.atan2(w[1], w[0]) for w in [start] + wps]
    turned = sum(math.atan2(math.sin(b - a), math.cos(b - a)) for a, b in zip(angles, angles[1:]))
    assert turned == approx(2 * math.pi)             # counter-clockwise (object on the left), once around


def test_motion_radius_can_be_set():
    wps = plan_motion("circle", (-0.75, 0.0), (0.0, 0.0), radius=0.8)
    assert all(math.hypot(w[0], w[1]) == approx(0.8) for w in wps)
    with pytest.raises(ValueError, match="radius"):
        plan_motion("circle", (-0.75, 0.0), (0.0, 0.0), radius=0.4)    # would pass closer than 0.5 m


def test_star_alternates_tips_and_inner_points():
    wps = plan_motion("star", (-0.75, 0.0), (0.0, 0.0))
    r = [math.hypot(w[0], w[1]) for w in wps]
    assert len(wps) == 10
    assert all(r[i] > r[i + 1] for i in range(0, 10, 2))   # tip, inner, tip, inner ...
    assert min(r) == approx(0.6) and max(r) == approx(1.1)  # inner points on the 0.6 m radius, tips 0.5 m out


def test_snake_weaves_past_the_object():
    wps = plan_motion("snake", (-0.75, 0.0), (0.0, 0.0))  # robot faces +x, the object is at the origin
    assert wps[-1][0] > 0.5                                 # ends beyond the object
    lat = [w[1] for w in wps]
    assert all((lat[i] - lat[i + 1]) * (lat[i + 1] - lat[i + 2]) < 0 for i in range(len(lat) - 2))   # zig-zag


def test_motion_refused_when_far_from_centre():
    with pytest.raises(ValueError, match="too far"):
        plan_motion("circle", (-1.6, 0.0), (0.0, 0.0))


def test_motion_unknown_name():
    with pytest.raises(ValueError, match="no motion"):
        plan_motion("spin_twice", (-0.75, 0.0), (0.0, 0.0))

"""Tests for tools/phase_from_odom.py: drive phase per keyframe from odometry.

A keyframe's motion is the motion over the interval that ends at it (the first keyframe uses
the interval after it). Turning in place: |omega| > 0.3 rad/s and |v| < 0.05 m/s.
"""
import math

from tools import phase_from_odom as pfo


def walk(steps, dt=1.0):
    """steps: 'T' = turn 0.6 rad in place, 'M' = move 0.4 m forward, 'S' = stand still, 's' = slow turn
    (0.2 rad/s). Returns (t, x, y, yaw) poses: one start pose plus one per step."""
    t, x, y, yaw = 0.0, 0.0, 0.0, 0.0
    poses = [(t, x, y, yaw)]
    for s in steps:
        t += dt
        if s == "T":
            yaw += 0.6 * dt
        elif s == "s":
            yaw += 0.2 * dt
        elif s == "M":
            x, y = x + 0.4 * dt * math.cos(yaw), y + 0.4 * dt * math.sin(yaw)
        poses.append((t, x, y, yaw))
    return poses


def test_phases_search_drive_final():
    # Keyframe motions turn, turn, move, move, turn (kf0 takes the interval after it).
    poses = walk("TMMT")
    assert pfo.phases(poses) == ["search", "search", "drive", "drive", "final_turn"]


def test_phases_turn_mid_drive_is_drive():
    poses = walk("TMTMT")  # turn, turn, move, turn, move, turn
    assert pfo.phases(poses) == ["search", "search", "drive", "drive", "drive", "final_turn"]


def test_phases_yaw_wraps_through_pi():
    # Turning across +-pi is still turning (0.6 rad/s), not a jump of almost 2 pi.
    poses = [(0.0, 0.0, 0.0, 3.0), (1.0, 0.0, 0.0, -2.683), (2.0, 0.4, 0.0, -2.683)]
    assert pfo.phases(poses) == ["search", "search", "drive"]


def test_phases_slow_turn_and_standing_are_not_turning():
    # Below the thresholds the robot is not "turning in place", so these frames are drive.
    poses = walk("sSMT")
    assert pfo.phases(poses) == ["drive", "drive", "drive", "drive", "final_turn"]


def test_phases_no_moving_frame_is_all_search():
    assert pfo.phases(walk("TT")) == ["search", "search", "search"]


# --- test list v3: "arrived" = trailing stop (|v| < 0.02 m/s) lasting at least 1 s ------------

def track(speeds, dt=0.5):
    """Poses at 2 Hz along x; speeds[i] is the speed over interval i (m/s)."""
    t, x, poses = 0.0, 0.0, [(0.0, 0.0, 0.0, 0.0)]
    for v in speeds:
        t, x = t + dt, x + v * dt
        poses.append((t, x, 0.0, 0.0))
    return poses


def test_arrived_trailing_stop_of_1_5_s():
    poses = track([0.24, 0.24, 0.24, 0.24, 0.0, 0.0, 0.0])
    assert pfo.arrived_phases(poses) == ["approach"] * 5 + ["arrived"] * 3


def test_arrived_exactly_1_s_counts():
    poses = track([0.24, 0.24, 0.0, 0.0])
    assert pfo.arrived_phases(poses) == ["approach"] * 3 + ["arrived"] * 2


def test_arrived_needs_at_least_1_s():
    poses = track([0.24, 0.24, 0.24, 0.0])   # stopped for 0.5 s only
    assert pfo.arrived_phases(poses) == ["approach"] * 5


def test_arrived_ignores_a_stop_before_driving():
    poses = track([0.0, 0.0, 0.0, 0.24, 0.24])
    assert pfo.arrived_phases(poses) == ["approach"] * 6


def test_arrived_turning_on_the_spot_still_counts_as_stopped():
    poses = track([0.24, 0.24, 0.0, 0.0])
    poses = poses[:-1] + [(poses[-1][0], poses[-1][1], 0.0, 0.3)]   # small yaw change, no translation
    assert pfo.arrived_phases(poses) == ["approach"] * 3 + ["arrived"] * 2

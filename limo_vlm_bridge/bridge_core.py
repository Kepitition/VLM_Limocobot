"""Pure helpers for the robot side (no ROS): transforms, image conversion, PNG, matching, the drive rules.

Python 3.8, numpy + OpenCV only, so it can be unit-tested without ROS.
"""
import math
from typing import Any, Optional, Sequence, Tuple

import cv2
import numpy as np

MAX_MOVED_M = 0.05
MAX_MOVED_RAD = math.radians(3.0)

MAX_SEARCH_TURNS = 12                    # 12 x 30 deg = a full turn
SEARCH_TURN_RAD = math.radians(30.0)     # each search step turns left (counter-clockwise) by this much
MIN_TURN_RAD = math.radians(20.0)        # less than this = the turn stopped early (Foxy Spin stops at obstacles)
MAX_APPROACH_STEPS = 8                   # action version: at most 8 go_to drives per instruction
MIN_CENTER_DIST_M = 0.5                  # motions never come closer than this to the centre (the object)
MOTION_RADIUS_M = 0.6                    # fixed motion radius around the centre (the object)
MOTION_MIN_R = 0.55                      # smallest radius allowed (a circle's chords then stay >= 0.53 m)
CIRCLE_POINTS = 16                       # 22.5 deg apart: legs of 0.23 m at 0.6 m
MOTION_MAX_START_M = 1.5                 # refuse a motion when the robot is farther than this from the centre
STILL_M = 0.005                          # "still": moved less than 5 mm and 0.5 deg between two pose samples
STILL_RAD = math.radians(0.5)


def _wrap(a: float) -> float:
    """Angle to (-pi, pi]."""
    a = math.atan2(math.sin(a), math.cos(a))
    return math.pi if a == -math.pi else a


def quat_to_mat(x: float, y: float, z: float, w: float) -> np.ndarray:
    n = math.sqrt(x * x + y * y + z * z + w * w) or 1.0
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def transform_to_mat(t: Sequence[float], q: Sequence[float]) -> np.ndarray:
    """Translation (x, y, z) + quaternion (x, y, z, w) -> 4x4."""
    T = np.eye(4)
    T[:3, :3] = quat_to_mat(*q)
    T[:3, 3] = t
    return T


def yaw_of(T: np.ndarray) -> float:
    return math.atan2(T[1, 0], T[0, 0])


def goal_base_to_odom(T_odom_base: np.ndarray, x: float, y: float, yaw: float) -> Tuple[float, float, float]:
    """A goal in base_link (at capture time) -> the same goal in odom."""
    T = np.asarray(T_odom_base, dtype=float)
    p = T @ np.array([x, y, 0.0, 1.0])
    return float(p[0]), float(p[1]), _wrap(yaw_of(T) + yaw)


def pose_delta(T_a: np.ndarray, T_b: np.ndarray) -> Tuple[float, float]:
    """Planar distance (m) and absolute yaw difference (rad) between two poses."""
    T_a, T_b = np.asarray(T_a, dtype=float), np.asarray(T_b, dtype=float)
    d = math.hypot(T_b[0, 3] - T_a[0, 3], T_b[1, 3] - T_a[1, 3])
    return d, abs(_wrap(yaw_of(T_b) - yaw_of(T_a)))


def image_to_numpy(encoding: str, height: int, width: int, step: int, data: bytes,
                   is_bigendian: int) -> np.ndarray:
    """sensor_msgs/Image fields -> numpy. Colour comes back as RGB uint8; depth as uint16 millimetres."""
    buf = np.frombuffer(bytes(data), dtype=np.uint8).reshape(height, step)
    if encoding in ("rgb8", "bgr8"):
        img = buf[:, :width * 3].reshape(height, width, 3)
        return np.ascontiguousarray(img[:, :, ::-1] if encoding == "bgr8" else img)
    if encoding in ("16UC1", "mono16"):
        dt = np.dtype(">u2" if is_bigendian else "<u2")
        return buf[:, :width * 2].copy().view(dt).reshape(height, width).astype(np.uint16)
    if encoding == "32FC1":
        dt = np.dtype(">f4" if is_bigendian else "<f4")
        m = buf[:, :width * 4].copy().view(dt).reshape(height, width).astype(np.float64)
        mm = np.nan_to_num(m * 1000.0, nan=0.0, posinf=0.0, neginf=0.0)
        mm[mm < 0] = 0
        return np.clip(np.round(mm), 0, 65535).astype(np.uint16)
    raise ValueError("unsupported image encoding: %r" % encoding)


def encode_png(arr: np.ndarray) -> bytes:
    """RGB HxWx3 uint8 or HxW uint16 -> PNG bytes (a normal PNG reader sees RGB)."""
    a = np.asarray(arr)
    if a.ndim == 3:
        a = cv2.cvtColor(a, cv2.COLOR_RGB2BGR)
    ok, png = cv2.imencode(".png", a)
    if not ok:
        raise ValueError("PNG encoding failed")
    return png.tobytes()


def nearest_by_stamp(target: float, items: Sequence[Tuple[float, Any]], max_dt: float) -> Optional[Any]:
    if not items:
        return None
    stamp, obj = min(items, key=lambda it: abs(it[0] - target))
    return obj if abs(stamp - target) <= max_dt else None


def check_drive(cmd: dict, last_req_id: Optional[str], moved: Optional[Tuple[float, float]],
                nav_ready: bool, steps_done: int = 0) -> Tuple[bool, str]:
    """The robot's own checks before it moves. Returns (ok, reason)."""
    if last_req_id is None:
        return False, "no frame sent yet"
    req_id = cmd.get("req_id")
    if req_id != last_req_id:
        return False, "req_id %s is not the last frame (%s)" % (req_id, last_req_id)
    goal = cmd.get("goal") or {}
    if goal.get("action") not in (None, "go_to"):   # the old VLM folder sends no action (missing or null)
        return False, "action is %s, not go_to" % goal["action"]
    if goal.get("found") is not True:
        return False, "object not found"
    if goal.get("no_depth") is not False:
        return False, "no depth at the object"
    if any(goal.get(k) is None for k in ("x", "y", "yaw")):
        return False, "goal has no x/y/yaw"
    if steps_done >= MAX_APPROACH_STEPS:
        return False, "not reached after %d approach steps" % MAX_APPROACH_STEPS
    if moved is None:
        return False, "robot pose unknown"
    if moved[0] > MAX_MOVED_M or moved[1] > MAX_MOVED_RAD:
        return False, "robot moved %.2f m / %.1f deg since the frame" % (moved[0], math.degrees(moved[1]))
    if not nav_ready:
        return False, "Nav2 not ready"
    return True, "ok"


def check_turn(cmd: dict, last_req_id: Optional[str], turns_done: int, nav_ready: bool) -> Tuple[bool, str]:
    """The robot's own checks before a search turn. Returns (ok, reason)."""
    if last_req_id is None:
        return False, "no frame sent yet"
    req_id = cmd.get("req_id")
    if req_id != last_req_id:
        return False, "req_id %s is not the last frame (%s)" % (req_id, last_req_id)
    action = (cmd.get("goal") or {}).get("action")
    if action != "search":
        return False, "action is %s, not search" % action
    if turns_done >= MAX_SEARCH_TURNS:
        return False, "not found after a full turn (%d x %.0f deg)" % (MAX_SEARCH_TURNS, math.degrees(SEARCH_TURN_RAD))
    if not nav_ready:
        return False, "Nav2 not ready (no spin action server)"
    return True, "ok"


class SearchCounter:
    """Turns done in the current search. A new search_id (a new instruction) starts again from 0."""

    def __init__(self):
        self.search_id: Optional[str] = None
        self.done = 0

    def done_for(self, search_id: Optional[str]) -> int:
        return self.done if search_id == self.search_id else 0

    def record(self, search_id: Optional[str]) -> int:
        if search_id != self.search_id:
            self.search_id, self.done = search_id, 0
        self.done += 1
        return self.done


def is_still(T_a: np.ndarray, T_b: np.ndarray) -> bool:
    d, dyaw = pose_delta(T_a, T_b)
    return d < STILL_M and dyaw < STILL_RAD


# --- motions at the object (action version) ---------------------------------------------------------------------
# Each motion is a list of Nav2 waypoints (x, y, yaw) in odom around the centre c, starting from the robot at p, on a
# fixed radius r (MOTION_RADIUS_M) around the centre. Each waypoint faces along the leg that reaches it; with the
# Regulated Pure Pursuit settings (config/nav2_odom_vlm_rpp.yaml) Nav2 turns on the spot first whenever a leg points
# more than ~30 deg away from the robot's heading. The motion names the VLM may answer come from the deploy folder's
# configs/actions.json; these are the robot's primitives for them.

def _polar(c, r, th):
    return c[0] + r * math.cos(th), c[1] + r * math.sin(th)


def _circle(c, r, d, th0, u, v):
    """One full loop on radius r, counter-clockwise seen from above (the object stays on the robot's left),
    CIRCLE_POINTS points; the last one is on the circle at the robot's starting angle."""
    step = 2 * math.pi / CIRCLE_POINTS
    return [_polar(c, r, th0 + step * i) for i in range(1, CIRCLE_POINTS + 1)]


def _star(c, r, d, th0, u, v):
    """A five-pointed star, counter-clockwise: inner points on radius r, tips 0.5 m farther out. Needs about
    2.4 x 2.4 m of free floor around the object (r = 0.6)."""
    return [_polar(c, r + 0.5 if i % 2 else r, th0 + math.radians(36.0) * i) for i in range(1, 11)]


def _snake(c, r, d, th0, u, v):
    """A slalom past the object on its left: step sideways to r beside the line robot -> object, then zig-zag
    (r / r + 0.3 m beside it, 0.25 m apart) until 0.6 m or more beyond the object."""
    n = max(6, int(math.ceil((d + 0.6) / 0.25)) + 1)
    out = []
    for i in range(n):
        a, b = -d + 0.25 * i, (r if i % 2 == 0 else r + 0.3)
        out.append((c[0] + a * u[0] + b * v[0], c[1] + a * u[1] + b * v[1]))
    return out


MOTIONS = {"circle": _circle, "star": _star, "snake": _snake}


def plan_motion(name: str, p: Sequence[float], c: Sequence[float], radius: float = MOTION_RADIUS_M) -> list:
    """Robot position p and centre c (odom, metres) -> [(x, y, yaw), ...] waypoints in odom on the given radius.
    ValueError if the motion is unknown, the radius too small, or the robot too far from the centre."""
    if name not in MOTIONS:
        raise ValueError("the robot has no motion %r" % name)
    if radius < MOTION_MIN_R:
        raise ValueError("motion radius %.2f m is below %.2f m" % (radius, MOTION_MIN_R))
    dist = math.hypot(c[0] - p[0], c[1] - p[1])
    if dist > MOTION_MAX_START_M:
        raise ValueError("too far from the centre for a %s (%.2f m > %.1f m): approach first"
                         % (name, dist, MOTION_MAX_START_M))
    th0 = math.atan2(p[1] - c[1], p[0] - c[0])                    # direction centre -> robot
    u = (-math.cos(th0), -math.sin(th0))                          # robot -> centre
    v = (-u[1], u[0])                                             # left of u
    pts = MOTIONS[name](c, radius, dist, th0, u, v)
    out, prev = [], (p[0], p[1])
    for x, y in pts:
        out.append((x, y, math.atan2(y - prev[1], x - prev[0])))
        prev = (x, y)
    return out


def check_motion(cmd: dict, last_req_id: Optional[str], moved: Optional[Tuple[float, float]],
                 nav_ready: bool) -> Tuple[bool, str]:
    """The robot's own checks before a motion at the object. Returns (ok, reason)."""
    if last_req_id is None:
        return False, "no frame sent yet"
    req_id = cmd.get("req_id")
    if req_id != last_req_id:
        return False, "req_id %s is not the last frame (%s)" % (req_id, last_req_id)
    goal = cmd.get("goal") or {}
    if goal.get("action") != "do_motion":
        return False, "action is %s, not do_motion" % goal.get("action")
    if goal.get("motion") not in MOTIONS:
        return False, "the robot has no motion %r (it has %s)" % (goal.get("motion"), ", ".join(sorted(MOTIONS)))
    ctr = goal.get("center")
    if not (isinstance(ctr, (list, tuple)) and len(ctr) == 2 and all(isinstance(v, (int, float)) for v in ctr)):
        return False, "no centre for the motion"
    if moved is None:
        return False, "robot pose unknown"
    if moved[0] > MAX_MOVED_M or moved[1] > MAX_MOVED_RAD:
        return False, "robot moved %.2f m / %.1f deg since the frame" % (moved[0], math.degrees(moved[1]))
    if not nav_ready:
        return False, "Nav2 not ready"
    return True, "ok"

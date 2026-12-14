"""Pure helpers for extracting keyframes from the Limo rosbags (no ROS, no numpy).

Poses are 4x4 homogeneous matrices as nested lists (row-major). Quaternions are (x, y, z, w),
as in ROS messages.
"""
import bisect
import hashlib
import json
import math
import os

Matrix = list[list[float]]

FRAME_KEYS = ("frame_id", "bag", "t_ns", "t_rel_s", "image", "depth", "depth_dt_ms", "K", "color_wh",
              "depth_wh", "depth_offset_uv", "T_base_cam", "T_odom_base", "sha256_image", "sha256_depth")


def _sha256(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def _is_matrix4(m) -> bool:
    return (isinstance(m, list) and len(m) == 4
            and all(isinstance(r, list) and len(r) == 4 and all(isinstance(v, (int, float)) for v in r) for r in m))


def check_frames(frames_path: str, root: str) -> list[str]:
    """Errors in frames.jsonl: missing keys, duplicate ids, bad K/sizes/matrices, files missing or not
    matching their sha256. `image` is under root/images/, `depth` is relative to root. Empty = valid."""
    errors, seen = [], set()
    with open(frames_path, encoding="utf-8") as f:
        lines = [(n, line) for n, line in enumerate(f, start=1) if line.strip()]
    for n, line in lines:
        try:
            row = json.loads(line)
        except json.JSONDecodeError as e:
            errors.append(f"frames.jsonl line {n}: not valid JSON ({e.msg})")
            continue
        fid = row.get("frame_id", f"line {n}")
        missing = [k for k in FRAME_KEYS if k not in row]
        if missing:
            errors.append(f"{fid}: missing keys {missing}")
        if fid in seen:
            errors.append(f"{fid}: duplicate frame_id")
        seen.add(fid)
        if "K" in row and not (isinstance(row["K"], list) and len(row["K"]) == 9):
            errors.append(f"{fid}: K must be 9 numbers")
        for key in ("color_wh", "depth_wh", "depth_offset_uv"):
            v = row.get(key)
            if key in row and not (isinstance(v, list) and len(v) == 2 and all(isinstance(x, int) for x in v)):
                errors.append(f"{fid}: {key} must be 2 integers, got {v!r}")
        for key in ("T_base_cam", "T_odom_base"):
            if key in row and not _is_matrix4(row[key]):
                errors.append(f"{fid}: {key} must be a 4x4 matrix")
        for key, path in (("image", os.path.join(root, "images", str(row.get("image")))),
                          ("depth", os.path.join(root, str(row.get("depth"))))):
            if key not in row:
                continue
            if not os.path.isfile(path):
                errors.append(f"{fid}: {key} file {path} not found")
            elif row.get("sha256_" + key) != _sha256(path):
                errors.append(f"{fid}: {key} file {path} does not match sha256_{key}")
    return errors


def select_keyframes(times_ns: list[int], hz: float = 1.0) -> list[int]:
    """Indices of the first frame at or after each 1/hz step from the first frame (ascending times).

    A step with no frame at or after it ends the list; two steps landing on the same frame
    (a gap in the stream) give that frame once.
    """
    if not times_ns:
        return []
    period = round(1e9 / hz)
    out, k = [], 0
    while True:
        target = times_ns[0] + k * period
        i = bisect.bisect_left(times_ns, target)
        if i == len(times_ns):
            return out
        if not out or out[-1] != i:
            out.append(i)
        k += 1


def quat_to_matrix(t: list[float], q_xyzw: list[float]) -> Matrix:
    """Translation + quaternion (normalised here) -> 4x4 matrix."""
    x, y, z, w = q_xyzw
    n = math.sqrt(x * x + y * y + z * z + w * w)
    x, y, z, w = x / n, y / n, z / n, w / n
    return [
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w), float(t[0])],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w), float(t[1])],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y), float(t[2])],
        [0.0, 0.0, 0.0, 1.0],
    ]


def compose(a: Matrix, b: Matrix) -> Matrix:
    """a @ b."""
    return [[sum(a[i][k] * b[k][j] for k in range(4)) for j in range(4)] for i in range(4)]


def yaw_of(T: Matrix) -> float:
    return math.atan2(T[1][0], T[0][0])


def planar_pose(x: float, y: float, z: float, yaw: float) -> Matrix:
    c, s = math.cos(yaw), math.sin(yaw)
    return [[c, -s, 0.0, x], [s, c, 0.0, y], [0.0, 0.0, 1.0, z], [0.0, 0.0, 0.0, 1.0]]


def interp_pose(t_ns: int, stamped: list[tuple[int, Matrix]]) -> Matrix:
    """Pose at t_ns from time-sorted (t_ns, pose) pairs: linear in translation and in yaw (planar).

    Yaw is interpolated the short way round. Times outside the range clamp to the end poses.
    """
    times = [s[0] for s in stamped]
    i = bisect.bisect_left(times, t_ns)
    if i == 0:
        T = stamped[0][1]
        return planar_pose(T[0][3], T[1][3], T[2][3], yaw_of(T))
    if i == len(stamped):
        T = stamped[-1][1]
        return planar_pose(T[0][3], T[1][3], T[2][3], yaw_of(T))
    (t0, A), (t1, B) = stamped[i - 1], stamped[i]
    f = 0.0 if t1 == t0 else (t_ns - t0) / (t1 - t0)
    ya, yb = yaw_of(A), yaw_of(B)
    dyaw = math.atan2(math.sin(yb - ya), math.cos(yb - ya))
    lerp = lambda a, b: a + (b - a) * f  # noqa: E731
    return planar_pose(lerp(A[0][3], B[0][3]), lerp(A[1][3], B[1][3]), lerp(A[2][3], B[2][3]), ya + dyaw * f)

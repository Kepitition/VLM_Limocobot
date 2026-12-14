"""Pure geometry for the bag recordings: depth lookup, back-projection, transforms, stop points, floor plane.

Conventions:
- Camera optical frame: x right, y down, z forward (metres). K is the flat 3x3 [fx, 0, cx, 0, fy, cy, 0, 0, 1].
- Depth images are uint16 millimetres, rows 0..H-1 (H = 400 for the Limo). The depth pixel for color pixel
  (u, v) is (u + du, v + dv) with offset_uv = (du, dv) from frames.jsonl ("depth_offset_uv").
- T matrices are 4x4 poses: T_a_b maps a point in frame b to frame a (p_a = T_a_b @ p_b).
- A floor plane is (n, d) with n·p + d = 0, |n| = 1 and n pointing up, towards the camera, so d > 0 is
  the camera's height above the floor.
"""
from __future__ import annotations

import math

import numpy as np

DEPTH_MIN_M, DEPTH_MAX_M = 0.1, 8.0
STANDOFF_M = 0.5


def _intrinsics(K) -> tuple[float, float, float, float]:
    K = np.asarray(K, dtype=float).reshape(-1)
    return K[0], K[4], K[2], K[5]          # fx, fy, cx, cy


def depth_at(depth_mm: np.ndarray, u: float, v: float, win: int = 7, offset_uv=(0, 0)) -> float | None:
    """Median of the valid depths (0.1-8.0 m) in a win x win window, in metres; None if there are none
    or if the (offset) row is below the depth image."""
    h, w = depth_mm.shape[:2]
    uu = int(round(u + offset_uv[0]))
    vv = int(round(v + offset_uv[1]))
    if vv >= h:
        return None
    uu, vv = min(max(uu, 0), w - 1), max(vv, 0)
    r = win // 2
    patch = depth_mm[max(vv - r, 0):vv + r + 1, max(uu - r, 0):uu + r + 1].astype(float) / 1000.0
    valid = patch[(patch >= DEPTH_MIN_M) & (patch <= DEPTH_MAX_M)]
    return float(np.median(valid)) if valid.size else None


def pixel_to_cam(u: float, v: float, z: float, K) -> np.ndarray:
    fx, fy, cx, cy = _intrinsics(K)
    return np.array([(u - cx) / fx * z, (v - cy) / fy * z, z], dtype=float)


def apply(T, p: np.ndarray) -> np.ndarray:
    T = np.asarray(T, dtype=float)
    return T[:3, :3] @ np.asarray(p, dtype=float) + T[:3, 3]


def yaw_of(T) -> float:
    T = np.asarray(T, dtype=float)
    return math.atan2(T[1, 0], T[0, 0])


def stop_point(p_obj_base: np.ndarray, standoff: float = STANDOFF_M) -> tuple[float, float, float]:
    """(x, y, yaw) in base_link: `standoff` before the object on the robot->object line, facing it.
    If the object is nearer than the standoff, the robot stays where it is (never moves backwards)."""
    x, y = float(p_obj_base[0]), float(p_obj_base[1])
    dist = math.hypot(x, y)
    yaw = math.atan2(y, x) if dist > 0 else 0.0
    if dist <= standoff:
        return (0.0, 0.0, yaw)
    k = (dist - standoff) / dist
    return (x * k, y * k, yaw)


def _floor_points(depth_mm: np.ndarray, K, rows: tuple[int, int]) -> np.ndarray:
    fx, fy, cx, cy = _intrinsics(K)
    r0, r1 = rows[0], min(rows[1], depth_mm.shape[0])
    z = depth_mm[r0:r1].astype(float) / 1000.0
    vs, us = np.nonzero((z >= DEPTH_MIN_M) & (z <= DEPTH_MAX_M))
    zz = z[vs, us]
    return np.stack([(us - cx) / fx * zz, (vs + r0 - cy) / fy * zz, zz], axis=1)


def fit_floor_plane(depth_mm: np.ndarray, K, rows=(260, 400), iters: int = 200, thresh: float = 0.02,
                    seed: int = 0, min_points: int = 500, max_tilt_deg: float = 30.0):
    """RANSAC plane through the valid depth in the floor rows, refined by least squares on its inliers.

    Only near-horizontal candidates count: the normal must be within max_tilt_deg of the optical "up"
    (-y), so a wall, box or bag face in the floor rows can't be taken as the floor.
    Returns (n, d) with n pointing up (d > 0 = camera height), or None with fewer than min_points
    valid points or no acceptable plane."""
    pts = _floor_points(depth_mm, K, rows)
    if len(pts) < min_points:
        return None
    rng = np.random.default_rng(seed)
    up = np.array([0.0, -1.0, 0.0])
    min_cos = math.cos(math.radians(max_tilt_deg))
    best = None
    for _ in range(iters):
        a, b, c = pts[rng.choice(len(pts), 3, replace=False)]
        n = np.cross(b - a, c - a)
        norm = np.linalg.norm(n)
        if norm < 1e-9:
            continue
        n /= norm
        if n @ up < 0:
            n = -n
        if n @ up < min_cos:
            continue
        inliers = np.abs(pts @ n - n @ a) < thresh
        count = int(inliers.sum())
        if best is None or count > best[0]:
            best = (count, inliers)
    if best is None or best[0] < 3:
        return None
    sel = pts[best[1]]
    centroid = sel.mean(axis=0)
    centred = sel - centroid
    # Least-squares normal: the eigenvector of the 3x3 scatter matrix with the smallest eigenvalue
    # (a full SVD of the N x 3 points would build an N x N matrix).
    n = np.linalg.eigh(centred.T @ centred)[1][:, 0]
    if n @ up < 0:
        n = -n
    d = -float(n @ centroid)
    if d <= 0:                                  # the camera must be above the plane
        return None
    return n, d


def camera_height(plane) -> float:
    n, d = plane
    return float(abs(d) / np.linalg.norm(n))


def ray_plane(u: float, v: float, K, plane) -> np.ndarray | None:
    """Where the pixel's ray meets the plane, in the optical frame; None if parallel or behind the camera."""
    fx, fy, cx, cy = _intrinsics(K)
    n, d = plane
    ray = np.array([(u - cx) / fx, (v - cy) / fy, 1.0])
    denom = float(np.asarray(n, dtype=float) @ ray)
    if abs(denom) < 1e-9:
        return None
    t = -d / denom
    if t <= 0:
        return None
    return t * ray


def invert(T) -> np.ndarray:
    """Inverse of a 4x4 rigid pose."""
    T = np.asarray(T, dtype=float)
    out = np.eye(4)
    out[:3, :3] = T[:3, :3].T
    out[:3, 3] = -T[:3, :3].T @ T[:3, 3]
    return out


def cam_to_pixel(p_cam: np.ndarray, K) -> tuple[float, float] | None:
    """Project an optical-frame point to (u, v); None if it is at or behind the camera."""
    fx, fy, cx, cy = _intrinsics(K)
    x, y, z = (float(v) for v in p_cam)
    if z <= 1e-9:
        return None
    return (fx * x / z + cx, fy * y / z + cy)


def point_segment_distance(p, a, b) -> float:
    """Distance from point p to the segment a-b, in the plane (only x and y are used)."""
    px, py = float(p[0]), float(p[1])
    ax, ay, bx, by = float(a[0]), float(a[1]), float(b[0]), float(b[1])
    dx, dy = bx - ax, by - ay
    length2 = dx * dx + dy * dy
    t = 0.0 if length2 == 0 else max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / length2))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


def polyline_distance(p, points) -> float:
    """Smallest distance from p to a polyline through `points` (x, y)."""
    if len(points) == 1:
        return math.hypot(float(p[0]) - float(points[0][0]), float(p[1]) - float(points[0][1]))
    return min(point_segment_distance(p, a, b) for a, b in zip(points, points[1:]))

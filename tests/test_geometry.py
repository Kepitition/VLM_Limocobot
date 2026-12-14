"""Tests for vlm.geometry: depth lookup, back-projection, transforms, stop points, floor plane (numpy only)."""
import math

import numpy as np
import pytest

from vlm.geometry import (
    apply, camera_height, depth_at, fit_floor_plane, pixel_to_cam, ray_plane, stop_point,
)

FX = FY = 489.27
CX, CY = 325.64, 213.73
K = [FX, 0.0, CX, 0.0, FY, CY, 0.0, 0.0, 1.0]


def floor_depth_mm(height_m=0.30, shape=(400, 640), zero_frac=0.0, seed=0):
    """Depth (mm) of a flat floor height_m below a level camera with intrinsics K; 0 where there is no floor."""
    h, w = shape
    v = np.arange(h, dtype=float)[:, None] * np.ones((1, w))
    with np.errstate(divide="ignore"):
        z = np.where(v > CY, height_m * FY / (v - CY), 0.0)
    z = np.where((z >= 0.1) & (z <= 8.0), z, 0.0)
    depth = np.round(z * 1000).astype(np.uint16)
    if zero_frac:
        rng = np.random.default_rng(seed)
        depth[rng.random(shape) < zero_frac] = 0
    return depth


# --- depth_at -------------------------------------------------------------------------------------

def test_depth_at_median_ignores_zeros():
    d = np.zeros((400, 640), dtype=np.uint16)
    d[97:104, 197:204] = 2000
    d[97:104, 197:200] = 0          # 21 zeros in the 7x7 window
    assert depth_at(d, 200, 100) == pytest.approx(2.0)


def test_depth_at_all_zero_is_none():
    assert depth_at(np.zeros((400, 640), dtype=np.uint16), 200, 100) is None


def test_depth_at_out_of_range_values_are_ignored():
    d = np.full((400, 640), 9000, dtype=np.uint16)   # 9 m: beyond the 8 m limit
    d[100, 200] = 1500
    assert depth_at(d, 200, 100) == pytest.approx(1.5)


def test_depth_at_below_depth_rows_is_none():
    assert depth_at(np.full((400, 640), 2000, dtype=np.uint16), 300, 420) is None


def test_depth_at_applies_offset():
    d = np.zeros((400, 640), dtype=np.uint16)
    d[117:124, 202:209] = 3000      # depth content around (205, 120) = color (200, 100) + offset (5, 20)
    assert depth_at(d, 200, 100) is None
    assert depth_at(d, 200, 100, offset_uv=(5, 20)) == pytest.approx(3.0)


def test_depth_at_right_edge_pixel_is_usable():
    # point_to_pixels clamps to [0, W], so u can be exactly 640.
    assert depth_at(np.full((400, 640), 1000, dtype=np.uint16), 640, 100) == pytest.approx(1.0)


# --- projection and transforms --------------------------------------------------------------------

def test_pixel_to_cam_principal_point():
    assert np.allclose(pixel_to_cam(CX, CY, 2.0, K), [0, 0, 2])


def test_pixel_to_cam_one_focal_right():
    assert np.allclose(pixel_to_cam(CX + FX, CY, 1.0, K), [1, 0, 1])


def quat_to_T(t, q_xyzw):
    x, y, z, w = np.asarray(q_xyzw, float) / np.linalg.norm(q_xyzw)
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, t
    return T


def test_apply_extrinsic_forward_point():
    T = quat_to_T([0.18, 0.03, 0.18], [-0.496, 0.504, -0.502, 0.498])
    assert np.allclose(apply(T, np.array([0.0, 0.0, 1.0])), [1.18, 0.03, 0.18], atol=0.02)
    assert np.allclose(apply(T.tolist(), np.array([0.0, 0.0, 1.0])), [1.18, 0.03, 0.18], atol=0.02)  # nested lists


# --- stop point -----------------------------------------------------------------------------------

def test_stop_point_ahead():
    assert stop_point(np.array([2.0, 0.0, 0.1])) == pytest.approx((1.5, 0.0, 0.0))


def test_stop_point_left():
    assert stop_point(np.array([0.0, 2.0, 0.1])) == pytest.approx((0.0, 1.5, math.pi / 2))


def test_stop_point_closer_than_standoff():
    assert stop_point(np.array([0.3, 0.0, 0.1])) == pytest.approx((0.0, 0.0, 0.0))


# --- floor plane ----------------------------------------------------------------------------------

def test_fit_floor_plane_synthetic():
    plane = fit_floor_plane(floor_depth_mm(0.30, zero_frac=0.2), K)
    assert plane is not None
    n, d = plane
    assert camera_height(plane) == pytest.approx(0.30, abs=0.01)
    assert n[1] < -0.9                         # normal points up, towards the camera (-y in the optical frame)


def test_fit_floor_plane_too_few_points_returns_none():
    d = floor_depth_mm(0.30)
    keep = np.zeros_like(d, dtype=bool)
    keep[300:310, 100:140] = True              # 400 valid floor pixels < 500
    assert fit_floor_plane(np.where(keep, d, 0).astype(np.uint16), K) is None


def test_fit_floor_plane_ignores_a_wall_in_the_floor_rows():
    d = floor_depth_mm(0.30)
    d[260:400, 200:640] = 1200                 # a vertical surface 1.2 m ahead, more pixels than the floor
    assert camera_height(fit_floor_plane(d, K)) == pytest.approx(0.30, abs=0.01)


def test_ray_plane_hits_floor():
    plane = (np.array([0.0, -1.0, 0.0]), 0.3)  # y = 0.3 (floor 0.3 m below the camera)
    p = ray_plane(CX, CY + 0.15 * FY, K, plane)
    assert np.allclose(p, [0.0, 0.3, 2.0], atol=1e-6)


def test_ray_plane_above_horizon_is_none():
    assert ray_plane(CX, CY - 50, K, (np.array([0.0, -1.0, 0.0]), 0.3)) is None


def test_fit_floor_plane_is_fast_enough():
    # One fit per keyframe in the full runs; a full 640x400 frame must not take tens of seconds.
    import time
    d = floor_depth_mm(0.30, zero_frac=0.2)
    t0 = time.perf_counter()
    assert fit_floor_plane(d, K) is not None
    assert time.perf_counter() - t0 < 3.0


# --- V8: projecting back into the image (for overlays) -------------------------------------------

from vlm.geometry import cam_to_pixel, invert  # noqa: E402


def test_cam_to_pixel_round_trip():
    p = pixel_to_cam(400.0, 300.0, 2.5, K)
    assert cam_to_pixel(p, K) == pytest.approx((400.0, 300.0))


def test_cam_to_pixel_behind_camera_is_none():
    assert cam_to_pixel(np.array([0.0, 0.0, -1.0]), K) is None


def test_invert_undoes_a_pose():
    T = quat_to_T([0.18, 0.03, 0.18], [-0.496, 0.504, -0.502, 0.498])
    p = np.array([1.0, -2.0, 0.5])
    assert np.allclose(apply(invert(T), apply(T, p)), p)


# --- exploratory path job: distances in the floor plane ---------------------------------------------

from vlm.geometry import point_segment_distance, polyline_distance  # noqa: E402


@pytest.mark.parametrize("p,a,b,d", [((0, 1), (-1, 0), (1, 0), 1.0),     # beside the segment
                                     ((2, 0), (0, 0), (1, 0), 1.0),      # beyond the end
                                     ((0.5, 0), (0, 0), (1, 0), 0.0),    # on it
                                     ((3, 4), (0, 0), (0, 0), 5.0)])     # a zero-length segment
def test_point_segment_distance(p, a, b, d):
    assert point_segment_distance(p, a, b) == pytest.approx(d)


def test_polyline_distance_takes_the_nearest_segment():
    assert polyline_distance((1.0, 1.0), [(0, 0), (2, 0), (2, 2)]) == pytest.approx(1.0)
    assert polyline_distance((5.0, 0.0), [(0, 0), (1, 0)]) == pytest.approx(4.0)

"""Tests for tools/depth_alignment.py (does depth pixel (u, v) show the same point as color (u, v)?).

Offset convention, as in vlm.geometry.depth_at: depth pixel = color pixel + (du, dv).
"""
import numpy as np

from tools import depth_alignment as da


def test_depth_edges_marks_a_step_and_ignores_holes():
    d = np.full((20, 30), 1000, np.uint16)
    d[:, 15:] = 2000           # a 1 m step between columns 14 and 15
    d[5:8, 3:6] = 0            # a hole (no depth) must not make edges
    e = da.depth_edges(d, thresh_mm=150)
    assert e[:, 14].all() or e[:, 15].all()
    assert e.sum() == 20       # one edge pixel per row, nothing around the hole


def test_depth_edges_ignores_small_steps():
    d = np.full((10, 10), 1000, np.uint16)
    d[:, 5:] = 1100            # 100 mm < 150 mm
    assert not da.depth_edges(d, thresh_mm=150).any()


def test_overlap_follows_the_offset_convention():
    color = np.zeros((48, 64), bool)
    color[:, 20] = True        # an edge in color at u = 20
    depth = np.zeros((40, 64), bool)
    depth[:, 23] = True        # the same edge in depth at u = 23 -> depth = color + 3
    assert da.overlap(color, depth, du=3, dv=0) == 1.0
    assert da.overlap(color, depth, du=0, dv=0) == 0.0


def test_best_offset_recovers_a_planted_shift():
    rng = np.random.default_rng(0)
    color = rng.random((48, 64)) > 0.9
    depth = np.zeros((40, 64), bool)
    du, dv = 2, -5             # depth(u, v) = color(u - du, v - dv)
    depth[5:40, 2:64] = color[10:45, 0:62]
    best, table = da.best_offset([(color, depth)], du_range=range(-4, 5), dv_range=range(-8, 9))
    assert best == (2, -5)
    assert table[(2, -5)] == 1.0 and table[(0, 0)] < 0.3

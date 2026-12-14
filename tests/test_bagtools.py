"""Tests for tools/bagtools.py: keyframe choice and planar pose maths for the bag extraction."""
import json
import math
from pathlib import Path

from tools import bagtools

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "bag_camera_chain.json"
MS = 1_000_000  # ns per ms


def close(a, b, tol=1e-9):
    return all(abs(x - y) <= tol for x, y in zip(a, b))


def translation(T):
    return [T[0][3], T[1][3], T[2][3]]


def rotate(T, v):
    return [sum(T[i][j] * v[j] for j in range(3)) for i in range(3)]


def yaw_of(T):
    return math.atan2(T[1][0], T[0][0])


def pose(x, y, yaw):
    return bagtools.quat_to_matrix([x, y, 0.0], [0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2)])


def test_select_keyframes_1hz():
    times = [i * 33 * MS for i in range(92)]  # 0, 33 ms, ..., 3003 ms
    # First frame at or after 0 s, 1 s, 2 s, 3 s: 0 ms, 1023 ms (i=31), 2013 ms (i=61), 3003 ms (i=91).
    assert bagtools.select_keyframes(times, hz=1.0) == [0, 31, 61, 91]


def test_select_keyframes_gap_gives_no_duplicates():
    # A 2.5 s gap: the 1 s and 2 s steps both land on the frame at 2.5 s; it is listed once.
    times = [0, 2500 * MS, 3100 * MS]
    assert bagtools.select_keyframes(times, hz=1.0) == [0, 1, 2]


def test_quat_to_matrix_identity_and_yaw90():
    T = bagtools.quat_to_matrix([1.0, 2.0, 3.0], [0.0, 0.0, 0.0, 1.0])
    assert close(rotate(T, [1, 0, 0]), [1, 0, 0]) and close(translation(T), [1, 2, 3])
    assert T[3] == [0.0, 0.0, 0.0, 1.0]
    R = bagtools.quat_to_matrix([0, 0, 0], [0.0, 0.0, math.sin(math.pi / 4), math.cos(math.pi / 4)])
    assert close(rotate(R, [1, 0, 0]), [0, 1, 0])


def test_quat_to_matrix_normalises():
    # Yaw 90 degrees with the quaternion scaled by 2 (as in the Robot team's 3-decimal values).
    T = bagtools.quat_to_matrix([0, 0, 0], [0.0, 0.0, math.sqrt(2), math.sqrt(2)])
    assert close(rotate(T, [1, 0, 0]), [0, 1, 0])


def test_compose_translation():
    a = pose(1.0, 0.0, math.pi / 2)            # move 1 m along x, then face +y
    b = bagtools.quat_to_matrix([1.0, 0.0, 0.0], [0, 0, 0, 1])  # 1 m forward in a's frame
    assert close(translation(bagtools.compose(a, b)), [1.0, 1.0, 0.0])


def test_interp_pose_midpoint():
    stamped = [(0, pose(0, 0, 0.0)), (10, pose(2, 4, math.pi / 2))]
    T = bagtools.interp_pose(5, stamped)
    assert close(translation(T), [1, 2, 0]) and abs(yaw_of(T) - math.pi / 4) < 1e-9


def test_interp_pose_yaw_wraps_the_short_way():
    stamped = [(0, pose(0, 0, math.radians(170))), (10, pose(0, 0, math.radians(-170)))]
    assert abs(abs(yaw_of(bagtools.interp_pose(5, stamped))) - math.pi) < 1e-9


def test_interp_pose_clamps():
    stamped = [(100, pose(1, 1, 0.3)), (200, pose(3, 1, 0.5))]
    assert close(translation(bagtools.interp_pose(0, stamped)), [1, 1, 0])
    assert abs(yaw_of(bagtools.interp_pose(0, stamped)) - 0.3) < 1e-9
    assert close(translation(bagtools.interp_pose(999, stamped)), [3, 1, 0])
    assert abs(yaw_of(bagtools.interp_pose(999, stamped)) - 0.5) < 1e-9


def test_optical_frame_matches_given_extrinsic():
    fx = json.loads(FIXTURE.read_text(encoding="utf-8"))
    base_cam_link = fx["base_link->camera_link (from /tf_static)"]
    T = bagtools.quat_to_matrix(base_cam_link["t"], base_cam_link["q_xyzw"])
    for link in fx["chain"]:
        T = bagtools.compose(T, bagtools.quat_to_matrix(link["t"], link["q_xyzw"]))
    # The Robot team's base_link -> camera_color_optical_frame: t = [0.18, 0.03, 0.18].
    assert close(translation(T), [0.18, 0.03, 0.18], tol=0.01)
    # The optical z axis (viewing direction) points along base x (forward).
    z_axis = [T[0][2], T[1][2], T[2][2]]
    assert z_axis[0] > 0.99


# --- check_frames: completeness and hashes of data/bags_v2/frames.jsonl ---------------------

import hashlib

IDENT = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]


def frames_case(tmp_path, mutate=None, n=2):
    (tmp_path / "images").mkdir()
    (tmp_path / "depth").mkdir()
    rows = []
    for k in range(n):
        fid = f"v06_kf{k:03d}"
        img, dep = tmp_path / "images" / f"{fid}.jpg", tmp_path / "depth" / f"{fid}.png"
        img.write_bytes(b"jpg%d" % k)
        dep.write_bytes(b"png%d" % k)
        rows.append({
            "frame_id": fid, "bag": "drive_test_video_06", "t_ns": 1000 + k, "t_rel_s": float(k),
            "image": f"{fid}.jpg", "depth": f"depth/{fid}.png", "depth_dt_ms": 4.2,
            "K": [489.27, 0, 325.64, 0, 489.27, 213.73, 0, 0, 1], "color_wh": [640, 480],
            "depth_wh": [640, 400], "depth_offset_uv": [0, 0], "T_base_cam": IDENT, "T_odom_base": IDENT,
            "sha256_image": hashlib.sha256(img.read_bytes()).hexdigest(),
            "sha256_depth": hashlib.sha256(dep.read_bytes()).hexdigest(),
        })
    if mutate:
        mutate(rows)
    path = tmp_path / "frames.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return str(path), str(tmp_path)


def test_check_frames_valid(tmp_path):
    assert bagtools.check_frames(*frames_case(tmp_path)) == []


def test_check_frames_missing_key(tmp_path):
    errors = bagtools.check_frames(*frames_case(tmp_path, lambda rows: rows[1].pop("T_odom_base")))
    assert [e for e in errors if "v06_kf001" in e and "T_odom_base" in e]


def test_check_frames_sha_mismatch(tmp_path):
    def bad(rows):
        rows[0]["sha256_depth"] = "0" * 64
    errors = bagtools.check_frames(*frames_case(tmp_path, bad))
    assert [e for e in errors if "v06_kf000" in e and "depth" in e]


def test_check_frames_duplicate_id(tmp_path):
    def dup(rows):
        rows[1]["frame_id"] = "v06_kf000"
    assert [e for e in bagtools.check_frames(*frames_case(tmp_path, dup)) if "v06_kf000" in e]


def test_check_frames_bad_matrix(tmp_path):
    def bad(rows):
        rows[0]["T_base_cam"] = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
    assert [e for e in bagtools.check_frames(*frames_case(tmp_path, bad)) if "T_base_cam" in e]

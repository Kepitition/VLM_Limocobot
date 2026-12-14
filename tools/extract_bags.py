"""Extract 1 Hz keyframes from the Limo rosbags into data/bags_v2/ (test list v2, D3).

For each keyframe: the color image (JPG), the nearest depth image (16-bit PNG, mm), the time
difference, odom -> base_link interpolated at the color time, and base_link ->
camera_color_optical_frame from /tf_static + /tf. One line per keyframe in frames.jsonl.

Runs in the vla_lab image with rosbags from /workspace/.pylib; use tools/extract_bags.sh:
    python tools/extract_bags.py --bags /bags/drive_test_video_06 /bags/drive_test_drive_07 \
        --out data/bags_v2 --summary reports/data/D3/extract_summary.json
All times are message header stamps (sensor time), never bag receive times.
"""
import argparse
import bisect
import hashlib
import json
import statistics
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from rosbags.highlevel import AnyReader
from rosbags.typesys import Stores, get_typestore

# Run as a script and import bagtools from this folder: the NGC image ships its own regular
# `tools` package in dist-packages, which shadows this repo's tools/ for `import tools.x`.
sys.path.insert(0, str(Path(__file__).resolve().parent))
import bagtools  # noqa: E402

PREFIX = {"drive_test_video_06": "v06", "drive_test_drive_07": "d07", "record_test_action_02": "a02"}
COLOR, DEPTH, INFO = "/camera/color/image_raw", "/camera/depth/image_raw", "/camera/color/camera_info"
STATIC_LINK = ("base_link", "camera_link")
CHAIN = [("camera_link", "camera_color_frame"), ("camera_color_frame", "camera_color_optical_frame")]
ODOM = ("odom", "base_link")


def stamp_ns(header) -> int:
    return header.stamp.sec * 1_000_000_000 + header.stamp.nanosec


def tf_matrix(tr):
    t, q = tr.transform.translation, tr.transform.rotation
    return bagtools.quat_to_matrix([t.x, t.y, t.z], [q.x, q.y, q.z, q.w])


def nearest(times: list[int], t: int) -> int:
    i = bisect.bisect_left(times, t)
    return min((j for j in (i - 1, i) if 0 <= j < len(times)), key=lambda j: abs(times[j] - t))


def color_array(msg) -> np.ndarray:
    if msg.encoding != "rgb8":
        raise ValueError(f"color encoding {msg.encoding}, expected rgb8")
    rows = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step)[:, : msg.width * 3]
    return rows.reshape(msg.height, msg.width, 3)


def depth_array(msg) -> np.ndarray:
    if msg.encoding != "16UC1" or msg.is_bigendian:
        raise ValueError(f"depth encoding {msg.encoding} bigendian={msg.is_bigendian}, expected 16UC1 little-endian")
    rows = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step)[:, : msg.width * 2]
    return rows.copy().view("<u2").reshape(msg.height, msg.width)


def rounded(m, nd=6):
    return [[round(v, nd) for v in row] for row in m]


def sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_index(reader):
    """Pass 1: header stamps of color/depth, the TF needed, camera_info K."""
    color, depth, odom, chain, static, K = [], [], [], {p: [] for p in CHAIN}, None, None
    wanted = [c for c in reader.connections if c.topic in (COLOR, DEPTH, INFO, "/tf", "/tf_static")]
    for conn, bag_t, raw in reader.messages(connections=wanted):
        msg = reader.deserialize(raw, conn.msgtype)
        if conn.topic == COLOR:
            color.append((stamp_ns(msg.header), bag_t))
        elif conn.topic == DEPTH:
            depth.append((stamp_ns(msg.header), bag_t))
        elif conn.topic == INFO:
            if K is None:
                K = [float(v) for v in msg.k]
        else:  # /tf or /tf_static
            for tr in msg.transforms:
                pair = (tr.header.frame_id, tr.child_frame_id)
                if pair == ODOM:
                    odom.append((stamp_ns(tr.header), tf_matrix(tr)))
                elif pair in chain:
                    chain[pair].append((stamp_ns(tr.header), tf_matrix(tr)))
                elif pair == STATIC_LINK and conn.topic == "/tf_static":
                    static = tf_matrix(tr)
    for lst in [color, depth, odom, *chain.values()]:
        lst.sort(key=lambda x: x[0])
    if static is None or K is None or not odom or not all(chain.values()):
        raise RuntimeError("bag lacks /tf_static base_link->camera_link, camera_info, odom or the camera chain")
    return color, depth, odom, chain, static, K


def extract_bag(bag_dir: str, out: Path, hz: float, typestore) -> tuple[list[dict], dict]:
    name = Path(bag_dir).name
    prefix = PREFIX[name]
    with AnyReader([Path(bag_dir)], default_typestore=typestore) as reader:
        color, depth, odom, chain, static, K = read_index(reader)
        keys = bagtools.select_keyframes([c[0] for c in color], hz=hz)
        depth_times = [d[0] for d in depth]
        picks = []  # (frame_id, color stamp, color bag_t, depth stamp, depth bag_t)
        for k, ci in enumerate(keys):
            cs, cb = color[ci]
            di = nearest(depth_times, cs)
            picks.append((f"{prefix}_kf{k:03d}", cs, cb, depth[di][0], depth[di][1]))
        want_color = {p[2]: p for p in picks}
        want_depth = {}
        for p in picks:
            want_depth.setdefault(p[4], []).append(p)
        arrays = {}
        conns = [c for c in reader.connections if c.topic in (COLOR, DEPTH)]
        for conn, bag_t, raw in reader.messages(connections=conns):
            if conn.topic == COLOR and bag_t in want_color:
                arrays[(want_color[bag_t][0], "color")] = color_array(reader.deserialize(raw, conn.msgtype))
            elif conn.topic == DEPTH and bag_t in want_depth:
                d = depth_array(reader.deserialize(raw, conn.msgtype))
                for p in want_depth[bag_t]:
                    arrays[(p[0], "depth")] = d

    odom_times = [o[0] for o in odom]
    rows, valid_frac, odom_gap_ms = [], [], []
    t0 = color[0][0]
    for fid, cs, _, ds, _ in picks:
        rgb, dep = arrays[(fid, "color")], arrays[(fid, "depth")]
        img_path, dep_path = out / "images" / f"{fid}.jpg", out / "depth" / f"{fid}.png"
        Image.fromarray(rgb).save(img_path, quality=95)
        Image.fromarray(dep).save(dep_path)
        if not np.array_equal(np.array(Image.open(dep_path)), dep):
            raise RuntimeError(f"{dep_path}: 16-bit PNG round trip changed the depth values")
        T_base_cam = static
        for pair in CHAIN:
            times = [c[0] for c in chain[pair]]
            T_base_cam = bagtools.compose(T_base_cam, chain[pair][nearest(times, cs)][1])
        rows.append({
            "frame_id": fid, "bag": name, "t_ns": cs, "t_rel_s": round((cs - t0) / 1e9, 3),
            "image": f"{fid}.jpg", "depth": f"depth/{fid}.png", "depth_dt_ms": round((ds - cs) / 1e6, 3),
            "K": K, "color_wh": [int(rgb.shape[1]), int(rgb.shape[0])], "depth_wh": [int(dep.shape[1]), int(dep.shape[0])],
            "depth_offset_uv": [0, 0], "T_base_cam": rounded(T_base_cam),
            "T_odom_base": rounded(bagtools.interp_pose(cs, odom)),
            "sha256_image": sha256(img_path), "sha256_depth": sha256(dep_path),
        })
        valid_frac.append(float((dep > 0).mean()))
        odom_gap_ms.append(abs(odom_times[nearest(odom_times, cs)] - cs) / 1e6)

    chain_t = [c[1][1][3] for c in chain[CHAIN[0]]]
    summary = {
        "bag": name, "color_frames": len(color), "depth_frames": len(depth), "odom_poses": len(odom),
        "keyframes": len(rows), "duration_s": round((color[-1][0] - color[0][0]) / 1e9, 2),
        "depth_dt_ms_abs_max": max(abs(r["depth_dt_ms"]) for r in rows),
        "depth_dt_ms_abs_median": statistics.median(abs(r["depth_dt_ms"]) for r in rows),
        "depth_valid_frac_min_median_max": [round(min(valid_frac), 3), round(statistics.median(valid_frac), 3),
                                            round(max(valid_frac), 3)],
        "odom_nearest_gap_ms_max": round(max(odom_gap_ms), 2),
        "keyframes_outside_odom_range": sum(1 for r in rows if not odom_times[0] <= r["t_ns"] <= odom_times[-1]),
        "camera_link_to_color_frame_y_range_m": [round(min(chain_t), 5), round(max(chain_t), 5)],
    }
    return rows, summary


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--bags", nargs="+", required=True)
    ap.add_argument("--out", default="data/bags_v2")
    ap.add_argument("--hz", type=float, default=1.0)
    ap.add_argument("--summary", default=None, help="write a JSON summary here (for the report)")
    args = ap.parse_args(argv)

    out = Path(args.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "depth").mkdir(parents=True, exist_ok=True)
    typestore = get_typestore(Stores.ROS2_FOXY)
    all_rows, summaries = [], []
    for bag in args.bags:
        rows, summary = extract_bag(bag, out, args.hz, typestore)
        all_rows += rows
        summaries.append(summary)
        print(json.dumps(summary))
    with open(out / "frames.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for r in all_rows:
            f.write(json.dumps(r) + "\n")
    known = {r["image"] for r in all_rows} | {Path(r["depth"]).name for r in all_rows}
    stale = sorted(p.name for d in ("images", "depth") for p in (out / d).iterdir() if p.name not in known)
    if stale:
        print(f"WARNING: {len(stale)} files in {out} are not in frames.jsonl: {stale[:5]} ...")
    errors = bagtools.check_frames(str(out / "frames.jsonl"), str(out))
    import importlib.metadata as md
    info = {"rosbags": md.version("rosbags"), "numpy": np.__version__, "pillow": Image.__version__,
            "hz": args.hz, "bags": summaries, "check_frames_errors": errors}
    if args.summary:
        Path(args.summary).parent.mkdir(parents=True, exist_ok=True)
        Path(args.summary).write_text(json.dumps(info, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {len(all_rows)} keyframes to {out}/frames.jsonl; check_frames: {len(errors)} error(s)")
    for e in errors:
        print("  " + e)
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Locate: turn a run's point answers into positions (camera, base_link, odom) and stop points.

Usage (Thor host or container, from vla_lab/; numpy + Pillow):
  python3 -m vlm.locate RUN_DIR --frames data/bags_v2/frames.jsonl --data-root data/bags_v2 --method A|B

Writes RUN_DIR/located.jsonl, one line per results.jsonl record (broken lines are skipped).
- Method A (prompt A, a point on the object): depth at the point -> object position -> stop point
  0.5 m before it, facing it. depth_box_m is the median depth over the inner 50 % of the box (cross-check).
- Method B (prompt B, a point on the floor): depth at the point, or else the pixel's ray meets the
  per-frame RANSAC floor plane. The stop point is 0.5 m before that floor point on the robot -> point
  line, facing it, as for A (the model puts the point where the bag meets the floor).
  camera_height_m comes from the floor-plane fit (recorded for every B frame where it succeeds).
- Avoid entries (e.g. the red box) are located from their point, or their box centre, with direct depth.
  They are located even when the target isn't found.
- Method path (exploratory): each path_2d point via depth, or the floor plane where depth is missing; the red box (first avoid
  entry with depth) via depth, and the closest distance from the path and from a straight robot -> stop line
  to it (d_path_redbox_m, d_straight_redbox_m; in the floor plane, x/y of base_link).
- A point with no usable depth is no_depth, never guessed. Not found / unparsed records: found false and
  every target position null.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

from vlm.geometry import (
    apply, camera_height, depth_at, fit_floor_plane, pixel_to_cam, polyline_distance, ray_plane, stop_point,
    yaw_of,
)

METHODS = ("A", "B", "path", "auto")


def _vec(x, nd: int = 6):
    return None if x is None else [round(float(v), nd) for v in x]


def _wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def read_records(path) -> list[dict]:
    out = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return out


def load_frames(path) -> dict[str, dict]:
    return {f["frame_id"]: f for f in read_records(path)}


def frame_id_of(rec: dict) -> str:
    return Path(rec["image"]).stem


def read_depth(data_root, frame: dict) -> np.ndarray:
    from PIL import Image
    with Image.open(Path(data_root) / frame["depth"]) as im:
        return np.array(im)


def stop_to_odom(stop_base, T_odom_base) -> list[float]:
    x, y, yaw = stop_base
    p = apply(T_odom_base, np.array([x, y, 0.0]))
    return [p[0], p[1], _wrap(yaw + yaw_of(T_odom_base))]


def _box_depth(depth_mm: np.ndarray, bbox_px, offset_uv) -> float | None:
    """Median valid depth (m) over the inner 50 % of the box."""
    if bbox_px is None:
        return None
    x1, y1, x2, y2 = bbox_px
    w, h = x2 - x1, y2 - y1
    u0, u1 = int(round(x1 + w / 4 + offset_uv[0])), int(round(x2 - w / 4 + offset_uv[0]))
    v0, v1 = int(round(y1 + h / 4 + offset_uv[1])), int(round(y2 - h / 4 + offset_uv[1]))
    u0, v0 = max(u0, 0), max(v0, 0)
    patch = depth_mm[v0:v1 + 1, u0:u1 + 1].astype(float) / 1000.0
    valid = patch[(patch >= 0.1) & (patch <= 8.0)]
    return float(np.median(valid)) if valid.size else None


def _has_odom(frame: dict) -> bool:
    """Live robot frames may come without the robot pose: then only base_link (relative) positions."""
    return frame.get("T_odom_base") is not None


def _located_point(u, v, depth_mm, frame):
    z = depth_at(depth_mm, u, v, offset_uv=frame.get("depth_offset_uv", (0, 0)))
    return (None, None) if z is None else (pixel_to_cam(u, v, z, frame["K"]), z)


def _avoid(rec: dict, depth_mm, frame) -> list[dict]:
    out = []
    for a in rec.get("avoid_px") or []:
        pixel = a.get("point_px")
        if pixel is None and a.get("bbox_px") is not None:
            x1, y1, x2, y2 = a["bbox_px"]
            pixel = [(x1 + x2) / 2, (y1 + y2) / 2]
        p_cam = _located_point(pixel[0], pixel[1], depth_mm, frame)[0] if pixel is not None else None
        p_base = apply(frame["T_base_cam"], p_cam) if p_cam is not None else None
        p_odom = apply(frame["T_odom_base"], p_base) if (p_base is not None and _has_odom(frame)) else None
        out.append({"label": a.get("label"), "p_base": _vec(p_base), "p_odom": _vec(p_odom),
                    "no_depth": p_cam is None})
    return out


def locate_record(rec: dict, frame: dict, depth_mm: np.ndarray, method: str, plane=None) -> dict:
    """One located.jsonl line. plane: the frame's floor plane for method B (or None)."""
    out = {"item_id": rec["item_id"], "frame_id": frame["frame_id"], "seed": rec.get("seed"), "method": method,
           "found": False, "depth_m": None, "depth_source": None, "no_depth": False, "p_cam": None,
           "p_base": None, "p_odom": None, "stop_base": None, "stop_odom": None, "depth_box_m": None,
           "camera_height_m": camera_height(plane) if (method == "B" and plane is not None) else None,
           "avoid": _avoid(rec, depth_mm, frame)}
    parsed = rec.get("parsed")
    if not parsed or not parsed.get("found") or rec.get("point_px") is None:
        return out
    out["found"] = True
    u, v = rec["point_px"]
    p_cam, z = _located_point(u, v, depth_mm, frame)
    source = "depth" if p_cam is not None else None
    if p_cam is None and method == "B" and plane is not None:
        p_cam = ray_plane(u, v, frame["K"], plane)
        if p_cam is not None:
            source, z = "floor_plane", float(p_cam[2])
    if method == "A":
        out["depth_box_m"] = _box_depth(depth_mm, rec.get("bbox_px"), frame.get("depth_offset_uv", (0, 0)))
    if p_cam is None:
        out["no_depth"] = True
        return out
    p_base = apply(frame["T_base_cam"], p_cam)
    stop = stop_point(p_base)       # A and B: 0.5 m before the point, facing it (B: planner decision on V8)
    out.update(depth_m=round(float(z), 6), depth_source=source, p_cam=_vec(p_cam), p_base=_vec(p_base),
               p_odom=_vec(apply(frame["T_odom_base"], p_base)) if _has_odom(frame) else None, stop_base=_vec(stop),
               stop_odom=_vec(stop_to_odom(stop, frame["T_odom_base"])) if _has_odom(frame) else None)
    return out


def locate_path_record(rec: dict, frame: dict, depth_mm: np.ndarray, plane=None) -> dict:
    """Exploratory "path" job: the path's floor points via the floor plane, the red box via depth, and how
    close the path (robot -> points -> stop) and a straight robot -> stop line come to the red box."""
    out = {"item_id": rec["item_id"], "frame_id": frame["frame_id"], "seed": rec.get("seed"), "method": "path",
           "found": False, "no_depth": False, "path_base": None, "path_odom": None, "stop_base": None,
           "stop_odom": None, "redbox_base": None, "redbox_odom": None, "d_path_redbox_m": None,
           "d_straight_redbox_m": None, "camera_height_m": camera_height(plane) if plane is not None else None,
           "path_source": None, "avoid": _avoid(rec, depth_mm, frame)}
    red = next((a for a in out["avoid"] if a["p_base"] is not None), None)
    if red is not None:
        out["redbox_base"], out["redbox_odom"] = red["p_base"], red["p_odom"]
    parsed = rec.get("parsed")
    path_px = rec.get("path_px")
    if not parsed or not parsed.get("found") or not path_px:
        return out
    out["found"] = True
    # Each point: measured depth first (the model often ends the path ON the target, where the floor plane
    # would send the point towards the horizon), then the floor plane where depth is missing.
    cams, sources = [], []
    for u, v in path_px:
        c = _located_point(u, v, depth_mm, frame)[0]
        source = "depth" if c is not None else None
        if c is None and plane is not None:
            c = ray_plane(u, v, frame["K"], plane)
            source = "floor_plane" if c is not None else None
        cams.append(c)
        sources.append(source)
    out["path_source"] = sources
    if any(c is None for c in cams):                  # a point with neither depth nor a floor hit
        out["no_depth"] = True
        return out
    base = [apply(frame["T_base_cam"], c) for c in cams]
    xy = [(0.0, 0.0)] + [(float(b[0]), float(b[1])) for b in base]   # the path starts at the robot
    (x0, y0), (x1, y1) = xy[-2], xy[-1]
    stop = (x1, y1, math.atan2(y1 - y0, x1 - x0))     # facing along the path's last segment
    odom = _has_odom(frame)
    out.update(path_base=[_vec(b) for b in base],
               path_odom=[_vec(apply(frame["T_odom_base"], b)) for b in base] if odom else None,
               stop_base=_vec(stop), stop_odom=_vec(stop_to_odom(stop, frame["T_odom_base"])) if odom else None)
    if red is not None:
        r = red["p_base"]
        out["d_path_redbox_m"] = round(polyline_distance(r, xy), 4)
        out["d_straight_redbox_m"] = round(polyline_distance(r, [(0.0, 0.0), (x1, y1)]), 4)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir")
    ap.add_argument("--frames", default="data/bags_v2/frames.jsonl")
    ap.add_argument("--data-root", default="data/bags_v2")
    ap.add_argument("--method", required=True, choices=METHODS)
    args = ap.parse_args(argv)

    frames = load_frames(args.frames)
    records = read_records(Path(args.run_dir) / "results.jsonl")
    missing = sorted({frame_id_of(r) for r in records} - set(frames))
    if missing:
        raise SystemExit(f"frames not in {args.frames}: {missing[:5]}{' …' if len(missing) > 5 else ''}")
    depth_cache, plane_cache, lines = {}, {}, []
    for rec in records:
        fid = frame_id_of(rec)
        frame = frames[fid]
        if fid not in depth_cache:
            depth_cache[fid] = read_depth(args.data_root, frame)
        plane = None
        if args.method in ("B", "path", "auto"):
            if fid not in plane_cache:
                plane_cache[fid] = fit_floor_plane(depth_cache[fid], frame["K"])
            plane = plane_cache[fid]
        if args.method == "path":
            lines.append(json.dumps(locate_path_record(rec, frame, depth_cache[fid], plane)))
        else:
            # auto (master prompts): an object point (arrived) -> A, a floor stop point -> B
            method = ("A" if rec.get("point_kind") == "object" else "B") if args.method == "auto" else args.method
            lines.append(json.dumps(locate_record(rec, frame, depth_cache[fid], method, plane)))
    out = Path(args.run_dir) / "located.jsonl"
    out.write_text("".join(l + "\n" for l in lines), encoding="utf-8")
    found = sum(json.loads(l)["found"] for l in lines)
    no_depth = sum(json.loads(l)["no_depth"] for l in lines)
    print(f"{out}: {len(lines)} records, {found} found, {no_depth} no_depth")
    return 0


if __name__ == "__main__":
    sys.exit(main())

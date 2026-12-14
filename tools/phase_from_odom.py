"""Drive phase per keyframe (search / drive / final_turn) from odometry, for test list v2 (D4).

    python3 tools/phase_from_odom.py [--frames data/bags_v2/frames.jsonl]

prints {frame_id: phase} per bag. A keyframe's motion is the motion over the interval that ends at
it (the first keyframe uses the interval after it). Turning in place: |omega| > 0.3 rad/s and
|v| < 0.05 m/s; moving: |v| >= 0.05 m/s. `search` = the turning keyframes before the first moving
one, `final_turn` = the turning keyframes after the last moving one, everything else `drive`.
These are drafts: the user checks every phase. Standard library only.
"""
import argparse
import json
import math

TURN_OMEGA, MOVE_V = 0.3, 0.05


def _motion(a, b) -> str:
    (t0, x0, y0, w0), (t1, x1, y1, w1) = a, b
    dt = t1 - t0
    if dt <= 0:
        return "other"
    v = math.hypot(x1 - x0, y1 - y0) / dt
    omega = math.atan2(math.sin(w1 - w0), math.cos(w1 - w0)) / dt
    if v >= MOVE_V:
        return "move"
    if abs(omega) > TURN_OMEGA:
        return "turn"
    return "other"


def phases(poses: list[tuple[float, float, float, float]]) -> list[str]:
    """(t_s, x, y, yaw) per keyframe, in time order -> phase per keyframe."""
    if len(poses) < 2:
        return ["drive"] * len(poses)
    motion = [_motion(poses[0], poses[1])] + [_motion(poses[i - 1], poses[i]) for i in range(1, len(poses))]
    moving = [i for i, m in enumerate(motion) if m == "move"]
    first = moving[0] if moving else len(poses)
    last = moving[-1] if moving else len(poses)
    out = []
    for i, m in enumerate(motion):
        if m == "turn" and i < first:
            out.append("search")
        elif m == "turn" and i > last:
            out.append("final_turn")
        else:
            out.append("drive")
    return out


def arrived_phases(poses: list[tuple[float, float, float, float]], v_max: float = 0.02,
                   min_s: float = 1.0) -> list[str]:
    """Test list v3: "arrived" for the trailing keyframes where the robot is stopped (|v| < v_max over
    the interval ending at the keyframe; the first keyframe uses the interval after it), if that stop
    lasts at least min_s seconds; every other keyframe is "approach". Turning on the spot counts as
    stopped (only translation speed is used)."""
    n = len(poses)
    if n < 2:
        return ["approach"] * n

    def speed(a, b):
        dt = b[0] - a[0]
        return math.hypot(b[1] - a[1], b[2] - a[2]) / dt if dt > 0 else float("inf")

    v = [speed(poses[0], poses[1])] + [speed(poses[i - 1], poses[i]) for i in range(1, n)]
    first = n
    while first > 0 and v[first - 1] < v_max:
        first -= 1
    if first == n:
        return ["approach"] * n
    stopped_since = poses[first - 1][0] if first > 0 else poses[0][0]
    if first == 0 or poses[-1][0] - stopped_since < min_s - 1e-9:
        return ["approach"] * n
    return ["approach"] * first + ["arrived"] * (n - first)


def poses_from_frames(rows: list[dict]) -> list[tuple[float, float, float, float]]:
    """frames.jsonl rows (one bag, time order) -> (t_rel_s, x, y, yaw) from T_odom_base."""
    return [(r["t_rel_s"], r["T_odom_base"][0][3], r["T_odom_base"][1][3],
             math.atan2(r["T_odom_base"][1][0], r["T_odom_base"][0][0])) for r in rows]


def phases_for_frames(rows: list[dict]) -> dict[str, str]:
    """Phases per frame_id, computed per bag (the bags are separate drives)."""
    out = {}
    for bag in dict.fromkeys(r["bag"] for r in rows):
        mine = sorted((r for r in rows if r["bag"] == bag), key=lambda r: r["t_ns"])
        out.update(zip((r["frame_id"] for r in mine), phases(poses_from_frames(mine))))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--frames", default="data/bags_v2/frames.jsonl")
    args = ap.parse_args(argv)
    rows = [json.loads(line) for line in open(args.frames, encoding="utf-8") if line.strip()]
    print(json.dumps(phases_for_frames(rows), indent=1))


if __name__ == "__main__":
    main()

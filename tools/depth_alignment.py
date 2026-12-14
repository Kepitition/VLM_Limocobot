"""Check that depth pixel (u, v) shows the same point as color pixel (u, v) (D3 step 6).

    python3 tools/depth_alignment.py [--data data/bags_v2] [--n 10] [--out reports/data/D3]

Depth edges (a jump > 150 mm between valid neighbours) are compared with color edges (Pillow
FIND_EDGES on grayscale, top 10 %) for every offset du in [-10, 10], dv in [-40, 40]. The score of
an offset is the share of depth-edge pixels that land on a color edge, summed over the frames.
Offset convention, as in vlm.geometry.depth_at: depth pixel = color pixel + (du, dv).
Writes alignment.json and two overlay PNGs (the color image with the depth edges at (0, 0) in magenta).
Needs numpy and Pillow (Thor host or laptop).
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter


def depth_edges(depth_mm: np.ndarray, thresh_mm: float = 150) -> np.ndarray:
    """Edge pixels of a depth image: a jump > thresh_mm to the right or lower neighbour, both valid
    (0 = no depth). The left/upper pixel of each jump is marked."""
    d = depth_mm.astype(np.int32)
    valid = d > 0
    e = np.zeros(d.shape, bool)
    e[:, :-1] |= (np.abs(d[:, 1:] - d[:, :-1]) > thresh_mm) & valid[:, 1:] & valid[:, :-1]
    e[:-1, :] |= (np.abs(d[1:, :] - d[:-1, :]) > thresh_mm) & valid[1:, :] & valid[:-1, :]
    return e


def color_edges(image: Image.Image, top_frac: float = 0.10) -> np.ndarray:
    """The strongest top_frac of Pillow FIND_EDGES responses on grayscale (image border dropped)."""
    mag = np.asarray(image.convert("L").filter(ImageFilter.FIND_EDGES), dtype=np.int32).copy()
    mag[0, :] = mag[-1, :] = 0
    mag[:, 0] = mag[:, -1] = 0
    return mag > np.quantile(mag, 1.0 - top_frac)


def _hits_total(color: np.ndarray, depth: np.ndarray, du: int, dv: int) -> tuple[int, int]:
    """Depth-edge pixels (vd, ud) map to color (vd - dv, ud - du); count those inside both images."""
    hc, wc = color.shape
    hd, wd = depth.shape
    v0, v1 = max(0, dv), min(hd, hc + dv)
    u0, u1 = max(0, du), min(wd, wc + du)
    if v0 >= v1 or u0 >= u1:
        return 0, 0
    d = depth[v0:v1, u0:u1]
    c = color[v0 - dv:v1 - dv, u0 - du:u1 - du]
    return int((d & c).sum()), int(d.sum())


def overlap(color: np.ndarray, depth: np.ndarray, du: int, dv: int) -> float:
    hits, total = _hits_total(color, depth, du, dv)
    return hits / total if total else 0.0


def best_offset(pairs, du_range=range(-10, 11), dv_range=range(-40, 41)):
    """pairs: [(color_edges, depth_edges)]. Returns (best (du, dv), {(du, dv): pooled overlap}).
    Ties go to the offset nearest (0, 0)."""
    table = {}
    for du in du_range:
        for dv in dv_range:
            hits = total = 0
            for c, d in pairs:
                h, t = _hits_total(c, d, du, dv)
                hits, total = hits + h, total + t
            table[(du, dv)] = hits / total if total else 0.0
    best = max(table, key=lambda k: (table[k], -(abs(k[0]) + abs(k[1]))))
    return best, table


def pick_frames(frames: list[dict], n: int) -> list[dict]:
    """n frames spread evenly over the bags (half from each)."""
    bags = sorted({f["bag"] for f in frames})
    out = []
    for i, bag in enumerate(bags):
        rows = [f for f in frames if f["bag"] == bag]
        k = n // len(bags) + (1 if i < n % len(bags) else 0)
        out += [rows[j] for j in np.linspace(0, len(rows) - 1, k).round().astype(int)]
    return out


def overlay(image: Image.Image, dedges: np.ndarray, du: int, dv: int) -> Image.Image:
    """For a human check: the color image with the depth edges, mapped with (du, dv) and thickened
    to 3 px, in magenta. Aligned data puts the magenta outlines on the object outlines."""
    base = np.asarray(image.convert("RGB")).copy()
    thick = dedges.copy()
    for sv, su in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        thick |= np.roll(np.roll(dedges, sv, axis=0), su, axis=1)
    vd, ud = np.nonzero(thick)
    vc, uc = vd - dv, ud - du
    ok = (vc >= 0) & (vc < base.shape[0]) & (uc >= 0) & (uc < base.shape[1])
    base[vc[ok], uc[ok]] = (255, 0, 255)
    return Image.fromarray(base)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", default="data/bags_v2")
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--out", default="reports/data/D3")
    args = ap.parse_args(argv)
    data, out = Path(args.data), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    frames = [json.loads(l) for l in open(data / "frames.jsonl", encoding="utf-8") if l.strip()]
    chosen = pick_frames(frames, args.n)
    pairs, per_frame = [], []
    for f in chosen:
        img = Image.open(data / "images" / f["image"])
        dep = np.asarray(Image.open(data / f["depth"]))
        c, d = color_edges(img), depth_edges(dep)
        pairs.append((c, d))
        fb, ft = best_offset([(c, d)])
        per_frame.append({"frame_id": f["frame_id"], "depth_edge_px": int(d.sum()), "best": list(fb),
                          "best_overlap": round(ft[fb], 4), "overlap_at_0_0": round(ft[(0, 0)], 4)})
    best, table = best_offset(pairs)
    top = sorted(table, key=lambda k: -table[k])[:5]
    result = {
        "convention": "depth pixel = color pixel + (du, dv)",
        "frames": [f["frame_id"] for f in chosen],
        "best_offset_uv": list(best), "best_overlap": round(table[best], 4),
        "overlap_at_0_0": round(table[(0, 0)], 4),
        "top5": [{"offset_uv": list(k), "overlap": round(table[k], 4)} for k in top],
        "dv_profile_at_du_0": {str(dv): round(table[(0, dv)], 4) for dv in range(-40, 41, 5)},
        "within_3px_of_0_0": abs(best[0]) <= 3 and abs(best[1]) <= 3,
        "per_frame": per_frame,
    }
    (out / "alignment.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    for f in (chosen[len(chosen) // 4], chosen[3 * len(chosen) // 4]):
        img = Image.open(data / "images" / f["image"])
        dep = np.asarray(Image.open(data / f["depth"]))
        overlay(img, depth_edges(dep), 0, 0).save(out / f"align_{f['frame_id']}_offset0.png")
    print(json.dumps({k: result[k] for k in ("best_offset_uv", "best_overlap", "overlap_at_0_0",
                                             "within_3px_of_0_0", "top5")}, indent=1))
    for p in per_frame:
        print(p)


if __name__ == "__main__":
    main()

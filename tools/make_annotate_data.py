"""Write tools/annotate_data.js from data/objects.json and data/manifest.jsonl.

    python tools/make_annotate_data.py [--objects P] [--manifest P] [--out P] [--images-base URL]

For test list v2: --objects data/bags_v2/objects.json --manifest data/bags_v2/manifest.jsonl
--images-base ../data/bags_v2/images/ (relative to tools/annotate.html; default ../data/images/).

annotate.html is opened from disk (file://), where fetch() of local files is
blocked, so the data reaches the page as a script: `window.ANNOT = {...};`.
Rerun this after any change to the data files. Standard library only.
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def write_annotate_data(objects_path: str, manifest_path: str, out_path: str, images_base: str | None = None) -> None:
    with open(objects_path, encoding="utf-8") as f:
        objects = json.load(f)
    with open(manifest_path, encoding="utf-8") as f:
        manifest = [json.loads(line) for line in f if line.strip()]
    data = {"objects": objects, "manifest": manifest}
    if images_base:
        data["images_base"] = images_base
    payload = json.dumps(data, indent=1)
    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        f.write("window.ANNOT = " + payload + ";\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--objects", default=str(ROOT / "data" / "objects.json"))
    ap.add_argument("--manifest", default=str(ROOT / "data" / "manifest.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "tools" / "annotate_data.js"))
    ap.add_argument("--images-base", default=None, help="image folder URL relative to tools/annotate.html")
    args = ap.parse_args(argv)
    write_annotate_data(args.objects, args.manifest, args.out, args.images_base)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

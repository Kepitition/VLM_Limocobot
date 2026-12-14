"""Check objects.json and manifest.jsonl against the D1 schema (test list v1 and v2).

    python3 data/validate.py [--objects P] [--manifest P] [--images DIR]

Test list v2 (data/bags_v2) also has frame_labels.json beside objects.json; it is read
automatically. Its categories target_go / target_where / avoid use fixed instructions, and their
target is "<frame_id>_bag", or null exactly when the frame's bag_visible is "no".
Prints one line per error and exits 1 if there are any, otherwise prints
"OK" with the counts and exits 0. Standard library only, so it runs on the
Thor host and on the laptop without installing anything.
"""
import argparse
import json
import os
import sys
from pathlib import Path

SCHEMA = "objects/v1"
V1_CATEGORIES = ("direct", "appearance", "spatial", "similar", "paraphrase", "absent")
V2_INSTRUCTIONS = {
    "target_go": "Go to the bag.",
    "target_where": "Where should I move to get to the bag?",
    "avoid": "Go to the bag, but keep as far as possible from the red box.",
}
# Test list v3 (action bag): the same 9 instructions on every frame; category = expected_action.
V3_INSTRUCTIONS = [
    ("circle", "Go to the red box and do a circle around it when reached."),
    ("circle", "Go to the red box and drive around it in a circle."),
    ("star", "Go to the red box and drive a star shape around it."),
    ("star", "Go to the red box and trace a star around it when you get there."),
    ("snake", "Go to the red box and zigzag around it like a snake."),
    ("snake", "Go to the red box and drive in a snake pattern around it."),
    ("none", "Go to the red box."),
    ("none", "Go to the red box and stop."),
    ("unsupported", "Go to the red box and spin twice."),
]
V3_ACTIONS = tuple(dict.fromkeys(a for a, _ in V3_INSTRUCTIONS))
CATEGORIES = V1_CATEGORIES + tuple(V2_INSTRUCTIONS) + V3_ACTIONS
LABEL_VALUES = {"bag_visible": ("yes", "partly", "no"), "redbox_visible": ("yes", "partly", "no"),
                "phase": ("search", "drive", "final_turn")}
LABELLED_OBJECTS = {"bag_visible": "bag", "redbox_visible": "redbox"}
LABEL_VALUES_V3 = {"redbox_visible": ("yes", "partly", "no"), "phase": ("approach", "arrived")}
LABELLED_OBJECTS_V3 = {"redbox_visible": "redbox"}
ITEM_KEYS = ("item_id", "image", "instruction", "category", "target_object_id")
DATA_DIR = Path(__file__).resolve().parent


def _is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def _check_objects(objects, images_dir, errors):
    """Validate objects.json; return {object_id: image_name} for the manifest checks."""
    owner = {}
    if objects.get("schema") != SCHEMA:
        errors.append(f"objects.json: schema is {objects.get('schema')!r}, expected {SCHEMA!r}")
    size = objects.get("image_size")
    if not (isinstance(size, list) and len(size) == 2 and all(_is_int(v) and v > 0 for v in size)):
        errors.append(f"objects.json: image_size must be [width, height] integers, got {size!r}")
        size = None
    images = objects.get("images")
    if not isinstance(images, dict):
        errors.append("objects.json: 'images' must be an object mapping image name to a list")
        return owner
    for image, objs in images.items():
        if not os.path.isfile(os.path.join(images_dir, image)):
            errors.append(f"objects.json: image file {image} not found in {images_dir}")
        if not isinstance(objs, list):
            errors.append(f"objects.json: {image}: value must be a list of objects")
            continue
        stem = Path(image).stem
        for obj in objs:
            oid = obj.get("object_id") if isinstance(obj, dict) else None
            if not isinstance(oid, str) or not oid:
                errors.append(f"objects.json: {image}: object without a string object_id: {obj!r}")
                continue
            if oid in owner:
                errors.append(f"objects.json: object_id {oid} is used more than once")
            else:
                owner[oid] = image
            if not oid.startswith(stem + "_"):
                errors.append(f"objects.json: object_id {oid} must start with '{stem}_'")
            if not isinstance(obj.get("label"), str) or not obj["label"].strip():
                errors.append(f"objects.json: object {oid} needs a non-empty label")
            _check_bbox(oid, obj.get("bbox_px"), size, errors)
    return owner


def _check_bbox(oid, box, size, errors):
    if not (isinstance(box, list) and len(box) == 4 and all(_is_int(v) for v in box)):
        errors.append(f"objects.json: object {oid}: bbox_px must be 4 integers, got {box!r}")
        return
    x1, y1, x2, y2 = box
    if not (x1 < x2 and y1 < y2):
        errors.append(f"objects.json: object {oid}: bbox_px {box} is empty or inverted (need x1<x2, y1<y2)")
    if size is not None:
        w, h = size
        if min(box) < 0 or x2 > w or y2 > h or x1 > w or y1 > h:
            errors.append(f"objects.json: object {oid}: bbox_px {box} is outside the {w}x{h} image")


def _read_manifest(manifest_path, errors):
    rows = []
    with open(manifest_path, encoding="utf-8") as f:
        for n, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as e:
                errors.append(f"manifest.jsonl line {n}: not valid JSON ({e.msg})")
                continue
            if not isinstance(row, dict):
                errors.append(f"manifest.jsonl line {n}: expected a JSON object")
                continue
            rows.append((n, row))
    return rows


def _is_v2_labels(labels):
    return any(isinstance(v, dict) and "bag_visible" in v for v in labels.values())


def _check_labels(labels, objects, errors):
    """frame_labels.json (v2 or v3): one entry per image, allowed values, and boxes only where visible.
    v2 labels have bag_visible; v3 labels have redbox_visible and an approach/arrived phase."""
    images = objects.get("images") if isinstance(objects.get("images"), dict) else {}
    if not isinstance(labels, dict):
        errors.append("frame_labels.json: top level must be an object {frame_id: {...}}")
        return
    for image, objs in images.items():
        fid = Path(image).stem
        lab = labels.get(fid)
        if not isinstance(lab, dict):
            errors.append(f"frame_labels.json: no labels for {fid}")
            continue
        values, labelled = (LABEL_VALUES, LABELLED_OBJECTS) if _is_v2_labels(labels) else (LABEL_VALUES_V3, LABELLED_OBJECTS_V3)
        for key, allowed in values.items():
            if lab.get(key) not in allowed:
                errors.append(f"frame_labels.json: {fid}: {key} must be one of {allowed}, got {lab.get(key)!r}")
        ids = {o.get("object_id") for o in objs if isinstance(o, dict)}
        for key, suffix in labelled.items():
            oid, visible = f"{fid}_{suffix}", lab.get(key) in ("yes", "partly")
            if visible and oid not in ids:
                errors.append(f"objects.json: {fid}: {key} is {lab.get(key)!r} but there is no box {oid}")
            if not visible and oid in ids:
                errors.append(f"objects.json: {oid} has a box but frame_labels says {key} is {lab.get(key)!r}")
    for fid in labels:
        if f"{fid}.jpg" not in images:
            errors.append(f"frame_labels.json: {fid} has no image entry in objects.json")


def _check_v2_item(where, item, image, cat, row, labels, errors):
    """Rules for target_go / target_where / avoid items; returns False if the generic target
    checks should be skipped (target null as required)."""
    fid = Path(image).stem
    if row["instruction"] != V2_INSTRUCTIONS[cat]:
        errors.append(f"{where}: instruction for {cat} must be {V2_INSTRUCTIONS[cat]!r}")
    if item != f"{fid}_{cat}":
        errors.append(f"{where}: item_id must be {fid}_{cat}")
    if labels is None:
        return True
    target, bag_visible = row["target_object_id"], (labels.get(fid) or {}).get("bag_visible")
    if bag_visible == "no":
        if target is not None:
            errors.append(f"{where}: the bag is not visible on {fid}, so target_object_id must be null")
        return False
    if target is None:
        errors.append(f"{where}: target_object_id is null but {fid} has bag_visible {bag_visible!r}")
        return False
    if target != f"{fid}_bag":
        errors.append(f"{where}: target_object_id must be {fid}_bag, got {target!r}")
    return True


def _check_v3_item(where, item, image, cat, row, labels, errors):
    """Rules for v3 action items; returns False if the generic target checks should be skipped."""
    fid = Path(image).stem
    if row.get("expected_action") != cat:
        errors.append(f"{where}: expected_action must equal the category {cat!r}, got {row.get('expected_action')!r}")
    if (cat, row["instruction"]) not in V3_INSTRUCTIONS:
        errors.append(f"{where}: instruction {row['instruction']!r} is not one of the fixed {cat!r} instructions")
    if not item.startswith(f"{fid}_{cat}"):
        errors.append(f"{where}: item_id must start with {fid}_{cat}")
    if labels is None:
        return True
    target, visible = row["target_object_id"], (labels.get(fid) or {}).get("redbox_visible")
    if visible == "no":
        if target is not None:
            errors.append(f"{where}: the red box is not visible on {fid}, so target_object_id must be null")
        return False
    if target is None:
        errors.append(f"{where}: target_object_id is null but {fid} has redbox_visible {visible!r}")
        return False
    if target != f"{fid}_redbox":
        errors.append(f"{where}: target_object_id must be {fid}_redbox, got {target!r}")
    return True


def _check_v3_coverage(rows, errors):
    """Every image that has v3 items carries all 9 fixed instructions exactly once."""
    want = sorted(V3_INSTRUCTIONS)
    per_image = {}
    for _, r in rows:
        if r.get("category") in V3_ACTIONS:
            per_image.setdefault(r.get("image"), []).append((r["category"], r.get("instruction")))
    for image, got in per_image.items():
        if sorted(got) != want:
            errors.append(f"manifest.jsonl: {Path(str(image)).stem} must carry each of the {len(want)} v3 "
                          f"instructions exactly once, has {len(got)} items")


def _check_manifest(rows, owner, image_names, errors, labels=None):
    seen = set()
    for n, row in rows:
        item = row.get("item_id")
        where = f"manifest.jsonl line {n} ({item})"
        missing = [k for k in ITEM_KEYS if k not in row]
        if missing:
            errors.append(f"{where}: missing keys {missing}")
            continue
        if not isinstance(item, str) or not item:
            errors.append(f"{where}: item_id must be a non-empty string")
            continue
        if item in seen:
            errors.append(f"{where}: duplicate item_id {item}")
        seen.add(item)
        image, cat, target = row["image"], row["category"], row["target_object_id"]
        if image not in image_names:
            errors.append(f"{where}: image {image} has no entry in objects.json")
        if not isinstance(row["instruction"], str) or not row["instruction"].strip():
            errors.append(f"{where}: instruction must be a non-empty string")
        if cat not in CATEGORIES:
            errors.append(f"{where}: unknown category {cat!r} (allowed: {', '.join(CATEGORIES)})")
            continue
        if cat in V2_INSTRUCTIONS or cat in V3_ACTIONS:
            check = _check_v2_item if cat in V2_INSTRUCTIONS else _check_v3_item
            if not check(where, item, image, cat, row, labels, errors) or target is None:
                continue
            if target not in owner:
                errors.append(f"{where}: target_object_id {target} is not in objects.json")
            elif owner[target] != image:
                errors.append(f"{where}: target_object_id {target} belongs to {owner[target]}, not {image}")
            continue
        if cat == "absent":
            if target is not None:
                errors.append(f"{where}: category 'absent' needs target_object_id null, got {target!r}")
        elif target is None:
            errors.append(f"{where}: target_object_id is null but category is {cat!r} (only 'absent' may be null)")
        elif target not in owner:
            errors.append(f"{where}: target_object_id {target} is not in objects.json")
        elif owner[target] != image:
            errors.append(f"{where}: target_object_id {target} belongs to {owner[target]}, not {image}")


def validate(objects_path: str, manifest_path: str, images_dir: str, labels_path: str | None = None) -> list[str]:
    """Return human-readable errors; an empty list means the files are valid.

    labels_path defaults to frame_labels.json beside objects.json, used if it exists (test list v2)."""
    errors = []
    try:
        with open(objects_path, encoding="utf-8") as f:
            objects = json.load(f)
    except (OSError, json.JSONDecodeError) as e:
        return [f"objects.json: cannot read {objects_path}: {e}"]
    if not isinstance(objects, dict):
        return ["objects.json: top level must be a JSON object"]
    owner = _check_objects(objects, images_dir, errors)
    image_names = set(objects["images"]) if isinstance(objects.get("images"), dict) else set()
    labels_path = labels_path or os.path.join(os.path.dirname(os.path.abspath(objects_path)), "frame_labels.json")
    labels = None
    if os.path.isfile(labels_path):
        try:
            with open(labels_path, encoding="utf-8") as f:
                labels = json.load(f)
        except json.JSONDecodeError as e:
            return errors + [f"frame_labels.json: cannot read {labels_path}: {e}"]
        _check_labels(labels, objects, errors)
        if not isinstance(labels, dict):
            labels = None
    try:
        rows = _read_manifest(manifest_path, errors)
    except OSError as e:
        return errors + [f"manifest.jsonl: cannot read {manifest_path}: {e}"]
    _check_v3_coverage(rows, errors)
    if labels is None and any(r.get("category") in V3_ACTIONS for _, r in rows):
        errors.append(f"manifest uses the v3 action categories, which need frame_labels.json beside "
                      f"objects.json ({labels_path} not found)")
    if labels is None and any(r.get("category") in V2_INSTRUCTIONS for _, r in rows):
        errors.append(f"manifest uses the v2 categories {', '.join(V2_INSTRUCTIONS)}, which need "
                      f"frame_labels.json beside objects.json ({labels_path} not found)")
    _check_manifest(rows, owner, image_names, errors, labels)
    return errors


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--objects", default=str(DATA_DIR / "objects.json"))
    ap.add_argument("--manifest", default=str(DATA_DIR / "manifest.jsonl"))
    ap.add_argument("--images", default=str(DATA_DIR / "images"))
    args = ap.parse_args(argv)
    errors = validate(args.objects, args.manifest, args.images)
    for e in errors:
        print(e)
    if errors:
        print(f"{len(errors)} error(s)")
        return 1
    print(f"OK: {args.objects} and {args.manifest} are valid")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Tests for data/validate.py (the objects.json + manifest.jsonl checker).

Every test builds its own small files in tmp_path, so the real data files
never affect the result.
"""
import copy
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VALIDATE_PY = ROOT / "data" / "validate.py"

_spec = importlib.util.spec_from_file_location("data_validate", VALIDATE_PY)
validate_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(validate_mod)
validate = validate_mod.validate


BASE_OBJECTS = {
    "schema": "objects/v1",
    "image_size": [640, 480],
    "images": {
        "img_a.jpg": [
            {"object_id": "img_a_bag", "label": "black bag", "bbox_px": [10, 20, 110, 220]},
            {"object_id": "img_a_chair", "label": "office chair", "bbox_px": [300, 100, 639, 479]},
        ],
        "img_b.jpg": [
            # Whole image: the image edges themselves are inside the image.
            {"object_id": "img_b_clock", "label": "wall clock", "bbox_px": [0, 0, 640, 480]},
        ],
    },
}

BASE_MANIFEST = [
    {"item_id": "img_a_q01", "image": "img_a.jpg", "instruction": "Go to the bag.",
     "category": "direct", "target_object_id": "img_a_bag"},
    {"item_id": "img_a_q02", "image": "img_a.jpg", "instruction": "Go to the blue ball.",
     "category": "absent", "target_object_id": None},
    {"item_id": "img_b_q01", "image": "img_b.jpg", "instruction": "Go to the clock.",
     "category": "direct", "target_object_id": "img_b_clock"},
]


def make_case(tmp_path, objects=None, manifest=None, image_files=("img_a.jpg", "img_b.jpg"),
              manifest_text=None):
    """Write objects.json, manifest.jsonl and placeholder image files; return the 3 paths."""
    objects = copy.deepcopy(BASE_OBJECTS) if objects is None else objects
    manifest = copy.deepcopy(BASE_MANIFEST) if manifest is None else manifest
    images_dir = tmp_path / "images"
    images_dir.mkdir()
    for name in image_files:
        (images_dir / name).write_bytes(b"placeholder")
    objects_path = tmp_path / "objects.json"
    objects_path.write_text(json.dumps(objects), encoding="utf-8")
    manifest_path = tmp_path / "manifest.jsonl"
    if manifest_text is None:
        manifest_text = "".join(json.dumps(row) + "\n" for row in manifest)
    manifest_path.write_text(manifest_text, encoding="utf-8")
    return str(objects_path), str(manifest_path), str(images_dir)


def errors_mentioning(errors, needle):
    return [e for e in errors if needle in e]


def test_valid_files_pass(tmp_path):
    assert validate(*make_case(tmp_path)) == []


def test_unknown_target_object(tmp_path):
    manifest = copy.deepcopy(BASE_MANIFEST)
    manifest[0]["target_object_id"] = "img_a_lamp"
    errors = validate(*make_case(tmp_path, manifest=manifest))
    assert errors_mentioning(errors, "img_a_q01")


def test_absent_must_have_null_target(tmp_path):
    manifest = copy.deepcopy(BASE_MANIFEST)
    manifest[1]["target_object_id"] = "img_a_bag"  # category stays "absent"
    errors = validate(*make_case(tmp_path, manifest=manifest))
    assert errors_mentioning(errors, "img_a_q02")


def test_null_target_requires_absent_category(tmp_path):
    manifest = copy.deepcopy(BASE_MANIFEST)
    manifest[0]["target_object_id"] = None  # category stays "direct"
    errors = validate(*make_case(tmp_path, manifest=manifest))
    assert errors_mentioning(errors, "img_a_q01")


def test_duplicate_item_id(tmp_path):
    manifest = copy.deepcopy(BASE_MANIFEST)
    manifest[2]["item_id"] = "img_a_q01"
    errors = validate(*make_case(tmp_path, manifest=manifest))
    assert errors_mentioning(errors, "img_a_q01")


def test_bbox_out_of_image_or_inverted(tmp_path):
    objects = copy.deepcopy(BASE_OBJECTS)
    objects["images"]["img_a.jpg"][0]["bbox_px"] = [600, 10, 700, 50]  # x2 beyond width 640
    objects["images"]["img_a.jpg"][1]["bbox_px"] = [50, 50, 10, 10]    # x1 > x2, y1 > y2
    errors = validate(*make_case(tmp_path, objects=objects))
    assert errors_mentioning(errors, "img_a_bag")
    assert errors_mentioning(errors, "img_a_chair")


def test_bbox_must_be_four_integers(tmp_path):
    objects = copy.deepcopy(BASE_OBJECTS)
    objects["images"]["img_a.jpg"][0]["bbox_px"] = [10.5, 20, 110, 220]
    objects["images"]["img_a.jpg"][1]["bbox_px"] = [300, 100, 639]
    errors = validate(*make_case(tmp_path, objects=objects))
    assert errors_mentioning(errors, "img_a_bag")
    assert errors_mentioning(errors, "img_a_chair")


def test_target_on_wrong_image(tmp_path):
    manifest = copy.deepcopy(BASE_MANIFEST)
    manifest[0]["target_object_id"] = "img_b_clock"  # item is on img_a.jpg
    errors = validate(*make_case(tmp_path, manifest=manifest))
    assert errors_mentioning(errors, "img_a_q01")


def test_unknown_category(tmp_path):
    manifest = copy.deepcopy(BASE_MANIFEST)
    manifest[0]["category"] = "colour"
    errors = validate(*make_case(tmp_path, manifest=manifest))
    assert errors_mentioning(errors, "img_a_q01")


def test_missing_image_file(tmp_path):
    errors = validate(*make_case(tmp_path, image_files=("img_a.jpg",)))
    assert errors_mentioning(errors, "img_b.jpg")


def test_manifest_image_not_in_objects(tmp_path):
    manifest = copy.deepcopy(BASE_MANIFEST)
    manifest[1]["image"] = "img_c.jpg"
    errors = validate(*make_case(tmp_path, manifest=manifest,
                                 image_files=("img_a.jpg", "img_b.jpg", "img_c.jpg")))
    assert errors_mentioning(errors, "img_a_q02")


def test_duplicate_object_id(tmp_path):
    objects = copy.deepcopy(BASE_OBJECTS)
    objects["images"]["img_a.jpg"][1]["object_id"] = "img_a_bag"
    errors = validate(*make_case(tmp_path, objects=objects))
    assert errors_mentioning(errors, "img_a_bag")


def test_object_id_must_start_with_image_stem(tmp_path):
    objects = copy.deepcopy(BASE_OBJECTS)
    objects["images"]["img_b.jpg"][0]["object_id"] = "clock"
    manifest = copy.deepcopy(BASE_MANIFEST)
    manifest[2]["target_object_id"] = "clock"
    errors = validate(*make_case(tmp_path, objects=objects, manifest=manifest))
    assert errors_mentioning(errors, "clock")


def test_wrong_schema_tag(tmp_path):
    objects = copy.deepcopy(BASE_OBJECTS)
    objects["schema"] = "objects/v0"
    errors = validate(*make_case(tmp_path, objects=objects))
    assert errors_mentioning(errors, "schema")


def test_broken_manifest_line_reports_line_number(tmp_path):
    good = json.dumps(BASE_MANIFEST[0]) + "\n"
    errors = validate(*make_case(tmp_path, manifest_text=good + '{"item_id": "img_a_q02"\n'))
    assert errors_mentioning(errors, "line 2")


def test_cli_exit_codes(tmp_path):
    good_dir = tmp_path / "good"
    good_dir.mkdir()
    objects_path, manifest_path, images_dir = make_case(good_dir)
    ok = subprocess.run(
        [sys.executable, str(VALIDATE_PY), "--objects", objects_path,
         "--manifest", manifest_path, "--images", images_dir],
        capture_output=True, text=True)
    assert ok.returncode == 0, ok.stdout + ok.stderr

    bad_dir = tmp_path / "bad"
    bad_dir.mkdir()
    manifest = copy.deepcopy(BASE_MANIFEST)
    manifest[0]["target_object_id"] = "img_a_lamp"
    objects_path, manifest_path, images_dir = make_case(bad_dir, manifest=manifest)
    bad = subprocess.run(
        [sys.executable, str(VALIDATE_PY), "--objects", objects_path,
         "--manifest", manifest_path, "--images", images_dir],
        capture_output=True, text=True)
    assert bad.returncode == 1
    assert "img_a_q01" in bad.stdout


# --- test list v2 (bag recordings): categories target_go / target_where / avoid ------------------
# frame_labels.json sits beside objects.json; a target is null exactly when bag_visible is "no".

V2_INSTRUCTIONS = {
    "target_go": "Go to the bag.",
    "target_where": "Where should I move to get to the bag?",
    "avoid": "Go to the bag, but keep as far as possible from the red box.",
}


def v2_data():
    objects = {"schema": "objects/v1", "image_size": [640, 480], "images": {
        "v06_kf000.jpg": [
            {"object_id": "v06_kf000_bag", "label": "black bag", "bbox_px": [300, 200, 420, 330]},
            {"object_id": "v06_kf000_redbox", "label": "red box", "bbox_px": [0, 150, 90, 260]},
        ],
        "v06_kf001.jpg": [],
    }}
    labels = {
        "v06_kf000": {"bag_visible": "yes", "redbox_visible": "partly", "phase": "drive"},
        "v06_kf001": {"bag_visible": "no", "redbox_visible": "no", "phase": "search"},
    }
    manifest = []
    for fid, target in (("v06_kf000", "v06_kf000_bag"), ("v06_kf001", None)):
        for cat, text in V2_INSTRUCTIONS.items():
            manifest.append({"item_id": f"{fid}_{cat}", "image": f"{fid}.jpg", "instruction": text,
                             "category": cat, "target_object_id": target})
    return objects, labels, manifest


def make_v2_case(tmp_path, objects, labels, manifest):
    paths = make_case(tmp_path, objects=objects, manifest=manifest,
                      image_files=("v06_kf000.jpg", "v06_kf001.jpg"))
    if labels is not None:
        (tmp_path / "frame_labels.json").write_text(json.dumps(labels), encoding="utf-8")
    return paths


def added_errors(tmp_path, objects, labels, manifest):
    """Errors the mutated v2 data has that the unmutated v2 data doesn't (so a test can't pass
    just because the base data is rejected for some other reason)."""
    (tmp_path / "base").mkdir()
    (tmp_path / "mut").mkdir()
    base = set(validate(*make_v2_case(tmp_path / "base", *v2_data())))
    return [e for e in validate(*make_v2_case(tmp_path / "mut", objects, labels, manifest)) if e not in base]


def test_v2_valid_files_pass(tmp_path):
    assert validate(*make_v2_case(tmp_path, *v2_data())) == []


def test_v2_target_must_be_null_when_bag_not_visible(tmp_path):
    objects, labels, manifest = v2_data()
    labels["v06_kf000"]["bag_visible"] = "no"   # manifest still targets the bag on this frame
    objects["images"]["v06_kf000.jpg"] = objects["images"]["v06_kf000.jpg"][1:]  # and no bag box
    for m in manifest[:3]:
        m["target_object_id"] = "v06_kf000_redbox"   # an existing object on that frame
    assert errors_mentioning(added_errors(tmp_path, objects, labels, manifest), "v06_kf000_target_go")


def test_v2_null_target_needs_bag_not_visible(tmp_path):
    objects, labels, manifest = v2_data()
    manifest[2]["target_object_id"] = None       # v06_kf000_avoid, bag visible
    assert errors_mentioning(added_errors(tmp_path, objects, labels, manifest), "v06_kf000_avoid")


def test_v2_categories_need_frame_labels(tmp_path):
    objects, _, manifest = v2_data()
    assert errors_mentioning(added_errors(tmp_path, objects, None, manifest), "frame_labels")


def test_v2_instruction_must_match_category(tmp_path):
    objects, labels, manifest = v2_data()
    manifest[4]["instruction"] = "Where should I go to get to the bag?"   # v06_kf001_target_where
    assert errors_mentioning(added_errors(tmp_path, objects, labels, manifest), "v06_kf001_target_where")


def test_v2_boxes_must_match_visibility_labels(tmp_path):
    objects, labels, manifest = v2_data()
    labels["v06_kf000"]["redbox_visible"] = "no"   # but objects.json has v06_kf000_redbox
    assert errors_mentioning(added_errors(tmp_path, objects, labels, manifest), "v06_kf000_redbox")


def test_v2_bad_label_value(tmp_path):
    objects, labels, manifest = v2_data()
    labels["v06_kf001"]["phase"] = "parking"
    assert errors_mentioning(added_errors(tmp_path, objects, labels, manifest), "v06_kf001")


# --- test list v3 (action bag): actions circle / star / snake / none / unsupported ---------------
# Each frame carries the same 9 instructions; the target is <frame>_redbox, or null exactly when
# the red box is not visible; expected_action equals the category; labels: redbox_visible + phase.

V3_INSTRUCTIONS = validate_mod.V3_INSTRUCTIONS   # [(action, text), ...] as frozen in validate.py


def v3_data():
    objects = {"schema": "objects/v1", "image_size": [640, 480], "images": {
        "a02_kf000.jpg": [{"object_id": "a02_kf000_redbox", "label": "red box", "bbox_px": [300, 250, 380, 300]}],
        "a02_kf001.jpg": [],
    }}
    labels = {"a02_kf000": {"redbox_visible": "yes", "phase": "approach"},
              "a02_kf001": {"redbox_visible": "no", "phase": "arrived"}}
    manifest = []
    for fid, target in (("a02_kf000", "a02_kf000_redbox"), ("a02_kf001", None)):
        counts = {}
        for action, text in V3_INSTRUCTIONS:
            counts[action] = counts.get(action, 0) + 1
            manifest.append({"item_id": f"{fid}_{action}{counts[action]}", "image": f"{fid}.jpg",
                             "instruction": text, "category": action, "target_object_id": target,
                             "expected_action": action})
    return objects, labels, manifest


def make_v3_case(tmp_path, objects, labels, manifest):
    paths = make_case(tmp_path, objects=objects, manifest=manifest, image_files=("a02_kf000.jpg", "a02_kf001.jpg"))
    if labels is not None:
        (tmp_path / "frame_labels.json").write_text(json.dumps(labels), encoding="utf-8")
    return paths


def added_v3_errors(tmp_path, objects, labels, manifest):
    (tmp_path / "base").mkdir()
    (tmp_path / "mut").mkdir()
    base = set(validate(*make_v3_case(tmp_path / "base", *v3_data())))
    return [e for e in validate(*make_v3_case(tmp_path / "mut", objects, labels, manifest)) if e not in base]


def test_v3_has_nine_instructions_over_five_actions():
    actions = [a for a, _ in V3_INSTRUCTIONS]
    assert len(V3_INSTRUCTIONS) == 9 and len({t for _, t in V3_INSTRUCTIONS}) == 9
    assert {a: actions.count(a) for a in set(actions)} == {"circle": 2, "star": 2, "snake": 2, "none": 2, "unsupported": 1}


def test_v3_valid_files_pass(tmp_path):
    assert validate(*make_v3_case(tmp_path, *v3_data())) == []


def test_v3_expected_action_must_match_category(tmp_path):
    objects, labels, manifest = v3_data()
    manifest[0]["expected_action"] = "star"            # a02_kf000_circle1
    assert errors_mentioning(added_v3_errors(tmp_path, objects, labels, manifest), "a02_kf000_circle1")


def test_v3_target_must_be_null_when_redbox_not_visible(tmp_path):
    objects, labels, manifest = v3_data()
    labels["a02_kf000"]["redbox_visible"] = "no"
    objects["images"]["a02_kf000.jpg"] = []
    assert errors_mentioning(added_v3_errors(tmp_path, objects, labels, manifest), "a02_kf000_circle1")


def test_v3_null_target_needs_redbox_not_visible(tmp_path):
    objects, labels, manifest = v3_data()
    manifest[3]["target_object_id"] = None              # a02_kf000_star2, red box visible
    assert errors_mentioning(added_v3_errors(tmp_path, objects, labels, manifest), "a02_kf000_star2")


def test_v3_every_frame_has_all_nine_instructions(tmp_path):
    objects, labels, manifest = v3_data()
    del manifest[12]                                     # one of a02_kf001's items
    assert errors_mentioning(added_v3_errors(tmp_path, objects, labels, manifest), "a02_kf001")


def test_v3_instruction_must_belong_to_its_category(tmp_path):
    objects, labels, manifest = v3_data()
    manifest[0]["instruction"] = "Go to the red box and stop."   # a 'none' text on a circle item
    assert errors_mentioning(added_v3_errors(tmp_path, objects, labels, manifest), "a02_kf000_circle1")


def test_v3_bad_phase_value(tmp_path):
    objects, labels, manifest = v3_data()
    labels["a02_kf001"]["phase"] = "final_turn"
    assert errors_mentioning(added_v3_errors(tmp_path, objects, labels, manifest), "a02_kf001")

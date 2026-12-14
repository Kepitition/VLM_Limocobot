"""Tests for tools/make_annotate_data.py (writes tools/annotate_data.js for annotate.html)."""
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GENERATOR_PY = ROOT / "tools" / "make_annotate_data.py"

_spec = importlib.util.spec_from_file_location("make_annotate_data", GENERATOR_PY)
gen = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gen)

OBJECTS = {
    "schema": "objects/v1",
    "image_size": [640, 480],
    "images": {
        "img_a.jpg": [{"object_id": "img_a_bag", "label": "black bag", "bbox_px": [10, 20, 110, 220]}],
    },
}
MANIFEST = [
    {"item_id": "img_a_q01", "image": "img_a.jpg", "instruction": "Go to the bag.",
     "category": "direct", "target_object_id": "img_a_bag"},
    {"item_id": "img_a_q02", "image": "img_a.jpg", "instruction": "Go to the blue ball.",
     "category": "absent", "target_object_id": None},
]
PREFIX = "window.ANNOT = "


def write_inputs(tmp_path):
    objects_path = tmp_path / "objects.json"
    objects_path.write_text(json.dumps(OBJECTS), encoding="utf-8")
    manifest_path = tmp_path / "manifest.jsonl"
    # A blank line at the end, as editors often leave one.
    manifest_path.write_text("".join(json.dumps(r) + "\n" for r in MANIFEST) + "\n", encoding="utf-8")
    return objects_path, manifest_path


def read_payload(js_path):
    text = Path(js_path).read_text(encoding="utf-8")
    assert text.startswith(PREFIX)
    assert text.rstrip().endswith(";")
    return json.loads(text[len(PREFIX):].rstrip().rstrip(";"))


def test_generated_js_holds_objects_and_manifest(tmp_path):
    objects_path, manifest_path = write_inputs(tmp_path)
    out = tmp_path / "annotate_data.js"
    gen.write_annotate_data(str(objects_path), str(manifest_path), str(out))
    assert read_payload(out) == {"objects": OBJECTS, "manifest": MANIFEST}


def test_cli_writes_given_out_path(tmp_path):
    objects_path, manifest_path = write_inputs(tmp_path)
    out = tmp_path / "sub" / "annotate_data.js"
    out.parent.mkdir()
    res = subprocess.run(
        [sys.executable, str(GENERATOR_PY), "--objects", str(objects_path),
         "--manifest", str(manifest_path), "--out", str(out)],
        capture_output=True, text=True)
    assert res.returncode == 0, res.stdout + res.stderr
    assert read_payload(out)["manifest"][1]["target_object_id"] is None


def test_images_base_is_written_when_given(tmp_path):
    objects_path, manifest_path = write_inputs(tmp_path)
    out = tmp_path / "annotate_data.js"
    gen.write_annotate_data(str(objects_path), str(manifest_path), str(out), images_base="../data/bags_v2/images/")
    assert read_payload(out)["images_base"] == "../data/bags_v2/images/"


def test_images_base_left_out_by_default(tmp_path):
    objects_path, manifest_path = write_inputs(tmp_path)
    out = tmp_path / "annotate_data.js"
    gen.write_annotate_data(str(objects_path), str(manifest_path), str(out))
    assert "images_base" not in read_payload(out)

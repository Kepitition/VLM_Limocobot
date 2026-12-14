"""Tests for tools/contact_sheet.py (all images with their boxes and instructions, one PNG)."""
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SHEET_PY = ROOT / "tools" / "contact_sheet.py"

_spec = importlib.util.spec_from_file_location("contact_sheet", SHEET_PY)
cs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cs)

GRAY = (128, 128, 128)
OBJECTS = {
    "schema": "objects/v1",
    "image_size": [640, 480],
    "images": {
        "img_a.jpg": [{"object_id": "img_a_bag", "label": "black bag", "bbox_px": [100, 100, 200, 150]}],
        "img_b.jpg": [{"object_id": "img_b_clock", "label": "clock", "bbox_px": [300, 300, 400, 400]}],
    },
}
MANIFEST = [
    {"item_id": "img_a_q01", "image": "img_a.jpg", "instruction": "Go to the bag.",
     "category": "direct", "target_object_id": "img_a_bag"},
    {"item_id": "img_a_q02", "image": "img_a.jpg", "instruction": "Go to the blue ball.",
     "category": "absent", "target_object_id": None},
    {"item_id": "img_b_q01", "image": "img_b.jpg", "instruction": "Go to the clock.",
     "category": "direct", "target_object_id": "img_b_clock"},
]


def write_case(tmp_path):
    images = tmp_path / "images"
    images.mkdir()
    for name in OBJECTS["images"]:
        # PNG bytes under a .jpg name: lossless, so the gray stays exact; Pillow reads by content.
        Image.new("RGB", (640, 480), GRAY).save(images / name, format="PNG")
    objects_path = tmp_path / "objects.json"
    objects_path.write_text(json.dumps(OBJECTS), encoding="utf-8")
    manifest_path = tmp_path / "manifest.jsonl"
    manifest_path.write_text("".join(json.dumps(r) + "\n" for r in MANIFEST), encoding="utf-8")
    return str(objects_path), str(manifest_path), str(images)


def test_item_lines_name_the_target_or_absent():
    assert cs.item_lines(MANIFEST, "img_a.jpg") == [
        "q01 [direct] Go to the bag. -> img_a_bag",
        "q02 [absent] Go to the blue ball. -> (absent)",
    ]


def test_boxes_drawn_on_each_image_and_nowhere_inside(tmp_path):
    out = tmp_path / "sheet.png"
    cs.make_contact_sheet(*write_case(tmp_path), str(out))
    sheet = Image.open(out).convert("RGB")
    for index, (x_mid, y_top, y_inside) in enumerate([(150, 100, 125), (350, 300, 350)]):
        ox, oy = cs.image_origin(index)
        assert sheet.getpixel((ox + x_mid, oy + y_top)) != GRAY, f"image {index}: top edge not drawn"
        assert sheet.getpixel((ox + x_mid, oy + y_inside)) == GRAY, f"image {index}: inside of the box painted"
        assert sheet.getpixel((ox + 600, oy + 460)) == GRAY, f"image {index}: not pasted at image_origin"


def test_box_labels_stay_inside_the_image(tmp_path):
    # A box touching the top edge (its label must not cover the image title above) and one
    # touching the right edge (its label must not spill into the gap before the text column).
    objects = {"schema": "objects/v1", "image_size": [640, 480], "images": {"img_a.jpg": [
        {"object_id": "img_a_top_edge_box", "label": "x", "bbox_px": [500, 0, 600, 50]},
        {"object_id": "img_a_right_edge_box", "label": "x", "bbox_px": [600, 200, 640, 300]},
    ]}}
    images = tmp_path / "images"
    images.mkdir()
    Image.new("RGB", (640, 480), GRAY).save(images / "img_a.jpg", format="PNG")
    objects_path = tmp_path / "objects.json"
    objects_path.write_text(json.dumps(objects), encoding="utf-8")
    manifest_path = tmp_path / "manifest.jsonl"
    manifest_path.write_text("", encoding="utf-8")
    out = tmp_path / "sheet.png"
    cs.make_contact_sheet(str(objects_path), str(manifest_path), str(images), str(out))
    sheet = Image.open(out).convert("RGB")
    ox, oy = cs.image_origin(0)
    white = (255, 255, 255)
    assert sheet.getpixel((ox + 504, oy - 8)) == white, "top-edge label drawn over the title strip"
    assert sheet.getpixel((ox + 645, oy + 192)) == white, "right-edge label spills past the image"


def test_sheet_holds_every_image_and_a_text_column(tmp_path):
    out = tmp_path / "sheet.png"
    cs.make_contact_sheet(*write_case(tmp_path), str(out))
    w, h = Image.open(out).size
    ox, oy = cs.image_origin(len(OBJECTS["images"]) - 1)
    assert h >= oy + 480
    assert w >= ox + 640 + 300


def test_cli_writes_png(tmp_path):
    objects_path, manifest_path, images = write_case(tmp_path)
    out = tmp_path / "cli_sheet.png"
    res = subprocess.run(
        [sys.executable, str(SHEET_PY), "--objects", objects_path, "--manifest", manifest_path,
         "--images", images, "--out", str(out)],
        capture_output=True, text=True)
    assert res.returncode == 0, res.stdout + res.stderr
    assert Image.open(out).format == "PNG"

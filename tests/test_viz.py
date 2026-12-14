"""Tests for tools/viz.py: `python3 -m tools.viz html|video` (Pillow + standard library, host pytest)."""
import json
from pathlib import Path

import pytest

Image = pytest.importorskip("PIL.Image")

from tools import viz  # noqa: E402

MANIFEST = [
    {"item_id": "v06_kf000_target_go", "image": "v06_kf000.jpg", "instruction": "Go to the bag.",
     "category": "target_go", "target_object_id": None},
    {"item_id": "v06_kf000_avoid", "image": "v06_kf000.jpg", "category": "avoid", "target_object_id": None,
     "instruction": "Go to the bag, but keep as far as possible from the Red box."},
    {"item_id": "d07_kf000_target_go", "image": "d07_kf000.jpg", "instruction": "Go to the bag.",
     "category": "target_go", "target_object_id": "d07_kf000_bag"},
    {"item_id": "d07_kf000_avoid", "image": "d07_kf000.jpg", "category": "avoid", "target_object_id": "d07_kf000_bag",
     "instruction": "Go to the bag, but keep as far as possible from the Red box."},
]
OBJECTS = {"schema": "objects/v1", "image_size": [640, 480], "images": {
    "v06_kf000.jpg": [],
    "d07_kf000.jpg": [{"object_id": "d07_kf000_bag", "label": "bag", "bbox_px": [300, 200, 400, 300]},
                      {"object_id": "d07_kf000_redbox", "label": "red box", "bbox_px": [50, 300, 120, 340]}]}}


def point_rec(item, seed=0, found=True, point=(350, 250), bbox=(310, 210, 390, 290), avoid=(), parsed=True,
              finish="stop"):
    return {"item_id": item["item_id"], "image": item["image"], "instruction": item["instruction"],
            "category": item["category"], "seed": seed, "finish_reason": finish,
            "parsed": ({"found": found} if parsed else None),
            "point_px": list(point) if (parsed and found) else None,
            "bbox_px": list(bbox) if (parsed and found and bbox) else None,
            "avoid_px": [{"label": "red box", "point_px": list(p), "bbox_px": None} for p in avoid]}


def box_rec(item, seed=0, found=True, bbox=(300, 200, 400, 300)):
    return {"item_id": item["item_id"], "image": item["image"], "instruction": item["instruction"],
            "category": item["category"], "seed": seed, "finish_reason": "stop",
            "parsed": {"found": found}, "bbox_px": list(bbox) if found else None}


def write_run(root: Path, name: str, recs, config=None, located=None) -> str:
    d = root / name
    d.mkdir(parents=True)
    cfg = {"model": {"hf_id": "Qwen/Qwen3.5-9B"}, "mode": "nothink", "prompt_version": name,
           "manifest_path": str(root / "manifest.jsonl"), "images_dir": str(root / "images")}
    cfg.update(config or {})
    (d / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    (d / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs), encoding="utf-8")
    if located is not None:
        (d / "located.jsonl").write_text("".join(json.dumps(r) + "\n" for r in located), encoding="utf-8")
    return str(d)


@pytest.fixture
def data(tmp_path):
    (tmp_path / "images").mkdir()
    for name, shade in (("v06_kf000.jpg", 90), ("d07_kf000.jpg", 120)):
        Image.new("RGB", (640, 480), (shade, shade, shade)).save(tmp_path / "images" / name)
    (tmp_path / "manifest.jsonl").write_text("".join(json.dumps(i) + "\n" for i in MANIFEST), encoding="utf-8")
    (tmp_path / "objects.json").write_text(json.dumps(OBJECTS), encoding="utf-8")
    return tmp_path


# --- selection and rows ---------------------------------------------------------------------------

def test_filters_select_items_in_manifest_order():
    present = {i["item_id"] for i in MANIFEST}
    pick = lambda *f: [i["item_id"] for i in viz.select_items(MANIFEST, present, viz.parse_filters(list(f)))]
    assert pick() == [i["item_id"] for i in MANIFEST]
    assert pick("category=avoid") == ["v06_kf000_avoid", "d07_kf000_avoid"]
    assert pick("image=d07_") == ["d07_kf000_target_go", "d07_kf000_avoid"]
    assert pick("instruction=red box", "image=v06") == ["v06_kf000_avoid"]          # case-insensitive substring
    assert pick("category=target_go,avoid", "item=d07") == ["d07_kf000_target_go", "d07_kf000_avoid"]
    assert [i["item_id"] for i in viz.select_items(MANIFEST, {"d07_kf000_avoid"}, {})] == ["d07_kf000_avoid"]
    with pytest.raises(ValueError):
        viz.parse_filters(["colour=red"])


def test_one_row_per_run_and_seed_with_distinct_non_green_colours(data):
    a = write_run(data, "point_object_v1", [point_rec(MANIFEST[0], seed=0), point_rec(MANIFEST[0], seed=1)])
    b = write_run(data, "point_floor_v1", [point_rec(MANIFEST[0])])
    rows = viz.load_rows([a, b])
    assert [r["label"] for r in rows] == ["Qwen3.5-9B nothink point_object_v1 s0",
                                          "Qwen3.5-9B nothink point_object_v1 s1", "Qwen3.5-9B nothink point_floor_v1"]
    assert len({r["color"] for r in rows}) == 3 and viz.GT_COLOR not in {r["color"] for r in rows}
    assert [r["label"] for r in viz.load_rows([a, b], labels=["A", "B"])] == ["A s0", "A s1", "B"]


def test_status_text_found_stop_no_depth_unreadable_cut_off():
    item = MANIFEST[2]
    assert viz.status_text(point_rec(item), {"no_depth": False, "stop_base": [1.684, -0.141, 0.2]}) == \
        "found · stop (1.68, -0.14) m"
    assert viz.status_text(point_rec(item), {"no_depth": True, "stop_base": None}) == "found · no depth"
    assert viz.status_text(point_rec(item, found=False), None) == "not found"
    assert viz.status_text(point_rec(item, parsed=False), None) == "unreadable"
    assert viz.status_text(point_rec(item, parsed=False, finish="length"), None) == "cut off"
    assert viz.status_text(None, None) == "-"


# --- HTML -----------------------------------------------------------------------------------------

def test_html_one_view_per_item_with_each_runs_marks_and_gt(data):
    a = write_run(data, "A", [point_rec(i, avoid=[(80, 320)]) for i in MANIFEST],
                  located=[{"item_id": MANIFEST[3]["item_id"], "seed": 0, "no_depth": False,
                            "stop_base": [1.684, -0.141, 0.2]}])
    b = write_run(data, "B", [box_rec(i) for i in MANIFEST])
    out = data / "page.html"
    assert viz.main(["html", a, b, "--objects", str(data / "objects.json"), "--out", str(out)]) == 0
    html = out.read_text(encoding="utf-8")
    rows = viz.load_rows([a, b])
    assert html.count('<div class="view"') == 4
    ca, cb = rows[0]["color"], rows[1]["color"]
    assert f'<circle cx="350.0" cy="250.0" r="9" stroke="{ca}"' in html                       # A's point
    assert f'<rect x="300.0" y="200.0" width="100.0" height="100.0" stroke="{cb}"' in html     # B's box
    assert f'<rect x="300.0" y="200.0" width="100.0" height="100.0" stroke="{viz.GT_COLOR}"' in html  # correct box
    assert "stop (1.68, -0.14) m" in html
    assert "the Red box." in html and "data:image/jpeg;base64," in html
    assert "ArrowRight" in html                                                               # keyboard prev/next


# --- video ----------------------------------------------------------------------------------------

def test_render_frame_draws_in_the_runs_colour_and_has_a_fixed_size(data):
    rows = [{"label": "A", "color": "#1f6fd1", "records": {MANIFEST[2]["item_id"]: point_rec(MANIFEST[2], point=(100, 100))},
             "located": {}}]
    img = Image.open(data / "images" / "d07_kf000.jpg").convert("RGB")
    frame = viz.render_frame(MANIFEST[2], rows, img, gt_boxes=[], layout=viz.frame_layout(rows, [MANIFEST[2]]))
    top = viz.frame_layout(rows, [MANIFEST[2]])["legend_h"]
    r, g, b = frame.getpixel((100 + 9, 100 + top))                  # on A's circle
    assert abs(r - 0x1f) < 40 and abs(g - 0x6f) < 40 and abs(b - 0xd1) < 40
    assert frame.size[0] == 640 and frame.size[1] > 480 and frame.size[1] % 2 == 0


def test_write_video_falls_back_to_gif_without_ffmpeg(tmp_path, monkeypatch):
    monkeypatch.setattr(viz, "find_ffmpeg", lambda: None)
    frames = [Image.new("RGB", (64, 48), c) for c in ("red", "blue")]
    out = viz.write_video(frames, tmp_path / "clip.mp4", fps=2)
    assert out == tmp_path / "clip.gif"
    with Image.open(out) as gif:
        assert gif.n_frames == 2 and gif.info["duration"] == 500


def test_ffmpeg_command():
    assert viz.ffmpeg_command("/tmp/f/%05d.png", 2.5, "/out/clip.mp4") == [
        "ffmpeg", "-y", "-loglevel", "error", "-framerate", "2.5", "-i", "/tmp/f/%05d.png",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "/out/clip.mp4"]


def test_find_ffmpeg_order(tmp_path, monkeypatch):
    home = tmp_path / "home"
    (home / ".local" / "bin").mkdir(parents=True)
    user_bin = home / ".local" / "bin" / "ffmpeg"
    user_bin.write_text("")
    explicit = tmp_path / "my_ffmpeg"
    explicit.write_text("")
    monkeypatch.delenv("VIZ_FFMPEG", raising=False)
    monkeypatch.setattr(viz.shutil, "which", lambda name: None)
    assert viz.find_ffmpeg(home=home) == str(user_bin)               # Thor: ~/.local/bin isn't on a non-login PATH
    monkeypatch.setattr(viz.shutil, "which", lambda name: "/usr/bin/ffmpeg")
    assert viz.find_ffmpeg(home=home) == "/usr/bin/ffmpeg"           # PATH before the fallback folders
    monkeypatch.setenv("VIZ_FFMPEG", str(explicit))
    assert viz.find_ffmpeg(home=home) == str(explicit)               # an explicit choice wins
    monkeypatch.delenv("VIZ_FFMPEG")
    monkeypatch.setattr(viz.shutil, "which", lambda name: None)
    assert viz.find_ffmpeg(home=tmp_path / "nobody") is None


def test_write_video_mp4_with_a_real_ffmpeg(tmp_path):
    exe = viz.find_ffmpeg()
    if exe is None:
        pytest.skip("no ffmpeg on this machine")
    frames = [Image.new("RGB", (64, 48), c) for c in ("red", "green", "blue")]
    out = viz.write_video(frames, tmp_path / "clip.mp4", fps=2)
    assert out == tmp_path / "clip.mp4"
    head = out.read_bytes()[:16]
    assert b"ftyp" in head                                            # an MP4 container


def test_cli_video_end_to_end(data):
    a = write_run(data, "A", [point_rec(i) for i in MANIFEST])
    out = data / "clip.gif"
    assert viz.main(["video", a, "--filter", "category=avoid", "--fps", "4", "--out", str(out)]) == 0   # .gif: always GIF
    with Image.open(out) as gif:
        assert gif.n_frames == 2 and gif.info["duration"] == 250


# --- exploratory jobs: supervisor actions and avoid paths ---------------------------------------------

def test_status_text_shows_the_supervisor_action():
    rec = dict(point_rec(MANIFEST[2]), parsed={"found": True, "action": "go_to"}, action="go_to")
    assert viz.status_text(rec, None) == "go_to"
    rec = dict(point_rec(MANIFEST[2], found=False), parsed={"found": False, "action": "turn_search"},
               action="turn_search")
    assert viz.status_text(rec, None) == "turn_search"


def test_status_text_shows_path_distances_to_the_red_box():
    loc = {"no_depth": False, "stop_base": [2.18, 0.0, 0.0], "d_path_redbox_m": 0.257, "d_straight_redbox_m": 0.01}
    assert viz.status_text(point_rec(MANIFEST[2]), loc) == \
        "found · stop (2.18, 0.00) m · path 0.26 m from red box (straight line 0.01 m)"


def test_html_and_frames_draw_the_path_as_a_line(data):
    item = MANIFEST[3]
    r = dict(point_rec(item, point=(320, 240)), path_px=[[320, 470], [200, 360], [320, 240]])
    a = write_run(data, "P", [r])
    out = data / "path.html"
    assert viz.main(["html", a, "--out", str(out)]) == 0
    color = viz.load_rows([a])[0]["color"]
    assert f'<polyline points="320.0,470.0 200.0,360.0 320.0,240.0" stroke="{color}"' in out.read_text(encoding="utf-8")
    rows = [{"label": "P", "color": "#e8590c", "records": {item["item_id"]: r}, "located": {}}]
    img = Image.open(data / "images" / "d07_kf000.jpg").convert("RGB")
    layout = viz.frame_layout(rows, [item])
    frame = viz.render_frame(item, rows, img, gt_boxes=[], layout=layout)
    red, green, blue = frame.getpixel((260, 415 + layout["legend_h"]))     # midway on the first segment
    assert red > 180 and blue < 90


def test_frame_info_is_shown_under_each_frame(data):
    a = write_run(data, "A", [point_rec(i) for i in MANIFEST])
    info = data / "frame_labels.json"
    info.write_text(json.dumps({"d07_kf000": {"bag_visible": "yes", "phase": "search"}}), encoding="utf-8")
    out = data / "info.html"
    assert viz.main(["html", a, "--frame-info", str(info), "--filter", "image=d07", "--out", str(out)]) == 0
    html = out.read_text(encoding="utf-8")
    assert html.count("bag_visible: yes · phase: search") == 2          # both d07 items
    assert viz.frame_info_text({"d07_kf000": {"phase": "drive"}}, MANIFEST[0]) == ""   # no entry for v06_kf000
    gif = data / "info.gif"
    assert viz.main(["video", a, "--frame-info", str(info), "--filter", "image=d07", "--out", str(gif)]) == 0


def test_status_text_shows_the_motion_on_arrival():
    r = dict(point_rec(MANIFEST[2]), robot_action="circle", arrival_raw="go around")
    assert viz.status_text(r, None) == "found · on arrival: circle (go around)"
    r = dict(point_rec(MANIFEST[2]), robot_action="star", arrival_raw="star")
    assert viz.status_text(r, None) == "found · on arrival: star"

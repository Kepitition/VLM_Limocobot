"""Tests for tools/run_viewer.py: a compact HTML page, one box per test item with a row per run and seed."""
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from run_viewer import build_viewer, make_rows, render_viewer  # noqa: E402

ITEMS = {
    "img_018_q02": {"item_id": "img_018_q02", "image": "img_018.jpg", "category": "direct",
                    "instruction": "Draw a bounding box around the clock.", "target_object_id": "img_018_clock"},
    "img_018_q08": {"item_id": "img_018_q08", "image": "img_018.jpg", "category": "absent",
                    "instruction": "Draw a bounding box around the blue ball.", "target_object_id": None},
}
GT = {"img_018_q02": [366, 176, 418, 242], "img_018_q08": None}


def config(mode):
    return {"run_id": f"qwen3.5-9b_{mode}_x", "model_key": "qwen3.5-9b", "mode": mode,
            "model": {"hf_id": "Qwen/Qwen3.5-9B"}, "manifest_path": "manifest.jsonl"}


def rec(item_id, mode, seed, found, bbox_px, thinking="", finish="stop", parsed=True):
    p = {"found": found, "bbox": bbox_px, "label": None, "n_boxes": int(found)} if parsed else None
    return {"item_id": item_id, "image": "img_018.jpg", "instruction": ITEMS[item_id]["instruction"],
            "model": "qwen3.5-9b", "mode": mode, "seed": seed, "thinking_text": thinking, "answer_text": "",
            "parsed": p, "parse_error": None if parsed else "no JSON", "bbox_px": bbox_px if (parsed and found) else None,
            "finish_reason": finish, "image_wh": [640, 480]}


def two_runs():
    nothink = [rec("img_018_q02", "nothink", s, True, [363, 178, 415, 235]) for s in (0, 1)] + \
              [rec("img_018_q08", "nothink", s, False, None) for s in (0, 1)]
    think = [rec("img_018_q02", "think", 0, True, [10, 20, 110, 220], thinking="the <b>clock</b> & more"),
             rec("img_018_q08", "think", 0, True, [0, 0, 50, 50], thinking="maybe a ball")]
    return make_rows([(config("nothink"), nothink), (config("think"), think)])


def test_one_box_per_item_with_one_row_per_run_and_seed():
    html = render_viewer(two_runs(), ITEMS, GT, images={})
    assert html.count('<div class="item"') == 2
    assert html.count('<tr class="row"') == 6          # (nothink s0, s1, think s0) x 2 items
    assert "Qwen3.5-9B think off s0" in html and "Qwen3.5-9B think off s1" in html
    assert "Qwen3.5-9B think on s0" in html


def test_answer_colour_follows_the_scorer():
    rows = make_rows([(config("think"), [
        rec("img_018_q02", "think", 0, True, [363, 178, 415, 235]),                 # hit
        rec("img_018_q08", "think", 0, True, [0, 0, 50, 50]),                       # false alarm
    ]), (config("nothink"), [
        rec("img_018_q02", "nothink", 0, False, None, finish="length", parsed=False),  # cut off
        rec("img_018_q08", "nothink", 0, False, None, parsed=False),                # parse fail
    ])])
    html = render_viewer(rows, ITEMS, GT, images={})
    assert '<td class="ans ok">found</td>' in html
    assert '<td class="ans bad">found</td>' in html
    assert '<td class="ans bad">cut off</td>' in html
    assert '<td class="ans bad">unreadable</td>' in html


def test_correct_box_and_each_runs_box_in_the_runs_colour():
    rows = two_runs()
    html = render_viewer(rows, ITEMS, GT, images={})
    think_colour = rows[2]["color"]
    assert '<rect class="gt" x="366.0" y="176.0" width="52.0" height="66.0"' in html
    assert f'<rect stroke="{think_colour}" x="10.0" y="20.0" width="100.0" height="200.0"' in html
    assert len({r["color"] for r in rows}) == 3


def test_thinking_is_escaped_and_nothink_rows_show_a_dash():
    html = render_viewer(two_runs(), ITEMS, GT, images={})
    assert "the &lt;b&gt;clock&lt;/b&gt; &amp; more" in html and "<b>clock</b>" not in html
    assert html.count('<td class="think">–</td>') == 4  # 2 nothink rows x 2 items


def test_reason_from_the_answer_json_is_shown_escaped():
    nothink = rec("img_018_q02", "nothink", 0, True, [363, 178, 415, 235])
    nothink["answer_text"] = ('```json\n{"found": true, "bbox_2d": [567, 370, 648, 490], "label": "clock", '
                              '"reason": "A round <white> face & hands under the desk."}\n```')
    native = rec("img_018_q08", "nothink", 0, True, [0, 0, 50, 50])
    native["answer_text"] = '[{"bbox_2d": [0, 0, 78, 104], "label": "ball", "reason": "A blue ball by the door."}]'
    html = render_viewer(make_rows([(config("nothink"), [nothink, native])]), ITEMS, GT, images={})
    assert "A round &lt;white&gt; face &amp; hands under the desk." in html
    assert "A blue ball by the door." in html                  # Qwen's native list form too
    assert '<td class="think">–</td>' not in html


def test_score_table_counts_right_answers_per_row():
    html = render_viewer(two_runs(), ITEMS, GT, images={})
    scores = dict(re.findall(r'<tr><td style="color:[^"]+">([^<]+)</td><td>([^<]+)</td></tr>', html))
    assert scores == {"Qwen3.5-9B think off s0": "2/2", "Qwen3.5-9B think off s1": "2/2",
                      "Qwen3.5-9B think on s0": "0/2"}     # clock box misses, ball is a false alarm


def test_build_viewer_from_run_dirs_embeds_the_image(tmp_path):
    images = tmp_path / "images"
    images.mkdir()
    (images / "img_018.jpg").write_bytes(b"\xff\xd8not-really-a-jpeg")
    (tmp_path / "objects.json").write_text(json.dumps({"schema": "objects/v1", "image_size": [640, 480], "images": {
        "img_018.jpg": [{"object_id": "img_018_clock", "label": "clock", "bbox_px": [366, 176, 418, 242]}]}}),
        encoding="utf-8")
    (tmp_path / "manifest.jsonl").write_text("".join(json.dumps(i) + "\n" for i in ITEMS.values()), encoding="utf-8")
    run_dirs = []
    for mode, recs in (("nothink", [rec("img_018_q02", "nothink", 0, True, [363, 178, 415, 235])]),
                       ("think", [rec("img_018_q02", "think", 0, True, [363, 178, 415, 235], thinking="hm")])):
        run = tmp_path / mode
        run.mkdir()
        (run / "config.json").write_text(json.dumps(config(mode)), encoding="utf-8")
        (run / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs) + '{"item_id": "x',
                                           encoding="utf-8")
        run_dirs.append(str(run))
    out = build_viewer(run_dirs, out=str(tmp_path / "v.html"), objects_path=str(tmp_path / "objects.json"),
                       manifest_path=str(tmp_path / "manifest.jsonl"), images_dir=str(images))
    html = Path(out).read_text(encoding="utf-8")
    assert "data:image/jpeg;base64,/9hu" in html          # embedded, so the file works on its own
    assert html.count('<tr class="row"') == 2            # the broken last lines are skipped


# --- bag point runs (A and B side by side, one file per bag) ---------------------------------------

from run_viewer import build_bag_viewers, render_bag_viewer  # noqa: E402


def bag_frame(frame_id, t_ns, bag="drive_test_video_06"):
    return {"frame_id": frame_id, "bag": bag, "t_ns": t_ns, "t_rel_s": t_ns / 1e9, "image": f"{frame_id}.jpg"}


def point_rec(frame_id, category, found=True, point=(100, 200), bbox=None, avoid=(), parsed=True):
    instr = {"target_go": "Go to the bag.", "target_where": "Where should I move to get to the bag?",
             "avoid": "Go to the bag, but keep as far as possible from the red <box> & co."}[category]
    return {"item_id": f"{frame_id}_{category}", "image": f"{frame_id}.jpg", "category": category, "seed": 0,
            "instruction": instr, "parsed": ({"found": found} if parsed else None),
            "point_px": list(point) if (parsed and found) else None, "bbox_px": list(bbox) if bbox else None,
            "avoid_px": [{"label": "red box", "point_px": list(p), "bbox_px": None} for p in avoid]}


def by_item(recs):
    return {r["item_id"]: r for r in recs}


def test_bag_viewer_one_section_per_keyframe_in_time_order():
    frames = [bag_frame("v06_kf001", 2_000_000_000), bag_frame("v06_kf000", 1_000_000_000),
              bag_frame("v06_kf002", 3_000_000_000)]                     # kf002 has no answers: no section
    a = by_item([point_rec("v06_kf000", "target_go"), point_rec("v06_kf001", "target_go")])
    html = render_bag_viewer("drive_test_video_06", frames, a, {}, {}, {}, images={})
    assert html.count('<div class="kf"') == 2 and "v06_kf002" not in html
    assert html.index("v06_kf000") < html.index("v06_kf001")


def test_bag_viewer_draws_points_box_and_avoid():
    a = by_item([point_rec("v06_kf000", "avoid", point=(100, 200), bbox=(50, 150, 150, 250), avoid=[(300, 310)])])
    b = by_item([point_rec("v06_kf000", "avoid", point=(120, 260), avoid=[(305, 315)])])
    html = render_bag_viewer("drive_test_video_06", [bag_frame("v06_kf000", 0)], a, b, {}, {}, images={})
    assert '<circle class="a" cx="100.0" cy="200.0"' in html
    assert '<rect class="a" x="50.0" y="150.0" width="100.0" height="100.0"' in html
    assert '<circle class="b" cx="120.0" cy="260.0"' in html
    assert '<circle class="avoid-a" cx="300.0" cy="310.0"' in html and '<circle class="avoid-b" cx="305.0" cy="315.0"' in html


def test_bag_viewer_shows_instruction_found_stop_and_no_depth():
    a = by_item([point_rec("v06_kf000", "avoid"), point_rec("v06_kf000", "target_go", found=False)])
    b = by_item([point_rec("v06_kf000", "avoid"), point_rec("v06_kf000", "target_go", parsed=False)])
    la = {"v06_kf000_avoid": {"found": True, "no_depth": False, "stop_base": [1.684, -0.141, 0.1]}}
    lb = {"v06_kf000_avoid": {"found": True, "no_depth": True, "stop_base": None}}
    html = render_bag_viewer("drive_test_video_06", [bag_frame("v06_kf000", 0)], a, b, la, lb, images={})
    assert "keep as far as possible from the red &lt;box&gt; &amp; co." in html
    assert "stop (1.68, -0.14) m" in html
    assert ">no depth<" in html
    assert ">not found<" in html and ">unreadable<" in html
    assert html.index("<b>target_go</b>") < html.index("<b>avoid</b>")   # fixed instruction order in a keyframe


def test_build_bag_viewers_writes_one_file_per_bag(tmp_path):
    images = tmp_path / "images"
    images.mkdir()
    frames = [bag_frame("v06_kf000", 0), bag_frame("d07_kf000", 5, bag="drive_test_drive_07")]
    for f in frames:
        (images / f["image"]).write_bytes(b"\xff\xd8not-really-a-jpeg")
    (tmp_path / "frames.jsonl").write_text("".join(json.dumps(f) + "\n" for f in frames), encoding="utf-8")
    runs = {}
    for m in ("A", "B"):
        d = tmp_path / f"run_{m}"
        d.mkdir()
        recs = [point_rec(f["frame_id"], "target_go") for f in frames]
        (d / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs), encoding="utf-8")
        runs[m] = d
    (runs["A"] / "located.jsonl").write_text(json.dumps(
        {"item_id": "v06_kf000_target_go", "found": True, "no_depth": False, "stop_base": [1.0, 0.5, 0.4]}) + "\n",
        encoding="utf-8")
    out = build_bag_viewers(str(runs["A"]), str(runs["B"]), frames_path=str(tmp_path / "frames.jsonl"),
                            images_dir=str(images), out_dir=str(tmp_path / "viewer"))
    assert sorted(p.name for p in out) == ["drive_test_drive_07.html", "drive_test_video_06.html"]
    html = (tmp_path / "viewer" / "drive_test_video_06.html").read_text(encoding="utf-8")
    assert "data:image/jpeg;base64,/9hu" in html and "d07_kf000" not in html
    assert "stop (1.00, 0.50) m" in html

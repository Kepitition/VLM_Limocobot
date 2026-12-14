"""Tests for vlm.run_grounding's pure helpers (no torch: runs in host pytest)."""
import json
from pathlib import Path

import pytest

from vlm.coords import MODES
from vlm.run_grounding import (
    RECORD_KEYS, ResumeError, build_record, check_resume, ensure_trailing_newline, load_done,
    render_prompt, select_gen,
)

REPO = Path(__file__).resolve().parents[1]

ITEM = {"item_id": "img_018_s01", "image": "img_018.jpg", "instruction": "Go to the black bag on the floor.",
        "category": "appearance", "target_object_id": "img_018_bag"}
META = {"run_id": "qwen3.5-9b_think_20261119_120000", "model": "qwen3.5-9b", "mode": "think",
        "prompt_version": "grounding_v1"}


def fake_gen(raw_text, finish_reason="stop", model_image_wh=(640, 480)):
    return {"raw_text": raw_text, "n_input_tokens": 400, "n_output_tokens": 50, "finish_reason": finish_reason,
            "latency_s": 1.25, "model_image_wh": list(model_image_wh)}


def write_lines(path, text):
    path.write_text(text, encoding="utf-8", newline="")


# --- load_done --------------------------------------------------------------------------------

def test_load_done_ignores_broken_last_line(tmp_path):
    p = tmp_path / "results.jsonl"
    write_lines(p, '{"item_id": "a", "seed": 0}\n{"item_id": "a", "seed": 1}\n{"item_id": "x')
    assert load_done(str(p)) == {("a", 0), ("a", 1)}


def test_load_done_missing_file(tmp_path):
    assert load_done(str(tmp_path / "nope.jsonl")) == set()


# --- build_record -----------------------------------------------------------------------------

def test_record_from_generation():
    rec = build_record(ITEM, 0, fake_gen('<think>t</think>{"found": true, "bbox_2d": [0, 0, 500, 500]}'),
                       "norm1000", (640, 480), META)
    assert rec["bbox_px"] == [0, 0, 320, 240]
    assert rec["thinking_text"] == "t"
    assert rec["answer_text"] == '{"found": true, "bbox_2d": [0, 0, 500, 500]}'
    assert rec["parse_error"] is None
    assert rec["parsed"] == {"found": True, "bbox": [0.0, 0.0, 500.0, 500.0], "label": None, "n_boxes": 1}


def test_record_truncated_no_json():
    rec = build_record(ITEM, 0, fake_gen("</think>\n\nThe bag is at", finish_reason="length"),
                       "norm1000", (640, 480), META)
    assert rec["parsed"] is None
    assert rec["parse_error"]
    assert rec["bbox_px"] is None
    assert rec["finish_reason"] == "length"


def test_record_think_cut_off_while_thinking():
    # Thinking on: the template opened <think> in the prompt, so a cut-off output has no tag at all.
    # The draft JSON inside the thinking must not be taken as the answer.
    raw = 'The bag is on the left, so maybe {"found": true, "bbox_2d": [1, 2, 3, 4]} but let me check the'
    rec = build_record(ITEM, 0, fake_gen(raw, finish_reason="length"), "norm1000", (640, 480), META)
    assert rec["thinking_text"] == raw
    assert rec["answer_text"] == ""
    assert rec["parsed"] is None
    assert rec["parse_error"]


def test_record_nothink_answer_without_tags_is_answer():
    meta = dict(META, mode="nothink")
    rec = build_record(ITEM, 1, fake_gen('{"found": false, "bbox_2d": null}'), "norm1000", (640, 480), meta)
    assert rec["thinking_text"] == ""
    assert rec["parsed"]["found"] is False
    assert rec["bbox_px"] is None


def test_record_native_empty_list_is_not_found():
    rec = build_record(ITEM, 0, fake_gen("</think>\n\n[]"), "norm1000", (640, 480), META)
    assert rec["parsed"] == {"found": False, "bbox": None, "label": None, "n_boxes": 0}
    assert rec["bbox_px"] is None


def test_record_model_px_uses_model_image_wh():
    rec = build_record(ITEM, 0, fake_gen('</think>{"found": true, "bbox_2d": [0, 0, 320, 224]}',
                                         model_image_wh=(320, 224)), "model_px", (640, 480), META)
    assert rec["bbox_px"] == [0, 0, 640, 480]


def test_record_has_exactly_the_plan_schema():
    rec = build_record(ITEM, 2, fake_gen('</think>{"found": true, "bbox_2d": [0, 0, 10, 10]}'),
                       "norm1000", (640, 480), META)
    assert set(rec) == set(RECORD_KEYS) == {
        "run_id", "item_id", "image", "instruction", "category", "model", "mode", "seed", "prompt_version",
        "raw_text", "thinking_text", "answer_text", "parsed", "parse_error", "bbox_px", "finish_reason",
        "n_input_tokens", "n_output_tokens", "latency_s", "model_image_wh", "image_wh", "timestamp"}
    assert rec["seed"] == 2 and rec["image_wh"] == [640, 480] and rec["category"] == "appearance"
    json.dumps(rec)  # one JSON line


# --- resume -----------------------------------------------------------------------------------

def test_ensure_trailing_newline_after_broken_line(tmp_path):
    p = tmp_path / "results.jsonl"
    write_lines(p, '{"item_id": "a", "seed": 0}\n{"item_id": "b", "se')
    ensure_trailing_newline(str(p))
    with open(p, "a", encoding="utf-8") as f:
        f.write('{"item_id": "b", "seed": 0}\n')
    assert load_done(str(p)) == {("a", 0), ("b", 0)}


def test_ensure_trailing_newline_leaves_clean_file_alone(tmp_path):
    p = tmp_path / "results.jsonl"
    write_lines(p, '{"item_id": "a", "seed": 0}\n')
    ensure_trailing_newline(str(p))
    assert p.read_text(encoding="utf-8") == '{"item_id": "a", "seed": 0}\n'
    ensure_trailing_newline(str(tmp_path / "missing.jsonl"))  # no file yet: nothing to do


def test_check_resume_refuses_a_different_prompt():
    cfg = {"model_key": "qwen3.5-9b", "mode": "nothink", "prompt_sha256": "a" * 64, "manifest_sha256": "b" * 64}
    check_resume(cfg, "qwen3.5-9b", "nothink", "a" * 64, "b" * 64)  # same: fine
    with pytest.raises(ResumeError):
        check_resume(cfg, "qwen3.5-9b", "nothink", "c" * 64, "b" * 64)
    with pytest.raises(ResumeError):
        check_resume(cfg, "qwen3.5-9b", "think", "a" * 64, "b" * 64)


# --- prompt and settings ----------------------------------------------------------------------

def test_render_prompt_fills_instruction_and_keeps_json_braces():
    out = render_prompt('Instruction: {instruction}\nAnswer {"found": true}', "Go to the clock.")
    assert out == 'Instruction: Go to the clock.\nAnswer {"found": true}'


def test_render_prompt_needs_placeholder():
    with pytest.raises(ValueError):
        render_prompt("no placeholder here", "Go to the clock.")


def test_select_gen_refuses_think_for_model_without_thinking():
    entry = {"supports_think": False, "gen": {"nothink": {"max_new_tokens": 2048}}}
    assert select_gen(entry, "nothink") == {"max_new_tokens": 2048}
    with pytest.raises(ValueError):
        select_gen(entry, "think")


def test_models_json_follows_the_global_constraints():
    models = json.loads((REPO / "configs" / "models.json").read_text(encoding="utf-8"))
    assert {"qwen3.5-9b", "qwen3-vl-8b", "qwen3.8-27b"} <= set(models)
    for key, entry in models.items():
        assert entry["coord_mode"] in MODES, key
        assert entry["gen"]["nothink"]["max_new_tokens"] == 2048, key
        assert ("think" in entry["gen"]) == entry["supports_think"], key
        if entry["supports_think"]:
            assert entry["gen"]["think"]["max_new_tokens"] == 32768, key
    assert models["qwen3-vl-8b"]["supports_think"] is False


@pytest.mark.parametrize("name", ["grounding_v1.txt", "grounding_v2.txt", "grounding_v2_explain.txt"])
def test_prompt_has_one_instruction_slot_and_asks_for_bbox_2d_and_found(name):
    text = (REPO / "prompts" / name).read_text(encoding="utf-8")
    rendered = render_prompt(text, "Draw a bounding box around the clock.")
    assert "Draw a bounding box around the clock." in rendered and "{instruction}" not in rendered
    assert '"bbox_2d"' in rendered and '"found"' in rendered


def test_prompt_v2_keeps_v1_rule_and_reply_format_and_drops_the_robot_framing():
    v1 = (REPO / "prompts" / "grounding_v1.txt").read_text(encoding="utf-8")
    v2 = (REPO / "prompts" / "grounding_v2.txt").read_text(encoding="utf-8")
    rule_and_format = v1[v1.index('Only answer "found"'):]
    assert v2.endswith(rule_and_format)
    for phrase in ("robot", "was given this instruction", "go to"):
        assert phrase not in v2.lower()


# --- V6: point answer format ------------------------------------------------------------------

BAG_ITEM = {"item_id": "v06_kf010_avoid", "image": "v06_kf010.jpg", "category": "avoid",
            "instruction": "Go to the bag, but keep as far as possible from the red box.",
            "target_object_id": "v06_kf010_bag"}
POINT_META = dict(META, mode="nothink", prompt_version="point_object_v1", answer_format="point")
PILOT_KEYS = {"run_id", "item_id", "image", "instruction", "category", "model", "mode", "seed", "prompt_version",
              "raw_text", "thinking_text", "answer_text", "parsed", "parse_error", "bbox_px", "finish_reason",
              "n_input_tokens", "n_output_tokens", "latency_s", "model_image_wh", "image_wh", "timestamp"}


def test_build_record_point_format():
    raw = ('{"found": true, "point_2d": [500, 500], "bbox_2d": [250, 500, 750, 1000], "label": "bag", '
           '"avoid": [{"label": "red box", "point_2d": [100, 900], "bbox_2d": [0, 800, 200, 1000]}]}')
    rec = build_record(BAG_ITEM, 0, fake_gen(raw), "norm1000", (640, 480), POINT_META)
    assert rec["point_px"] == [320, 240]
    assert rec["bbox_px"] == [160, 240, 480, 480]
    assert rec["avoid_px"] == [{"label": "red box", "point_px": [64, 432], "bbox_px": [0, 384, 128, 480]}]
    assert set(rec) == PILOT_KEYS | {"point_px", "avoid_px"}
    json.dumps(rec)


def test_build_record_point_not_found_and_unparsed():
    rec = build_record(BAG_ITEM, 0, fake_gen('{"found": false, "point_2d": null, "avoid": []}'),
                       "norm1000", (640, 480), POINT_META)
    assert rec["parsed"]["found"] is False and rec["point_px"] is None and rec["bbox_px"] is None
    assert rec["avoid_px"] == []
    bad = build_record(BAG_ITEM, 0, fake_gen("I see a bag."), "norm1000", (640, 480), POINT_META)
    assert bad["parsed"] is None and bad["parse_error"] and bad["point_px"] is None and bad["avoid_px"] == []


def test_box_format_unchanged():
    meta = {k: v for k, v in META.items() if k != "answer_format"}
    rec = build_record(ITEM, 0, fake_gen('</think>{"found": true, "bbox_2d": [0, 0, 500, 500]}'),
                       "norm1000", (640, 480), meta)
    assert set(rec) == PILOT_KEYS
    assert rec["bbox_px"] == [0, 0, 320, 240]


def test_check_resume_refuses_a_different_answer_format():
    cfg = {"model_key": "qwen3.5-9b", "mode": "nothink", "prompt_sha256": "a" * 64, "manifest_sha256": "b" * 64}
    check_resume(cfg, "qwen3.5-9b", "nothink", "a" * 64, "b" * 64, answer_format="box")  # old runs are box
    with pytest.raises(ResumeError):
        check_resume(cfg, "qwen3.5-9b", "nothink", "a" * 64, "b" * 64, answer_format="point")


# --- V8: point prompts ------------------------------------------------------------------------

@pytest.mark.parametrize("name", ["point_object_v1.txt", "point_floor_v1.txt"])
def test_point_prompt_has_one_instruction_slot_and_asks_for_point_found_and_avoid(name):
    text = (REPO / "prompts" / name).read_text(encoding="utf-8")
    assert text.count("{instruction}") == 1
    rendered = render_prompt(text, "Go to the bag, but keep as far as possible from the red box.")
    assert "keep as far as possible from the red box" in rendered
    for key in ('"point_2d"', '"found"', '"avoid"'):
        assert key in rendered, (name, key)
    # Both reply forms must be valid point answers for the parser once the placeholders are filled in.
    lines = [l for l in rendered.splitlines() if l.startswith("- if ")]
    assert len(lines) == 2


def test_point_floor_prompt_asks_for_a_floor_point_and_object_prompt_for_a_box():
    a = (REPO / "prompts" / "point_object_v1.txt").read_text(encoding="utf-8")
    b = (REPO / "prompts" / "point_floor_v1.txt").read_text(encoding="utf-8")
    assert '"bbox_2d"' in a and "floor" in b.lower()


# --- exploratory jobs: extra prompt fields, supervisor and path records --------------------------

def test_render_prompt_fills_extra_fields_and_refuses_unfilled_ones():
    t = 'Goal: {instruction}\nMotion: {motion}\nReply {"action": "go_to"}'
    assert render_prompt(t, "Go to the bag.", {"motion": "turned 32° left"}) == \
        'Goal: Go to the bag.\nMotion: turned 32° left\nReply {"action": "go_to"}'
    with pytest.raises(ValueError):
        render_prompt(t, "Go to the bag.")                       # {motion} left unfilled


SUP_META = dict(META, mode="nothink", prompt_version="supervisor_v1", answer_format="supervisor")
PATH_META = dict(META, mode="nothink", prompt_version="path_avoid_v1", answer_format="path")


def test_build_record_supervisor_format():
    raw = '{"action": "go_to", "found": true, "point_2d": [500, 500], "bbox_2d": [250, 500, 750, 1000], "label": "bag"}'
    rec = build_record(BAG_ITEM, 0, fake_gen(raw), "norm1000", (640, 480), SUP_META)
    assert rec["action"] == "go_to" and rec["point_px"] == [320, 240] and rec["bbox_px"] == [160, 240, 480, 480]
    assert set(rec) == PILOT_KEYS | {"point_px", "avoid_px", "action"}
    bad = build_record(BAG_ITEM, 0, fake_gen("turning"), "norm1000", (640, 480), SUP_META)
    assert bad["action"] is None and bad["parsed"] is None and bad["point_px"] is None


def test_build_record_path_format():
    raw = ('{"found": true, "path_2d": [[500, 1000], [250, 750], [500, 500]], "label": "bag", '
           '"avoid": [{"label": "red box", "point_2d": [400, 700], "bbox_2d": null}]}')
    rec = build_record(BAG_ITEM, 0, fake_gen(raw), "norm1000", (640, 480), PATH_META)
    assert rec["path_px"] == [[320, 480], [160, 360], [320, 240]]
    assert rec["point_px"] == [320, 240]                            # the stop point = the last path point
    assert rec["avoid_px"] == [{"label": "red box", "point_px": [256, 336], "bbox_px": None}]
    assert set(rec) == PILOT_KEYS | {"point_px", "avoid_px", "path_px"}
    nf = build_record(BAG_ITEM, 0, fake_gen('{"found": false, "path_2d": null, "avoid": []}'), "norm1000",
                      (640, 480), PATH_META)
    assert nf["path_px"] is None and nf["point_px"] is None


@pytest.mark.parametrize("name,fields", [("supervisor_v1.txt", {}), ("supervisor_motion_v1.txt", {"motion": "x"}),
                                         ("path_avoid_v1.txt", {})])
def test_exploratory_prompts_render_and_ask_for_their_answer_format(name, fields):
    text = (REPO / "prompts" / name).read_text(encoding="utf-8")
    rendered = render_prompt(text, "Go to the bag.", fields)
    if name.startswith("supervisor"):
        for word in ('"action"', "turn_search", "go_to", "arrived_turn", '"point_2d"', '"bbox_2d"'):
            assert word in rendered, word
    else:
        for word in ('"path_2d"', '"avoid"', '"found"'):
            assert word in rendered, word


def test_go_to_object_prompt_is_generic_and_has_no_avoid_part():
    text = (REPO / "prompts" / "go_to_object_v1.txt").read_text(encoding="utf-8")
    rendered = render_prompt(text, "Go to the chair.")
    assert "Go to the chair." in rendered and '"point_2d"' in rendered and '"bbox_2d"' in rendered
    assert "avoid" not in rendered.lower() and "bag" not in rendered.lower()


@pytest.mark.parametrize("name", ["go_to_object_search_v1.txt", "go_to_object_search_v2.txt",
                                  "go_to_object_search_v3.txt"])
def test_go_to_object_search_prompt_is_generic_strict_and_has_no_avoid_part(name):
    text = (REPO / "prompts" / name).read_text(encoding="utf-8")
    rendered = render_prompt(text, "Go to the water bottle.")
    assert "Go to the water bottle." in rendered and '"point_2d"' in rendered and '"found"' in rendered
    assert "avoid" not in rendered.lower() and "bag" not in rendered.lower()
    assert "not sure" in rendered and "turn" in rendered          # unsure -> not found -> the robot turns


def test_go_to_object_search_v4_is_prompt_b_without_avoid_and_without_a_box():
    v4 = (REPO / "prompts" / "go_to_object_search_v4.txt").read_text(encoding="utf-8")
    b = (REPO / "prompts" / "point_floor_v1.txt").read_text(encoding="utf-8")
    rendered = render_prompt(v4, "Go to the water bottle.")
    assert '"point_2d"' in rendered and '"found"' in rendered and "floor" in rendered
    assert "bbox_2d" not in rendered and "avoid" not in rendered.lower() and "bag" not in rendered.lower()
    assert b.split("\n\n")[1] == v4.split("\n\n")[1]          # B's task paragraph, word for word


# --- master prompts (action_v3) -----------------------------------------------------------------------

from vlm.run_grounding import prompt_fields_for  # noqa: E402

ACTIONS = {"circle": ["circle", "go around"], "star": ["star"], "snake": ["snake", "zigzag"]}
MASTER_META = dict(META, mode="nothink", prompt_version="master_action_v1", answer_format="master", actions=ACTIONS)


def test_prompt_fields_fill_actions_only_when_the_template_asks():
    item = {"prompt_fields": {"phase": "arrived"}}
    assert prompt_fields_for(item, "{instruction} {actions} {phase}", ACTIONS) == {
        "phase": "arrived", "actions": '"circle", "star", "snake"'}
    assert prompt_fields_for({}, "{instruction}", ACTIONS) == {}


def test_build_record_master_approach():
    item = dict(BAG_ITEM, prompt_fields={"phase": "approach"})
    raw = '{"found": true, "point_2d": [500, 500], "label": "bag", "on_arrival": "Go around"}'
    rec = build_record(item, 0, fake_gen(raw), "norm1000", (640, 480), MASTER_META)
    assert rec["robot_action"] == "circle" and rec["arrival_raw"] == "Go around" and rec["point_kind"] == "floor"
    assert rec["point_px"] == [320, 240]
    assert set(rec) == PILOT_KEYS | {"point_px", "avoid_px", "arrival_raw", "robot_action", "point_kind"}


def test_build_record_master_arrived_and_unparsed():
    item = dict(BAG_ITEM, prompt_fields={"phase": "arrived"})
    rec = build_record(item, 0, fake_gen('{"action": "dance", "found": true, "point_2d": [500, 500], "label": "bag"}'),
                       "norm1000", (640, 480), MASTER_META)
    assert rec["point_kind"] == "object" and rec["robot_action"] == "unsupported"
    bad = build_record(item, 0, fake_gen("hmm"), "norm1000", (640, 480), MASTER_META)
    assert bad["robot_action"] is None and bad["parsed"] is None


@pytest.mark.parametrize("name,slots", [("master_action_v1.txt", {"actions"}), ("master_action_open_v1.txt", set()),
                                        ("master_action_phase_v1.txt", {"actions", "phase"})])
def test_master_prompts(name, slots):
    text = (REPO / "prompts" / name).read_text(encoding="utf-8")
    for slot in ("actions", "phase"):
        assert (("{" + slot + "}") in text) == (slot in slots), (name, slot)
    low = text.lower()
    assert "on_arrival" in low and '"point_2d"' in text and '"found"' in text
    for action in ("circle", "star", "snake"):                     # actions come from configs/actions.json only
        assert action not in low, (name, action)
    if "phase" in slots:
        assert '"approach"' in text and '"arrived"' in text and '"action"' in text


def test_prompt_fields_fill_the_alias_slot():
    from vlm.run_grounding import prompt_fields_for as pf
    assert pf({}, "{instruction} {actions_aliases}", ACTIONS) == {
        "actions_aliases": '"circle" (also: go around); "star"; "snake" (also: zigzag)'}


def test_build_record_master_point_on_object_option():
    meta = dict(MASTER_META, point_on="object")
    item = dict(BAG_ITEM, prompt_fields={"phase": "approach"})
    rec = build_record(item, 0, fake_gen('{"found": true, "point_2d": [500, 500], "label": "box", "on_arrival": "none"}'),
                       "norm1000", (640, 480), meta)
    assert rec["point_kind"] == "object"


@pytest.mark.parametrize("name,slots", [("master_action_strict_v1.txt", {"actions"}),
                                        ("master_action_object_v1.txt", {"actions"}),
                                        ("master_action_aliases_v1.txt", {"actions_aliases"}),
                                        ("master_action_phase_strict_v1.txt", {"actions", "phase"})])
def test_master_prompt_variants(name, slots):
    text = (REPO / "prompts" / name).read_text(encoding="utf-8")
    for slot in ("actions", "actions_aliases", "phase"):
        assert (("{" + slot + "}") in text) == (slot in slots), (name, slot)
    low = text.lower()
    assert "on_arrival" in low and '"point_2d"' in text and "bbox_2d" not in text
    for action in ("circle", "star", "snake"):
        assert action not in low, (name, action)
    rendered = render_prompt(text, "Go to the red box.", prompt_fields_for({"prompt_fields": {"phase": "approach"}}, text, ACTIONS) if "phase" in slots else prompt_fields_for({}, text, ACTIONS))
    assert "{" + "actions" not in rendered

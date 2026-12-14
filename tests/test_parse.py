"""Tests for vlm.parse: splitting thinking from the answer, and parsing the answer JSON."""
import pytest

from vlm.parse import ParseError, parse_answer, split_thinking


# --- split_thinking ---------------------------------------------------------------------------

def test_split_thinking_tags():
    text = '<think>\nThe bag is left.\n</think>\n\n{"found": true, "bbox_2d": [1, 2, 3, 4]}'
    assert split_thinking(text) == ("The bag is left.", '{"found": true, "bbox_2d": [1, 2, 3, 4]}')


def test_split_thinking_closing_only():
    # The chat template already opened <think> in the prompt, so the output has only </think>.
    text = 'Looking at the floor.\n</think>\n\n{"found": false}'
    assert split_thinking(text) == ("Looking at the floor.", '{"found": false}')


def test_split_thinking_none():
    text = '{"found": false}'
    assert split_thinking(text) == ("", '{"found": false}')


def test_split_thinking_unclosed():
    # Cut off by max_new_tokens while still thinking: no answer at all.
    text = "<think>\nFirst I check the left side, then"
    assert split_thinking(text) == ("First I check the left side, then", "")


# --- parse_answer -----------------------------------------------------------------------------

def test_parse_answer_object():
    assert parse_answer('{"found": true, "bbox_2d": [10, 20, 30, 40]}') == {
        "found": True, "bbox": [10.0, 20.0, 30.0, 40.0], "label": None, "n_boxes": 1}


def test_parse_answer_fenced_with_prose():
    answer = ('Sure, here is the bag.\n```json\n{"found": true, "bbox_2d": [100, 200, 300, 400], '
              '"label": "black bag"}\n```\nLet me know if you need more.')
    assert parse_answer(answer) == {
        "found": True, "bbox": [100.0, 200.0, 300.0, 400.0], "label": "black bag", "n_boxes": 1}


def test_parse_answer_prose_without_fence():
    answer = 'The clock is on the wall: {"found": true, "bbox": [5, 6, 7, 8]} (top right).'
    assert parse_answer(answer) == {
        "found": True, "bbox": [5.0, 6.0, 7.0, 8.0], "label": None, "n_boxes": 1}


def test_parse_answer_native_list_single():
    assert parse_answer('[{"bbox_2d": [1, 2, 3, 4], "label": "bag"}]') == {
        "found": True, "bbox": [1.0, 2.0, 3.0, 4.0], "label": "bag", "n_boxes": 1}


def test_parse_answer_native_list_multiple():
    answer = '[{"bbox_2d": [1, 2, 3, 4], "label": "chair"}, {"bbox_2d": [50, 60, 70, 80], "label": "chair"}]'
    assert parse_answer(answer) == {
        "found": True, "bbox": [1.0, 2.0, 3.0, 4.0], "label": "chair", "n_boxes": 2}


def test_parse_answer_native_list_empty():
    assert parse_answer("[]") == {"found": False, "bbox": None, "label": None, "n_boxes": 0}


def test_parse_answer_not_found():
    assert parse_answer('{"found": false, "bbox_2d": null}') == {
        "found": False, "bbox": None, "label": None, "n_boxes": 0}


def test_parse_answer_found_false_wins_over_box():
    # The flag is the model's decision; a stray box next to found=false is not a detection.
    assert parse_answer('{"found": false, "bbox_2d": [1, 2, 3, 4]}')["found"] is False


@pytest.mark.parametrize("answer", [
    "",
    "I cannot see a blue ball in this image.",
    '{"found": tru',                                   # cut-off JSON
    '{"found": true}',                                 # found but no box
    '{"found": true, "bbox_2d": [1, 2, 3]}',           # 3 numbers
    '{"found": true, "bbox_2d": ["a", 2, 3, 4]}',      # not numbers
    '{"answer": "bag"}',                               # neither a box nor a found flag
    '["bag", "clock"]',                                # list of strings
])
def test_parse_answer_garbage_raises(answer):
    with pytest.raises(ParseError):
        parse_answer(answer)


# --- V6: nested boxes and point answers -------------------------------------------------------

from vlm.parse import parse_point_answer  # noqa: E402


def test_parse_answer_nested_box():
    answer = '{"found": true, "bbox_2d": [[897, 265, 999, 492], [10, 20, 30, 40]], "label": "chair"}'
    assert parse_answer(answer) == {
        "found": True, "bbox": [897.0, 265.0, 999.0, 492.0], "label": "chair", "n_boxes": 2}


def test_parse_point_object():
    assert parse_point_answer('{"found": true, "point_2d": [500, 600], "bbox_2d": [400, 500, 600, 700], '
                              '"label": "bag"}') == {
        "found": True, "point": [500.0, 600.0], "bbox": [400.0, 500.0, 600.0, 700.0], "label": "bag",
        "avoid": [], "n_points": 1}


def test_parse_point_nested_list():
    parsed = parse_point_answer('```json\n{"found": true, "point_2d": [[500, 600], [10, 20]]}\n```')
    assert parsed["point"] == [500.0, 600.0] and parsed["n_points"] == 2 and parsed["bbox"] is None


def test_parse_point_native_list():
    parsed = parse_point_answer('[{"point_2d": [321, 654], "label": "black bag"}]')
    assert parsed == {"found": True, "point": [321.0, 654.0], "bbox": None, "label": "black bag",
                      "avoid": [], "n_points": 1}


def test_parse_point_with_avoid():
    parsed = parse_point_answer('{"found": true, "point_2d": [500, 600], "bbox_2d": null, "label": "bag", '
                                '"avoid": [{"label": "red box", "point_2d": [200, 650], "bbox_2d": null}]}')
    assert parsed["avoid"] == [{"label": "red box", "point": [200.0, 650.0], "bbox": None}]


def test_parse_point_not_found_nulls():
    parsed = parse_point_answer('{"found": false, "point_2d": null, "bbox_2d": null, "label": null, "avoid": []}')
    assert parsed == {"found": False, "point": None, "bbox": None, "label": None, "avoid": [], "n_points": 0}


def test_parse_point_not_found_keeps_avoid():
    # The bag can be out of view while the red box is visible.
    parsed = parse_point_answer('{"found": false, "point_2d": null, '
                                '"avoid": [{"label": "red box", "point_2d": [100, 700]}]}')
    assert parsed["found"] is False and parsed["avoid"][0]["point"] == [100.0, 700.0]


def test_parse_point_found_without_point_raises():
    with pytest.raises(ParseError):
        parse_point_answer('{"found": true, "point_2d": null, "bbox_2d": [1, 2, 3, 4]}')


@pytest.mark.parametrize("answer", ['{"found": true, "point_2d": [1, 2, 3]}', "[1, 2]", "no JSON here",
                                    '{"found": true, "point_2d": [1, 2], "avoid": [{"point_2d": [1]}]}'])
def test_parse_point_garbage_raises(answer):
    with pytest.raises(ParseError):
        parse_point_answer(answer)


def test_parse_point_never_takes_an_avoid_entry_as_the_answer():
    # The main object is invalid (found without a point); the red box inside "avoid" must not become the answer.
    with pytest.raises(ParseError):
        parse_point_answer('{"found": true, "point_2d": null, "avoid": [{"label": "red box", "point_2d": [1, 2]}]}')


# --- exploratory jobs: supervisor actions and avoid paths -------------------------------------------

from vlm.parse import parse_path_answer, parse_supervisor_answer  # noqa: E402


def test_parse_supervisor_go_to():
    p = parse_supervisor_answer('```json\n{"action": "go_to", "found": true, "point_2d": [500, 600], '
                                '"bbox_2d": [400, 500, 600, 700], "label": "bag"}\n```')
    assert p["action"] == "go_to" and p["found"] is True
    assert p["point"] == [500.0, 600.0] and p["bbox"] == [400.0, 500.0, 600.0, 700.0]


def test_parse_supervisor_turn_search_ignores_any_point():
    p = parse_supervisor_answer('{"action": "turn_search", "found": false, "point_2d": [1, 2], "bbox_2d": null}')
    assert p["action"] == "turn_search" and p["found"] is False and p["point"] is None


def test_parse_supervisor_arrived_turn_point_optional():
    p = parse_supervisor_answer('{"action": "arrived_turn", "found": true, "point_2d": null, "bbox_2d": null}')
    assert p["action"] == "arrived_turn" and p["found"] is True and p["point"] is None


@pytest.mark.parametrize("answer", ['{"action": "go_to", "found": true, "point_2d": null}',     # go_to needs a point
                                    '{"action": "drive", "point_2d": [1, 2]}',                   # unknown action
                                    '{"found": true, "point_2d": [1, 2]}'])                      # no action
def test_parse_supervisor_invalid_raises(answer):
    with pytest.raises(ParseError):
        parse_supervisor_answer(answer)


def test_parse_path_answer():
    p = parse_path_answer('{"found": true, "path_2d": [[500, 950], [420, 800], [480, 650], [600, 560]], "label": "bag", '
                          '"avoid": [{"label": "red box", "point_2d": [550, 780], "bbox_2d": [500, 740, 600, 820]}]}')
    assert p["found"] is True and len(p["path"]) == 4 and p["path"][0] == [500.0, 950.0]
    assert p["point"] == [600.0, 560.0]                       # the stop point is the path's last point
    assert p["avoid"][0]["point"] == [550.0, 780.0] and p["n_points"] == 4


def test_parse_path_not_found():
    p = parse_path_answer('{"found": false, "path_2d": null, "label": null, "avoid": []}')
    assert p["found"] is False and p["path"] is None and p["point"] is None


@pytest.mark.parametrize("answer", ['{"found": true, "path_2d": [[1, 2]]}',             # one point is no path
                                    '{"found": true, "path_2d": [[1, 2], [3]]}',        # bad point
                                    '{"found": true, "path_2d": null}'])
def test_parse_path_invalid_raises(answer):
    with pytest.raises(ParseError):
        parse_path_answer(answer)


# --- master prompts (action_v3): found + point + on_arrival / action -----------------------------------

from vlm.parse import parse_master_answer  # noqa: E402


def test_parse_master_approach_form():
    p = parse_master_answer('{"found": true, "point_2d": [500, 800], "label": "bag", "on_arrival": "circle"}')
    assert p["found"] is True and p["point"] == [500.0, 800.0] and p["label"] == "bag"
    assert p["arrival_raw"] == "circle" and p["arrival_key"] == "on_arrival" and p["bbox"] is None


def test_parse_master_arrived_form_uses_the_action_key():
    p = parse_master_answer('```json\n{"action": "Star", "found": true, "point_2d": [400, 500], "label": "chair"}\n```')
    assert p["arrival_raw"] == "Star" and p["arrival_key"] == "action" and p["point"] == [400.0, 500.0]


def test_parse_master_not_found_keeps_the_motion():
    p = parse_master_answer('{"found": false, "point_2d": null, "label": null, "on_arrival": "snake"}')
    assert p["found"] is False and p["point"] is None and p["arrival_raw"] == "snake"


def test_parse_master_missing_motion_is_none_raw():
    p = parse_master_answer('{"found": true, "point_2d": [1, 2], "label": "bag"}')
    assert p["arrival_raw"] is None and p["arrival_key"] is None


@pytest.mark.parametrize("answer", ['{"found": true, "point_2d": null, "on_arrival": "circle"}',
                                    '{"found": "yes", "point_2d": [1, 2]}', "no json"])
def test_parse_master_invalid_raises(answer):
    with pytest.raises(ParseError):
        parse_master_answer(answer)

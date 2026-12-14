"""Tests for vlm/actions.py: actions from configs/actions.json, alias mapping, keyword baseline."""
import json

import pytest

from vlm.actions import actions_slot_text, keyword_baseline, load_actions, map_action

ACTIONS = {"circle": ["circle", "go around", "drive around", "orbit"], "star": ["star", "star shape"],
           "snake": ["snake", "zigzag", "zig-zag", "slalom"]}


def test_load_actions_and_slot_text(tmp_path):
    p = tmp_path / "actions.json"
    p.write_text(json.dumps(ACTIONS), encoding="utf-8")
    assert load_actions(str(p)) == ACTIONS
    assert actions_slot_text(ACTIONS) == '"circle", "star", "snake"'


def test_shipped_actions_config_has_the_three_robot_actions():
    from pathlib import Path
    actions = load_actions(str(Path(__file__).resolve().parents[1] / "configs" / "actions.json"))
    assert {"circle", "star", "snake"} <= set(actions)
    for name, aliases in actions.items():
        assert name in [a.lower() for a in aliases], name                  # the name is its own alias


@pytest.mark.parametrize("text,want", [
    ("circle", "circle"), ("CIRCLE", "circle"), ("Star", "star"),
    ("zig-zag", "snake"), ("orbit", "circle"),                              # aliases
    ("drive around the bag in a circle", "circle"),                         # free text (M1-open)
    ("move in a zigzag pattern next to it", "snake"),
    ("none", "none"), ("None", "none"), ("", "none"), (None, "none"), ("no motion", "none"),
    ("unsupported", "unsupported"),
    ("do a little dance", "unsupported"),                                   # a motion not in the list
    ("spin twice", "unsupported"),
])
def test_map_action(text, want):
    assert map_action(text, ACTIONS) == want


def test_map_action_takes_the_earliest_mention():
    assert map_action("snake towards it, then a star", ACTIONS) == "snake"


def test_map_action_needs_whole_words():
    assert map_action("starting position", ACTIONS) == "unsupported"         # "star" inside "starting"


@pytest.mark.parametrize("instruction,want", [
    ("Go to the bag and drive around it.", "circle"),
    ("Go to the chair, then do a zigzag.", "snake"),
    ("Go to the bag.", "none"),
    ("Go to the bag and do a dance.", "none"),                              # keywords can't see "unsupported"
])
def test_keyword_baseline(instruction, want):
    assert keyword_baseline(instruction, ACTIONS) == want


@pytest.mark.parametrize("text", ["stop", "Stop.", "stay", "just stop"])
def test_stopping_is_no_motion(text):
    assert map_action(text, ACTIONS) == "none"


def test_actions_alias_slot_text():
    from vlm.actions import actions_alias_slot_text
    assert actions_alias_slot_text(ACTIONS) == \
        '"circle" (also: go around, drive around, orbit); "star" (also: star shape); "snake" (also: zigzag, zig-zag, slalom)'

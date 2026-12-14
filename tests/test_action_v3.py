"""Tests for tools/action_v3.py: scoring the master-prompt runs (search, action on arrival, arrival point)."""
import pytest

from tools.action_v3 import (
    arrival_points, phase_items, score_actions, score_keyword, score_search, stop_distances,
)

ACTIONS = {"circle": ["circle", "go around"], "star": ["star"], "snake": ["snake", "zigzag"]}


def rec(item_id, found=True, action=None, point=(100, 100), parsed=True):
    return {"item_id": item_id, "parsed": ({"found": found} if parsed else None),
            "point_px": list(point) if (parsed and found) else None, "robot_action": action if parsed else None}


def test_score_search():
    recs = [rec("a"), rec("b", found=False), rec("c"), rec("d", parsed=False)]
    s = score_search(recs, {"a": True, "b": True, "c": False, "d": False})
    assert s == {"n_visible": 2, "found_visible": 1, "n_absent": 2, "false_found": 1, "unreadable": 1}


def test_score_actions_includes_unsupported_and_unreadable():
    recs = [rec("a", action="circle"), rec("b", action="unsupported"), rec("c", action="none"),
            rec("d", action="star"), rec("e", parsed=False)]
    exp = {"a": "circle", "b": "unsupported", "c": "snake", "d": "star", "e": "none"}
    s = score_actions(recs, exp)
    assert s["n"] == 5 and s["correct"] == 3
    assert s["by_expected"]["snake"] == {"n": 1, "correct": 0} and s["by_expected"]["unsupported"] == {"n": 1, "correct": 1}
    assert s["confusion"]["snake"] == {"none": 1} and s["confusion"]["none"] == {"unreadable": 1}


def test_score_keyword_baseline():
    items = [{"item_id": "a", "instruction": "Go to the bag and go around it."},
             {"item_id": "b", "instruction": "Go to the bag and dance."}]
    s = score_keyword(items, {"a": "circle", "b": "unsupported"}, ACTIONS)
    assert s["n"] == 2 and s["correct"] == 1                       # keywords can't say "unsupported"


def test_stop_distances_pairs_the_same_item():
    la = {"a": {"stop_base": [1.0, 0.0, 0.0]}, "b": {"stop_base": [2.0, 0.0, 0.0]}, "c": {"stop_base": None}}
    lb = {"a": {"stop_base": [1.0, 0.3, 0.0]}, "b": {"stop_base": [2.0, 0.0, 0.0]}, "c": {"stop_base": [1, 1, 0]}}
    s = stop_distances(la, lb)
    assert s["n"] == 2 and s["median_m"] == pytest.approx(0.15) and s["max_m"] == pytest.approx(0.3)


def test_arrival_points_inside_box_and_depth():
    recs = {"a": rec("a", point=(50, 50)), "b": rec("b", point=(500, 50)), "c": rec("c", found=False)}
    locs = {"a": {"no_depth": False, "depth_m": 0.6}, "b": {"no_depth": True, "depth_m": None}, "c": {}}
    boxes = {"a": [0, 0, 100, 100], "b": [0, 0, 100, 100], "c": [0, 0, 100, 100]}
    s = arrival_points(recs, locs, boxes, ["a", "b", "c"])
    assert s == {"n_arrived": 3, "found": 2, "inside_box": 1, "with_depth": 1}


def test_phase_items_adds_the_phase_from_the_labels():
    items = [{"item_id": "f1_x", "image": "f1.jpg"}, {"item_id": "f2_x", "image": "f2.jpg"}]
    out = phase_items(items, {"f1": {"phase": "approach"}, "f2": {"phase": "arrived"}})
    assert [i["prompt_fields"] for i in out] == [{"phase": "approach"}, {"phase": "arrived"}]
    assert "prompt_fields" not in items[0]                           # the input list is not changed


def test_pick_best_by_action_accuracy_then_search():
    from tools.action_v3 import pick_best
    scores = {"A": {"action": {"correct": 50, "n": 60}, "search": {"found_visible": 30, "false_found": 0}},
              "B": {"action": {"correct": 55, "n": 60}, "search": {"found_visible": 20, "false_found": 5}},
              "C": {"action": {"correct": 55, "n": 60}, "search": {"found_visible": 25, "false_found": 1}}}
    assert pick_best(scores) == "C"


def test_half_items_keep_every_second_keyframe():
    from tools.action_v3 import half_items
    items = [{"item_id": f"a02_kf{k:03d}_x", "image": f"a02_kf{k:03d}.jpg"} for k in range(5)]
    assert [i["image"] for i in half_items(items)] == ["a02_kf000.jpg", "a02_kf002.jpg", "a02_kf004.jpg"]


def test_prompts_html_lists_every_prompt_its_text_scores_and_links(tmp_path):
    from tools.action_v3 import prompts_html
    score = {"keyword_baseline": {"correct": 496, "n": 558, "by_expected": {}},
             "runs": {"M1": {"action": {"correct": 507, "n": 558, "by_expected": {"circle": {"correct": 123, "n": 124}}},
                             "search": {"found_visible": 334, "n_visible": 342, "false_found": 10, "n_absent": 216},
                             "no_depth": 1},
                      "M2": {"action": {"correct": 456, "n": 558, "by_expected": {"circle": {"correct": 84, "n": 124}}},
                             "search": {"found_visible": 331, "n_visible": 342, "false_found": 0, "n_absent": 216},
                             "no_depth": 0, "arrival_points": {"n_arrived": 99, "inside_box": 99, "with_depth": 99}}}}
    html = prompts_html(score, ACTIONS)
    assert "507/558" in html and "496/558" in html and "0/216" in html and "99/99" in html
    assert "master_action_v1.txt" in html and "master_action_phase_v1.txt" in html
    assert '&quot;circle&quot;, &quot;star&quot;, &quot;snake&quot;' in html        # {actions} filled in, escaped
    assert 'href="M1.html"' in html and 'href="M2.mp4"' in html
    assert "difference from m1" in html.lower()

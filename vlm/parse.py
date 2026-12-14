"""Split a model's raw output into thinking and answer, and parse the answer's box JSON.

Pure Python (no torch), so it runs in host pytest.
"""
from __future__ import annotations

import json
import re

THINK_OPEN = "<think>"
THINK_CLOSE = "</think>"
BOX_KEYS = ("bbox_2d", "bbox")

_FENCE = re.compile(r"```(?:json|JSON)?\s*\n?(.*?)```", re.DOTALL)


class ParseError(ValueError):
    """The answer holds no usable box/not-found JSON."""


def split_thinking(text: str) -> tuple[str, str]:
    """Return (thinking, answer), both stripped.

    - "<think>t</think>a" -> ("t", "a")
    - "t</think>a" (the chat template opened <think> in the prompt) -> ("t", "a")
    - no tags -> ("", text)
    - "<think>t" with no closing tag (cut off while thinking) -> ("t", "")
    """
    close = text.find(THINK_CLOSE)
    if close >= 0:
        thinking = text[:close]
        open_ = thinking.find(THINK_OPEN)
        if open_ >= 0:
            thinking = thinking[open_ + len(THINK_OPEN):]
        return thinking.strip(), text[close + len(THINK_CLOSE):].strip()
    open_ = text.find(THINK_OPEN)
    if open_ >= 0:
        return text[open_ + len(THINK_OPEN):].strip(), ""
    return "", text.strip()


def _json_candidates(answer: str):
    """Yield decoded JSON values: fenced blocks first, then the whole text, then each top-level
    object/list found in the prose. A value nested inside a decoded one (e.g. an "avoid" entry) is
    never yielded on its own, so it can't be mistaken for the answer."""
    for block in _FENCE.findall(answer):
        try:
            yield json.loads(block.strip())
        except json.JSONDecodeError:
            pass
    stripped = answer.strip()
    try:
        yield json.loads(stripped)
    except json.JSONDecodeError:
        pass
    decoder = json.JSONDecoder()
    i = 0
    while i < len(stripped):
        if stripped[i] in "{[":
            try:
                value, end = decoder.raw_decode(stripped, i)
            except json.JSONDecodeError:
                i += 1
                continue
            yield value
            i = end                                   # skip past it: don't descend into its contents
            continue
        i += 1


def _numbers(value, n: int, what: str) -> list[float]:
    if (not isinstance(value, list) or len(value) != n
            or not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in value)):
        raise ParseError(f"{what} must be {n} numbers, got {value!r}")
    return [float(v) for v in value]


def _first(value, n: int, what: str) -> tuple[list[float], int]:
    """One [n numbers], or a list of them ([[...], ...]): returns the first and how many there are."""
    if isinstance(value, list) and value and all(isinstance(v, list) for v in value):
        return _numbers(value[0], n, what), len(value)
    return _numbers(value, n, what), 1


def _box(value) -> list[float]:
    return _numbers(value, 4, "box")


def _box_of(obj: dict):
    for key in BOX_KEYS:
        if obj.get(key) is not None:
            return obj[key]
    return None


def _label(obj: dict):
    label = obj.get("label")
    return label if isinstance(label, str) else None


def _not_found() -> dict:
    return {"found": False, "bbox": None, "label": None, "n_boxes": 0}


def _from_value(value) -> dict:
    if isinstance(value, dict):
        raw_box = _box_of(value)
        found = value.get("found")
        if found is not None and not isinstance(found, bool):
            raise ParseError(f"'found' must be true or false, got {found!r}")
        if found is False:
            return _not_found()
        if raw_box is None:
            raise ParseError("no box and no found=false")
        bbox, n_boxes = _first(raw_box, 4, "box")     # [[x1, y1, x2, y2], ...]: the first box is used
        return {"found": True, "bbox": bbox, "label": _label(value), "n_boxes": n_boxes}

    if isinstance(value, list):
        if not value:
            return _not_found()                       # Qwen's native "nothing found"
        if all(isinstance(v, dict) for v in value):
            boxes = [v for v in value if _box_of(v) is not None]
            if boxes:                                 # native list: first box is the answer
                first = boxes[0]
                return {"found": True, "bbox": _first(_box_of(first), 4, "box")[0], "label": _label(first),
                        "n_boxes": len(boxes)}
            if all(v.get("found") is False for v in value):
                return _not_found()
        raise ParseError(f"list is not a list of boxes: {value!r:.200}")

    raise ParseError(f"expected a JSON object or list, got {type(value).__name__}")


def _parse_with(answer: str, from_value) -> dict:
    last_error: ParseError | None = None
    for value in _json_candidates(answer):
        try:
            return from_value(value)
        except ParseError as e:
            last_error = e
    if last_error is not None:
        raise last_error
    raise ParseError(f"no JSON found in answer: {answer[:200]!r}")


def parse_answer(answer: str) -> dict:
    """Parse the answer part of a model output.

    Returns {"found": bool, "bbox": [x1, y1, x2, y2] | None (model coordinates),
    "label": str | None, "n_boxes": int}. Raises ParseError if no candidate JSON parses.
    """
    return _parse_with(answer, _from_value)


# ---------------------------------------------------------------- point answers

POINT_KEYS = ("point_2d", "point")


def _point_of(obj: dict):
    for key in POINT_KEYS:
        if obj.get(key) is not None:
            return obj[key]
    return None


def _avoid(value) -> list[dict]:
    """The objects to keep away from: [{"label", "point", "bbox"}] in model coordinates."""
    if value is None:
        return []
    if not isinstance(value, list) or not all(isinstance(v, dict) for v in value):
        raise ParseError(f"'avoid' must be a list of objects, got {value!r:.200}")
    out = []
    for v in value:
        raw_point, raw_box = _point_of(v), _box_of(v)
        out.append({"label": _label(v),
                    "point": _first(raw_point, 2, "point")[0] if raw_point is not None else None,
                    "bbox": _first(raw_box, 4, "box")[0] if raw_box is not None else None})
    return out


def _point_not_found(avoid: list) -> dict:
    return {"found": False, "point": None, "bbox": None, "label": None, "avoid": avoid, "n_points": 0}


def _point_from_value(value) -> dict:
    if isinstance(value, dict):
        found = value.get("found")
        if found is not None and not isinstance(found, bool):
            raise ParseError(f"'found' must be true or false, got {found!r}")
        avoid = _avoid(value.get("avoid"))
        if found is False:
            return _point_not_found(avoid)
        raw_point = _point_of(value)
        if raw_point is None:
            raise ParseError("no point and no found=false")
        point, n_points = _first(raw_point, 2, "point")
        raw_box = _box_of(value)
        bbox = _first(raw_box, 4, "box")[0] if raw_box is not None else None
        return {"found": True, "point": point, "bbox": bbox, "label": _label(value), "avoid": avoid,
                "n_points": n_points}

    if isinstance(value, list):
        if not value:
            return _point_not_found([])
        if all(isinstance(v, dict) for v in value):
            points = [v for v in value if _point_of(v) is not None]
            if points:                                # Qwen's native list: the first point is the answer
                first = points[0]
                raw_box = _box_of(first)
                return {"found": True, "point": _first(_point_of(first), 2, "point")[0],
                        "bbox": _first(raw_box, 4, "box")[0] if raw_box is not None else None,
                        "label": _label(first), "avoid": [], "n_points": len(points)}
            if all(v.get("found") is False for v in value):
                return _point_not_found([])
        raise ParseError(f"list is not a list of points: {value!r:.200}")

    raise ParseError(f"expected a JSON object or list, got {type(value).__name__}")


def parse_point_answer(answer: str) -> dict:
    """Parse a point answer: {"found", "point": [x, y] | None, "bbox", "label", "avoid", "n_points"}
    (model coordinates). Raises ParseError if no candidate JSON parses; found without a point is an error."""
    return _parse_with(answer, _point_from_value)


# ---------------------------------------------------------------- exploratory: supervisor and path answers

SUPERVISOR_ACTIONS = ("turn_search", "go_to", "arrived_turn")


def _supervisor_from_value(value) -> dict:
    if not isinstance(value, dict):
        raise ParseError(f"expected a JSON object, got {type(value).__name__}")
    action = value.get("action")
    if action not in SUPERVISOR_ACTIONS:
        raise ParseError(f"'action' must be one of {SUPERVISOR_ACTIONS}, got {action!r}")
    if action == "turn_search":                       # the target isn't in view: any point given is ignored
        return dict(_point_not_found([]), action=action)
    raw_point, raw_box = _point_of(value), _box_of(value)
    if action == "go_to" and raw_point is None:
        raise ParseError("go_to needs a point_2d on the target")
    point, n = _first(raw_point, 2, "point") if raw_point is not None else (None, 0)
    return {"found": True, "point": point, "bbox": _first(raw_box, 4, "box")[0] if raw_box is not None else None,
            "label": _label(value), "avoid": [], "n_points": n, "action": action}


def parse_supervisor_answer(answer: str) -> dict:
    """{"action": turn_search|go_to|arrived_turn, "found", "point", "bbox", "label", "avoid", "n_points"}.
    turn_search = not found; go_to needs a point; arrived_turn may give one."""
    return _parse_with(answer, _supervisor_from_value)


def _path_from_value(value) -> dict:
    if not isinstance(value, dict):
        raise ParseError(f"expected a JSON object, got {type(value).__name__}")
    found = value.get("found")
    if found is not None and not isinstance(found, bool):
        raise ParseError(f"'found' must be true or false, got {found!r}")
    avoid = _avoid(value.get("avoid"))
    if found is False:
        return dict(_point_not_found(avoid), path=None)
    raw = value.get("path_2d")
    if not isinstance(raw, list) or len(raw) < 2:
        raise ParseError(f"path_2d must be a list of at least 2 points, got {raw!r:.200}")
    path = [_numbers(p, 2, "path point") for p in raw]
    return {"found": True, "point": path[-1], "bbox": None, "label": _label(value), "avoid": avoid,
            "n_points": len(path), "path": path}


def parse_path_answer(answer: str) -> dict:
    """{"found", "path": [[x, y], ...] | None, "point": the last path point (the stop), "avoid", ...}."""
    return _parse_with(answer, _path_from_value)


# ---------------------------------------------------------------- master prompts (action_v3)

def _master_from_value(value) -> dict:
    if not isinstance(value, dict):
        raise ParseError(f"expected a JSON object, got {type(value).__name__}")
    found = value.get("found")
    if found is not None and not isinstance(found, bool):
        raise ParseError(f"'found' must be true or false, got {found!r}")
    raw_point = _point_of(value)
    if found is None:
        found = raw_point is not None
    if found and raw_point is None:
        raise ParseError("found without a point_2d")
    point, n = _first(raw_point, 2, "point") if (found and raw_point is not None) else (None, 0)
    key = "on_arrival" if "on_arrival" in value else ("action" if "action" in value else None)
    raw = value.get(key) if key else None
    return {"found": found, "point": point, "bbox": None, "label": _label(value) if found else None, "avoid": [],
            "n_points": n, "arrival_raw": None if raw is None else str(raw), "arrival_key": key}


def parse_master_answer(answer: str) -> dict:
    """Master prompts: {"found", "point" (floor stop point, or the object point when arrived), "label",
    "arrival_raw" (the on_arrival / action text, unmapped), "arrival_key", ...}."""
    return _parse_with(answer, _master_from_value)

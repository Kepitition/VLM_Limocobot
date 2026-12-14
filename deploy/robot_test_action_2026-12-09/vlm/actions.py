"""Robot actions on arrival ("go to X and do a motion around it"), from configs/actions.json.

configs/actions.json maps each robot action to its alias strings: {"circle": ["circle", "go around", ...], ...}.
Adding an action is a config change only: the prompt's {actions} slot and the mapping both read the file.
map_action() turns the model's answer (a name, an alias or free text; any case) into a robot action,
"none" (no motion asked for) or "unsupported" (a motion that isn't in the config).
"""
from __future__ import annotations

import json
import re
from pathlib import Path

NONE_WORDS = {"", "none", "no", "null", "nothing", "no motion", "no action", "n/a", "na",
              "stop", "stay", "just stop", "stop there", "stay there"}   # stopping at the object = no motion


def load_actions(path: str = "configs/actions.json") -> dict[str, list[str]]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def actions_slot_text(actions: dict) -> str:
    """What the prompt's {actions} slot gets: the robot action names, quoted, in config order."""
    return ", ".join(f'"{name}"' for name in actions)


def actions_alias_slot_text(actions: dict) -> str:
    """What an {actions_aliases} slot gets: each action with its other aliases, e.g. '"circle" (also: orbit); "star"'."""
    parts = []
    for name, aliases in actions.items():
        others = [a for a in aliases if a.lower() != name.lower()]
        parts.append(f'"{name}"' + (f" (also: {', '.join(others)})" if others else ""))
    return "; ".join(parts)


def _mentions(text: str, actions: dict) -> list[tuple[int, int, str]]:
    """(position, -alias length, robot action) for every alias found as whole words in text."""
    low = text.lower()
    out = []
    for name, aliases in actions.items():
        for alias in aliases:
            for m in re.finditer(r"(?<![a-z])" + re.escape(alias.lower()) + r"(?![a-z])", low):
                out.append((m.start(), -len(alias), name))
    return sorted(out)


def map_action(text, actions: dict) -> str:
    """The model's on_arrival / action answer -> a robot action, "none" or "unsupported"."""
    if text is None:
        return "none"
    t = str(text).strip().lower().rstrip(".!")
    if t in NONE_WORDS:
        return "none"
    if t == "unsupported":
        return "unsupported"
    found = _mentions(t, actions)
    return found[0][2] if found else "unsupported"


def keyword_baseline(instruction: str, actions: dict) -> str:
    """Plain keyword matching on the instruction: the first alias found, else "none" (it can't say "unsupported")."""
    found = _mentions(instruction or "", actions)
    return found[0][2] if found else "none"

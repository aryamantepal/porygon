"""No-model controls: planners that choose without a language model.

They plug into the Crystal harness in place of the model, so a trial run with
one shows how much of the harness's result comes from the model. The harness
still navigates, handles dialogue and menus, and runs the stuck ladder; only the
choices a model would make (the planner's tool, a menu option, a battle option)
come from here. Neither control makes a model call, so those runs record zero.

The harness hands a control a list of `Choice`s, the legal ones it offers at
that decision, and the control returns the index of one. It never sees a game's
name: only the goal text and each choice's text and role.

- `RandomControl`: uniform over the choices, from a seeded generator.
- `KeywordControl`: the choice sharing the most words with the goal. Words are
  lowercase runs of letters and digits, counted as a set. Ties, and the case of
  no overlap at all, are broken by the same seeded generator (not by list order),
  so with seed s a run is reproducible and the tie-break is part of the config.

The seed is the first draw's state for the whole run: trials differ from each
other, and the same config replays the same trials.
"""

from __future__ import annotations

import random
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from agents.models import Message, ModelCall

_WORD = re.compile(r"[a-z0-9]+")


@dataclass(frozen=True)
class Choice:
    text: str  # what the choice is, in words: ids, roles, labels
    role: str = ""


def words(text: str) -> set[str]:
    return set(_WORD.findall(text.lower()))


@dataclass
class Control:
    """Base for the controls; also the `ChatModel` slot the harness is built with. It has no model: `chat` raises."""

    seed: int = 0
    name = "control"
    tie_break = "seeded random"
    _rng: random.Random = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._rng = random.Random(self.seed)

    @property
    def model_id(self) -> str:
        return self.name

    def pick(self, goal: str, choices: Sequence[Choice]) -> int:
        raise NotImplementedError

    def chat(self, messages: Sequence[Message], *, think: bool, stop: Sequence[str] = ()) -> ModelCall:
        raise RuntimeError(f"the {self.name!r} control makes no model calls; use it with the crystal_harness agent")

    def describe(self) -> dict[str, Any]:
        return {"name": self.name, "seed": self.seed, "tie_break": self.tie_break, "model_calls": 0}


class RandomControl(Control):
    name = "random"

    def pick(self, goal: str, choices: Sequence[Choice]) -> int:
        return self._rng.randrange(len(choices))


class KeywordControl(Control):
    name = "keyword"
    tie_break = "seeded random among the choices with the most overlap (all of them when none overlap)"

    def pick(self, goal: str, choices: Sequence[Choice]) -> int:
        target = words(goal)
        scores = [len(target & words(f"{c.text} {c.role}")) for c in choices]
        best = max(scores)
        return self._rng.choice([i for i, score in enumerate(scores) if score == best])


CONTROLS = {"random": RandomControl, "keyword": KeywordControl}


def make_control(spec: Mapping[str, Any]) -> Control:
    return CONTROLS[spec["provider"]](seed=spec.get("seed", 0))


def _label(fields: Mapping[str, Any]) -> str:
    """The words an item carries: its string and number values, ids with underscores split."""
    return " ".join(str(v) for k, v in fields.items() if isinstance(v, (str, int, float)) and not isinstance(v, bool) and k != "position")


def planner_choices(state: Mapping[str, Any] | None, legal_keys: Sequence[str], names: Sequence[str]) -> list[tuple[Choice, dict[str, Any]]]:
    """Every planner tool call the harness offers here, each with its text; the second item is the `{"tool", "args"}` reply."""
    out: list[tuple[Choice, dict[str, Any]]] = []
    if "go_to" in names:
        for place in (state or {}).get("places", []):
            out.append((Choice(_label(place), place.get("role", "")), {"tool": "go_to", "args": {"place": place["id"]}}))
    if "talk_to" in names:
        for place in (state or {}).get("places", []):
            if place.get("role") != "door":
                out.append((Choice(_label(place), place.get("role", "")), {"tool": "talk_to", "args": {"place": place["id"]}}))
    if "press" in names:
        for key in legal_keys:
            out.append((Choice(key), {"tool": "press", "args": {"key": key, "times": 1}}))
    return out


def option_choices(options: Sequence[Any]) -> list[Choice]:
    return [Choice(_label(o) if isinstance(o, Mapping) else str(o)) for o in options]

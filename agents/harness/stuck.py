"""The stuck ladder: notice going in circles, then escalate one rung at a time.

"Stuck" is measured by what changes in the game, not by time: each planner
decision records a signature of the role snapshot (map, position, context,
and the places on screen). A new signature resets the ladder. Seeing the same
signature again climbs it.

Rungs (from the write-up; thresholds are ours, the write-up gives none):
    0  normal
    1  remember: failed attempts at this spot are shown to the planner
    2  nudge: the planner is told it is going in circles
    3  deep think: the planner call runs with the model's thinking on
    4  ask for help: a help request is logged for the operator; the ladder
       then resets so the run continues

The ladder only sees planner decisions, so code handlers (dialogue, busy, menu,
battle) that go in circles with no planner turn between would never climb it.
`HandlerCycles` watches their presses; when it finds a cycle the harness hands
the next decision to the planner and counts it here with `handler_cycle`.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

RUNGS = ("normal", "remember", "nudge", "deep_think", "ask_for_help")


def signature(state: Mapping[str, Any] | None) -> str:
    if not state:
        return ""
    keys = ("map", "position", "context")
    places = sorted(place.get("id", "") for place in state.get("places", []))
    return json.dumps([state.get(key) for key in keys] + [places])


@dataclass
class Attempt:
    signature: str
    tool: str
    args: Mapping[str, Any]
    result: str


@dataclass
class StuckLadder:
    repeats_per_rung: int = 3
    seen: Counter = field(default_factory=Counter)
    rung: int = 0
    failures: list[Attempt] = field(default_factory=list)

    def observe(self, state: Mapping[str, Any] | None) -> int:
        """Record a planner decision at this state; returns the rung to apply."""
        sig = signature(state)
        self.seen[sig] += 1
        if self.seen[sig] == 1:
            self.rung = 0
        else:
            self.rung = min(len(RUNGS) - 1, (self.seen[sig] - 1) // self.repeats_per_rung + 1)
        return self.rung

    def failed_here(self, state: Mapping[str, Any] | None) -> list[Attempt]:
        sig = signature(state)
        return [attempt for attempt in self.failures if attempt.signature == sig]

    def is_repeat_failure(self, state, tool: str, args: Mapping[str, Any]) -> bool:
        return any(a.tool == tool and a.args == args for a in self.failed_here(state))

    def record_failure(self, state, tool: str, args: Mapping[str, Any], result: str) -> None:
        self.failures.append(Attempt(signature(state), tool, dict(args), result))
        self.failures = self.failures[-50:]

    def handler_cycle(self, state: Mapping[str, Any] | None) -> None:
        """Code handlers went in circles here: count it as one more visit, so the planner turn it hands to climbs a rung."""
        self.seen[signature(state)] += 1

    def help_requested(self, state) -> None:
        """After asking for help, start counting this spot again from zero."""
        self.seen[signature(state)] = 0
        self.rung = 0


def screen_signature(state: Mapping[str, Any] | None) -> str:
    """What a code handler acts on: the situation plus the text, menu, prompt, screen, or fight on show, and where everything stands."""
    if not state:
        return ""
    keys = ("context", "map", "position", "dialogue", "menu", "learn_move", "screen", "battle")
    places = sorted((place.get("id", ""), tuple(place.get("position") or ())) for place in state.get("places", []))
    return json.dumps([state.get(key) for key in keys] + [places], sort_keys=True, default=str)


@dataclass
class HandlerCycles:
    """Notice code handlers repeating a cycle of presses with no planner turn between.

    Each handler press is a (screen signature, key) pair. A pair that comes back after
    a different pair is a revisit; a run of the same pair is not (a message still
    printing, a cutscene playing out). `threshold` revisits of one pair since the
    planner last acted is a cycle. Replayed over the first-badge Opus run's logs (shop
    clerk: A on "anything else?", wait, cancel, 16 presses a lap, about 1,340 laps a
    trial), a threshold of 3 trips 15 presses after the first "anything else?" box, and nowhere else in
    either 5,678-step trial: not in cutscenes, battles, or long messages.
    """

    threshold: int = 3
    _last: tuple[str, str] | None = None
    _seen: dict[tuple[str, str], None] = field(default_factory=dict)  # ordered set
    _revisits: Counter = field(default_factory=Counter)

    def press(self, state: Mapping[str, Any] | None, key: str) -> bool:
        """Record a handler press; True when it completes a cycle."""
        pair = (screen_signature(state), key)
        if pair != self._last and pair in self._seen:
            self._revisits[pair] += 1
        self._seen.setdefault(pair, None)
        self._last = pair
        return self._revisits[pair] >= self.threshold

    def keys(self) -> list[str]:
        """The keys pressed in the cycle, in first-pressed order."""
        return list(dict.fromkeys(key for _, key in self._seen))

    def clear(self) -> None:
        self._last = None
        self._seen.clear()
        self._revisits.clear()

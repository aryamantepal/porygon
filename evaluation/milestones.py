"""Ordered milestone grading over RAM-state snapshots, plus repeated-tile stall detection.

A milestone chain is graded in order: the frontier advances only when the
current milestone's predicate holds at an observed snapshot, so a later
milestone reached early never counts ahead of an earlier one. A milestone is
judged from adapter state (the extractor's snapshot), never from the model's
words — same rule as `Goal.is_met` over `get_progress()`.

`StallDetector` watches the (map, x, y) stream: when the last `window`
samples cover at most `min_distinct` tiles, the player is stalled on repeated
tiles.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Milestone:
    name: str
    check: Callable[[Mapping[str, Any]], bool]  # over one RAM-state snapshot (ram_state.to_dict())


@dataclass
class MilestoneReport:
    milestones: tuple[str, ...]
    met: dict[str, bool] = field(default_factory=dict)  # ever held at the frontier, in order
    reached: int = 0  # length of the met prefix, in order
    first_unmet: str | None = None
    met_at: dict[str, int] = field(default_factory=dict)  # milestone -> step it was first met

    def to_dict(self) -> dict[str, Any]:
        return {
            "milestones": list(self.milestones),
            "met": dict(self.met),
            "reached": self.reached,
            "first_unmet": self.first_unmet,
            "met_at": dict(self.met_at),
        }


class OrderedMilestoneGrader:
    """Advances a frontier through the chain as snapshots arrive."""

    def __init__(self, milestones: Sequence[Milestone]) -> None:
        if not milestones:
            raise ValueError("a milestone chain needs at least one milestone")
        self.milestones = tuple(milestones)
        self._frontier = 0
        self._met: dict[str, bool] = {m.name: False for m in self.milestones}
        self._met_at: dict[str, int] = {}
        self._step = 0

    def observe(self, snapshot: Mapping[str, Any]) -> MilestoneReport:
        """One snapshot; advances the frontier past every milestone it satisfies, in order."""
        while self._frontier < len(self.milestones) and self.milestones[self._frontier].check(snapshot):
            name = self.milestones[self._frontier].name
            self._met[name] = True
            self._met_at[name] = self._step
            self._frontier += 1
        self._step += 1
        return self.report()

    def report(self) -> MilestoneReport:
        reached = self._frontier
        first_unmet = self.milestones[reached].name if reached < len(self.milestones) else None
        return MilestoneReport(
            milestones=tuple(m.name for m in self.milestones),
            met=dict(self._met),
            reached=reached,
            first_unmet=first_unmet,
            met_at=dict(self._met_at),
        )


class StallDetector:
    """True while the last `window` position samples cover at most `min_distinct` tiles."""

    def __init__(self, window: int = 20, min_distinct: int = 3) -> None:
        if window < 1 or min_distinct < 1:
            raise ValueError("window and min_distinct must be at least 1")
        self.window = window
        self.min_distinct = min_distinct
        self._samples: deque[tuple[int, int, int, int]] = deque(maxlen=window)
        self.stalled = False
        self.stall_step: int | None = None
        self._step = 0

    def observe(self, map_group: int, map_num: int, x: int, y: int) -> bool:
        self._samples.append((map_group, map_num, x, y))
        if len(self._samples) == self.window:
            distinct = len(set(self._samples))
            if distinct <= self.min_distinct and not self.stalled:
                self.stalled = True
                self.stall_step = self._step
            elif distinct > self.min_distinct:
                self.stalled = False
        self._step += 1
        return self.stalled


# The FireRed chain, Starter -> Oak's Parcel -> Brock -> Mt. Moon -> Misty -> Surge.
# Badge bit i is badge i in the adapter's badge list (Brock 0, Misty 1, Surge 2).
# Mt. Moon is map group 1, maps 1-3 (1F/B1F/B2F; 1.0 is Viridian Forest) in
# pret/pokefirered's map groups — the same numbering experiments/saves.md records.
MT_MOON_MAPS = frozenset({(1, 1), (1, 2), (1, 3)})

FIRERED_MILESTONES: tuple[Milestone, ...] = (
    Milestone("starter", lambda s: bool(s["events"]["got_starter"]) or len(s["party"]) > 0),
    Milestone("oaks_parcel", lambda s: bool(s["events"]["got_pokedex"])),
    Milestone("brock", lambda s: bool(s["badges"] & 0b001)),
    Milestone("mt_moon", lambda s: (s["map"][0], s["map"][1]) in MT_MOON_MAPS),
    Milestone("misty", lambda s: bool(s["badges"] & 0b010)),
    Milestone("surge", lambda s: bool(s["badges"] & 0b100)),
)

"""Ordered, online milestone grading over ram_state snapshots, plus repeated-tile stall detection.

Unlike evaluation/ladder.py (order-free, post-hoc), the frontier here advances in order as snapshots arrive.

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
from dataclasses import dataclass, field, replace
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
    newly_met: tuple[str, ...] = ()  # met by the snapshot just observed (not in to_dict)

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
        newly_met: list[str] = []
        while self._frontier < len(self.milestones) and self.milestones[self._frontier].check(snapshot):
            name = self.milestones[self._frontier].name
            self._met[name] = True
            self._met_at[name] = self._step
            newly_met.append(name)
            self._frontier += 1
        self._step += 1
        return replace(self.report(), newly_met=tuple(newly_met))

    def checkpoint(self) -> dict[str, Any]:
        """The grader's progress as JSON data, for `restore` on a grader of the same milestones."""
        return {"frontier": self._frontier, "met": dict(self._met), "met_at": dict(self._met_at), "step": self._step}

    def restore(self, saved: Mapping[str, Any]) -> None:
        if list(saved["met"]) != [m.name for m in self.milestones]:
            raise ValueError("the checkpoint was graded on different milestones")
        self._frontier, self._met, self._met_at, self._step = saved["frontier"], dict(saved["met"]), dict(saved["met_at"]), saved["step"]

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


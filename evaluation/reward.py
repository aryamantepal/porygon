"""Reward from progress: what `get_progress()` says changed, never what a model says.

A goal's `success` mapping names the progress keys that matter. Each key that comes to
match its target value earns `per_key`; one that stops matching costs the same. Meeting
the whole goal earns `completion`. `step_cost` is charged every step. Nothing here knows
which game is running: the keys and values come from the goal.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from environments.protocol import Progress
from evaluation.goals import Goal


@dataclass(frozen=True)
class RewardBreakdown:
    total: float
    gained: tuple[str, ...]  # keys that came to match on this step
    lost: tuple[str, ...]  # keys that stopped matching on this step
    goal_met: bool


@dataclass(frozen=True)
class ProgressReward:
    goal: Goal
    per_key: float = 1.0
    completion: float = 1.0
    step_cost: float = 0.0

    def matched(self, progress: Progress) -> frozenset[str]:
        return frozenset(key for key, value in self.goal.success.items() if key in progress and progress[key] == value)

    def __call__(self, before: Progress, after: Progress) -> RewardBreakdown:
        was, now = self.matched(before), self.matched(after)
        gained, lost = tuple(sorted(now - was)), tuple(sorted(was - now))
        met = self.goal.is_met(after)
        total = self.per_key * (len(gained) - len(lost)) - self.step_cost + (self.completion if met else 0.0)
        return RewardBreakdown(total, gained, lost, met)

    def to_dict(self) -> dict[str, Any]:
        return {"success": dict(self.goal.success), "per_key": self.per_key, "completion": self.completion, "step_cost": self.step_cost}


def flags(progress: Mapping[str, Any], keys: tuple[str, ...]) -> dict[str, bool]:
    """Which of `keys` are truthy in a progress snapshot (for logging milestone rates)."""
    return {key: bool(progress.get(key)) for key in keys}

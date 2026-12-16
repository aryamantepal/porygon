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


def _frozen(value: Any) -> Any:
    return tuple(_frozen(v) for v in value) if isinstance(value, (list, tuple)) else value


@dataclass
class NoveltyReward:
    """A dense bonus for reaching progress values not seen before in the episode.

    `signatures` maps a name to the progress keys that identify one place, e.g.
    {"tile": ("map", "x", "y"), "map": ("map",)}; `weights` gives each name's bonus. A step
    whose progress shows a signature value not yet seen in this episode earns that weight.
    The values seen at `reset` count as seen. Like `ProgressReward`, it reads only
    `get_progress()` keys named by the caller, so it knows nothing about the game.
    """

    signatures: Mapping[str, tuple[str, ...]]
    weights: Mapping[str, float]
    _seen: dict[str, set] = None  # type: ignore[assignment]

    def signature(self, name: str, progress: Progress) -> Any:
        return tuple(_frozen(progress.get(key)) for key in self.signatures[name])

    def reset(self, progress: Progress) -> None:
        self._seen = {name: {self.signature(name, progress)} for name in self.signatures}

    def __call__(self, after: Progress) -> tuple[float, tuple[str, ...]]:
        """The bonus for this step and the names whose signature was new."""
        if self._seen is None:
            raise RuntimeError("call reset() with the episode's first progress before scoring steps")
        new = []
        for name in self.signatures:
            value = self.signature(name, after)
            if value not in self._seen[name]:
                self._seen[name].add(value)
                new.append(name)
        return sum(self.weights.get(name, 0.0) for name in new), tuple(new)

    def to_dict(self) -> dict[str, Any]:
        return {"signatures": {k: list(v) for k, v in self.signatures.items()}, "weights": dict(self.weights)}


def flags(progress: Mapping[str, Any], keys: tuple[str, ...]) -> dict[str, bool]:
    """Which of `keys` are truthy in a progress snapshot (for logging milestone rates)."""
    return {key: bool(progress.get(key)) for key in keys}

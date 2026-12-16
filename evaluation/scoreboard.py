"""The live scoreboard of an open-ended trial: what a ladder and the map coverage say, kept from the player.

An open-ended trial gives the player one goal and nothing else, so the runner scores it on the side. After the
reset and after every step it hands `get_progress()` and what the trial has spent to `Scoreboard.observe`, and the
report goes into the trial's outcome. Nothing here returns anything to the player.

Milestones are scored as `evaluation/ladder.py` scores a finished log: each on its own, in any order, at the first
progress that satisfies it, and it stays reached. `highest` is the reached milestone furthest up the ladder.

`Coverage` counts the distinct maps and tiles progress has named. It reads `map`, and `position` or `x` and `y`,
from progress where they exist; an environment that reports none of them covers nothing.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict
from typing import Any

from environments.protocol import Progress
from evaluation.ladder import Ladder, Spent


class Coverage:
    def __init__(self) -> None:
        self._maps: set[str] = set()
        self._tiles: set[str] = set()

    def observe(self, progress: Progress) -> None:
        position = progress.get("position", [progress[key] for key in ("x", "y") if key in progress])
        if "map" in progress:
            self._maps.add(json.dumps(progress["map"]))
        if position:
            self._tiles.add(json.dumps([progress.get("map"), position]))

    def report(self) -> dict[str, int]:
        return {"maps": len(self._maps), "tiles": len(self._tiles)}


class Scoreboard:
    def __init__(self, ladder: Ladder) -> None:
        self.ladder = ladder
        self.coverage = Coverage()
        self._first: dict[str, Spent] = {}

    def observe(self, progress: Progress, spent: Spent) -> tuple[str, ...]:
        """Score one progress; returns the ids of the milestones it is the first to satisfy, in ladder order."""
        self.coverage.observe(progress)
        new = tuple(m.task_id for m in self.ladder.milestones if m.task_id not in self._first and m.is_met(progress))
        self._first.update(dict.fromkeys(new, spent))
        return new

    def checkpoint(self) -> dict[str, Any]:
        """What was scored so far as JSON data, for `restore` on a scoreboard of the same ladder."""
        return {"milestones": self.ladder.to_list(), "first": {key: asdict(spent) for key, spent in self._first.items()}, "maps": sorted(self.coverage._maps), "tiles": sorted(self.coverage._tiles)}

    def restore(self, saved: Mapping[str, Any]) -> None:
        if saved["milestones"] != self.ladder.to_list():
            raise ValueError("the checkpoint was scored on different milestones")
        self._first = {key: Spent(**spent) for key, spent in saved["first"].items()}
        self.coverage._maps, self.coverage._tiles = set(saved["maps"]), set(saved["tiles"])

    def report(self) -> dict[str, Any]:
        reached = [key for key in self.ladder.ids if key in self._first]
        return {
            "milestones": list(self.ladder.ids),
            "reached": len(reached),
            "highest": reached[-1] if reached else None,
            "first_reached": {
                key: {"step": self._first[key].presses, "model_calls": self._first[key].calls, "tokens": self._first[key].tokens} for key in reached
            },
        }

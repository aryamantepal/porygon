"""Wiring tests for the v2 integration: the merged modules in the runner loop and the harness tools.

- the runner grades RAM milestones, writes trajectory.jsonl, and audits every trial
  (ram_milestones + harness_audit in the step loop)
- the harness tools plan through the canonical navigator in agents/navigation.py (astar_nav)
- the FireRed RAM offset tables live only in environments/pokemon_firered/symbols.py
"""

from __future__ import annotations

import json
from pathlib import Path

from agents import navigation
from agents.harness import tools
from agents.protocol import Decision, Review
from environments.lineworld import LineWorld
from environments.protocol import Press
from evaluation.goals import Goal
from evaluation.ram_milestones import Milestone
from evaluation.runner import Budgets, run

REACH_END = Goal("reach-end", "Walk to the far right.", {"x": 9})


class Always:
    name = "always"

    def __init__(self, key: str | None) -> None:
        self.key = key

    def mechanisms(self):
        return {}

    def start_trial(self, goal: str) -> None:
        pass

    def decide(self, observation, legal_actions):
        return Decision(action=Press(self.key) if self.key else None, trace=None)

    def end_trial(self, outcome):
        return Review()


class RamLineWorld(LineWorld):
    """LineWorld with the adapter hook the milestone grader reads: a ram_state method."""

    def ram_state(self) -> dict:
        return {"x": self.get_progress()["x"]}


def test_runner_grades_milestones_and_writes_trajectory_and_audit(tmp_path):
    # milestone "halfway" holds once x >= 5, "end" once x >= 9
    milestones = (
        Milestone("halfway", lambda s: s["x"] >= 5),
        Milestone("end", lambda s: s["x"] >= 9),
    )
    run_dir = tmp_path / "run"
    results = run(
        run_dir=run_dir,
        env=RamLineWorld(),
        player=Always("RIGHT"),
        goal=REACH_END,
        budgets=Budgets(max_steps=50),
        milestones=milestones,
    )
    assert results[0].success
    assert results[0].milestones["reached"] == 2
    assert results[0].milestones["met"] == {"halfway": True, "end": True}

    trial = run_dir / "trials" / "000"
    records = [json.loads(line) for line in (trial / "steps.jsonl").read_text().splitlines()]
    met = [r for r in records if r["kind"] == "milestone"]
    assert [m["name"] for m in met] == ["halfway", "end"]
    assert met[0]["step"] == 5 and met[1]["step"] == 9

    trajectory = [json.loads(line) for line in (trial / "trajectory.jsonl").read_text().splitlines()]
    assert trajectory[0]["kind"] == "reset"
    assert {r["kind"] for r in trajectory} >= {"decision", "step", "milestone"}

    outcome = json.loads((trial / "outcome.json").read_text())
    assert outcome["milestones"]["reached"] == 2

    audit = json.loads((run_dir / "audit.json").read_text())
    report = audit["trials"]["000"]
    assert report["decisions"] == 9 and report["invalid_decisions"] == 0
    assert report["outcome"]["success"] is True

    config = json.loads((run_dir / "config.json").read_text())
    assert config["milestones"] == ["halfway", "end"]


def test_runner_without_milestones_keeps_the_old_log_shape(tmp_path):
    run_dir = tmp_path / "run"
    run(run_dir=run_dir, env=LineWorld(), player=Always("RIGHT"), goal=REACH_END, budgets=Budgets(max_steps=50))
    outcome = json.loads((run_dir / "trials" / "000" / "outcome.json").read_text())
    assert "milestones" not in outcome
    config = json.loads((run_dir / "config.json").read_text())
    assert "milestones" not in config
    assert (run_dir / "trials" / "000" / "trajectory.jsonl").exists()
    assert (run_dir / "audit.json").exists()


def test_harness_tools_plan_through_the_canonical_navigator():
    grid = ["#####", "#...#", "#.#.#", "#...#", "#####"]
    start, goal = (1, 1), (3, 3)
    assert tools.find_path(grid, ".", start, {goal}, set()) == navigation.astar_path(grid, ".", start, goal)
    # a door tile (not walkable) is admitted as the final step, like the old planner
    door_grid = ["..", ".#"]
    path = tools.find_path(door_grid, ".", (0, 0), {(1, 1)}, set())
    assert path == [(0, 0), (0, 1), (1, 1)]
    # nearest of several goals wins; ties break by goal order, so the result is stable
    assert tools.find_path(grid, ".", start, {(3, 1), (1, 3)}, set()) == [(1, 1), (1, 2), (1, 3)]
    assert tools.find_path(grid, ".", start, {(9, 9)}, set()) is None


def test_firered_ram_offsets_live_only_in_symbols():
    import inspect

    import environments.pokemon_firered as pkg
    from environments.pokemon_firered import adapter, battle_state, ram_state, symbols

    source = ""
    for module in (adapter, battle_state, ram_state):
        source += inspect.getsource(module)
    # no raw EWRAM/IWRAM addresses outside the canonical table (tests/fake_gba.py is a fake)
    assert "0x02024284" not in source and "0x03005008" not in source
    # the bag-pocket table is built from the one key-items offset, not a second literal
    assert symbols.SB1_BAG_POCKETS["key_items"][0] == symbols.SB1_KEY_ITEMS
    assert pkg.__name__ == "environments.pokemon_firered"

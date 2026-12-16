"""The comparison gate: configs that share a trial, and runs of those configs on one commit.

The GridWorld plays below are scripted. They check the gate and the table it prints. They are not
FireRed results, and they are not a measurement of any architecture.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from agents.protocol import Decision, Review
from environments.gridworld import GridWorld, GridWorldConfig
from environments.protocol import ObservationMode, Press
from evaluation.compare import Comparison, config_problems, load_specs, render, run_problems
from evaluation.compare import main as compare_main
from evaluation.goals import goal_from_dict
from evaluation.ladder import load_run
from evaluation.runner import Budgets, run

ROOT = Path(__file__).resolve().parents[1]
CHAIN2 = ROOT / "experiments" / "comparisons" / "firered_opus_chain2.json"
# From the start tile. RIGHT, RIGHT, DOWN faces the person; A talks (press 4); B closes the dialogue.
TALK = ["RIGHT", "RIGHT", "DOWN", "A", "B"]


class Named:
    """Presses `script`, then makes decisions with no action. `name` is the player the run records."""

    def __init__(self, name: str, script: list[str]):
        self.name, self.script, self.index = name, list(script), 0

    def mechanisms(self):
        return {}

    def start_trial(self, goal):
        self.index = 0

    def decide(self, observation, legal_actions):
        key = self.script[self.index] if self.index < len(self.script) else None
        self.index += 1
        return Decision(Press(key) if key else None, None, ())

    def end_trial(self, outcome):
        return Review(None, ())


def _spec(agent: str, *, trials: int = 1, state: str | None = None) -> dict:
    environment = {"name": "gridworld", "mode": "structured"}
    if state:
        environment["state"] = state
    return {
        "environment": environment,
        "agent": {"name": agent},
        "model": {"provider": "scripted", "id": "scripted"},
        "goal": {"task_id": "wander", "text": "Wander.", "success": {"map": "nowhere"}},
        "budgets": {"max_steps": 5, "max_decisions": 10},
        "trials": trials,
    }


def _recorded(spec: dict, *, commit: str = "abc123", dirty: bool = False, files: dict | None = None) -> dict:
    return {
        "code": {"commit": commit, "dirty": dirty},
        "adapter": {"name": "gridworld", "version": 1},
        "files": files or {},
        "environment": spec["environment"],
        "model": spec["model"],
        "agent_config": spec["agent"],
    }


def _play(tmp_path: Path, spec: dict, script: list[str], *, commit: str = "abc123", dirty: bool = False, files: dict | None = None) -> Path:
    run_dir = tmp_path / f"{spec['agent']['name']}-run"
    env = GridWorld(GridWorldConfig(mode=ObservationMode.STRUCTURED))
    run(
        run_dir=run_dir,
        env=env,
        player=Named(spec["agent"]["name"], script),
        goal=goal_from_dict(spec["goal"]),
        budgets=Budgets(**spec["budgets"]),
        trials=spec["trials"],
        config=_recorded(spec, commit=commit, dirty=dirty, files=files),
    )
    return run_dir


def test_the_chain2_configs_are_one_comparison():
    named = load_specs(Comparison.load(CHAIN2))
    assert config_problems(named) == []
    assert [spec["agent"]["name"] for _, spec in named] == [
        "direct", "react", "reflexion", "voyager", "crystal_harness", "continual",
    ]
    for _, spec in named:
        assert spec["environment"] == {
            "name": "firered",
            "rom": "roms/firered.gba",
            "state": "saves/start.state",
            "mode": "structured",
            "door_kinds": True,
        }
        assert spec["model"]["provider"] == "claude_code" and spec["model"]["id"] == "opus"
        assert "goal_status" not in spec["agent"]
        assert "backbone" not in spec["agent"]
        caps = [level["max_steps"] for level in spec["goal"]["chain"]]
        assert caps == [60, 60, 400, 1200]
        assert spec["budgets"]["max_steps"] == sum(caps) == 1720
        assert spec["budgets"]["max_decisions"] == 3440
        assert spec["budgets"]["max_model_calls"] == 1720
        assert spec["trials"] == 2


def test_a_different_observation_mode_is_rejected():
    named = load_specs(Comparison.load(CHAIN2))
    named[0][1]["environment"]["mode"] = "both"
    problems = config_problems(named)
    assert problems
    assert any("environment.mode" in problem and "'both'" in problem for problem in problems)


def test_the_command_checks_the_configs_and_prints_no_score(capsys):
    compare_main([str(CHAIN2)])
    out = capsys.readouterr().out
    assert "direct, react, reflexion, voyager, crystal_harness, continual" in out
    assert "there is no score" in out
    assert "| score |" not in out


def test_matching_runner_logs_print_the_ladder_in_config_order(tmp_path, capsys):
    direct, react = _spec("direct"), _spec("react")
    direct_dir = _play(tmp_path, direct, TALK)
    react_dir = _play(tmp_path, react, ["LEFT"] * 5)
    comparison = _write_comparison(tmp_path, [direct, react])
    compare_main([str(comparison), str(react_dir), str(direct_dir), "--markdown"])
    out = capsys.readouterr().out
    assert "commit abc123" in out
    assert "adapter gridworld 1" in out
    direct_row = "| direct-run | 1 | 5 | 1 | 4 (1/1) | - (0/1) | - (0/1) | - (0/1) | 0.25 | 0.05 |"
    react_row = "| react-run | 1 | 5 | 0 | - (0/1) | - (0/1) | - (0/1) | - (0/1) | 0.00 | 0.00 |"
    assert direct_row in out
    assert react_row in out
    assert out.index(direct_row) < out.index(react_row)  # config order, even though react's directory was passed first


def test_a_chain_run_the_runner_wrote_matches_its_config(tmp_path):
    spec = _spec("direct")
    spec["goal"] = {
        "task_id": "chain",
        "chain": [{"task_id": "a", "text": "Go.", "success": {"map": "nowhere"}, "max_steps": 2, "note": "kept"}],
    }
    spec["budgets"] = {"max_steps": 4, "max_decisions": 8, "max_model_calls": 4, "max_error_streak": 5}
    run_dir = _play(tmp_path, spec, ["LEFT", "LEFT"])
    assert run_problems([("direct.json", spec)], [load_run(run_dir)]) == []


def test_a_dirty_tree_a_different_commit_or_a_different_start_hash_prints_no_table(tmp_path, capsys):
    direct, react = _spec("direct", state="saves/start.state"), _spec("react", state="saves/start.state")
    files = {"saves/start.state": "a" * 64}
    direct_dir = _play(tmp_path, direct, ["LEFT"], files=files)
    react_dir = _play(tmp_path, react, ["LEFT"], files=files)
    named = [("direct.json", direct), ("react.json", react)]
    runs = [load_run(direct_dir), load_run(react_dir)]
    assert run_problems(named, runs) == []

    dirty = json.loads((direct_dir / "config.json").read_text())
    dirty["code"]["dirty"] = True
    (direct_dir / "config.json").write_text(json.dumps(dirty))
    text, ok = render(_comparison(tmp_path, named), named, [load_run(direct_dir), load_run(react_dir)], markdown=True)
    assert not ok
    assert "dirty" in text
    assert "| score |" not in text

    (direct_dir / "config.json").write_text(json.dumps({**dirty, "code": {"commit": "other", "dirty": False}}))
    text, ok = render(_comparison(tmp_path, named), named, [load_run(direct_dir), load_run(react_dir)], markdown=True)
    assert not ok
    assert "commits differ" in text
    assert "| score |" not in text

    (direct_dir / "config.json").write_text(json.dumps({**dirty, "code": {"commit": "abc123", "dirty": False}, "files": {"saves/start.state": "b" * 64}}))
    text, ok = render(_comparison(tmp_path, named), named, [load_run(direct_dir), load_run(react_dir)], markdown=True)
    assert not ok
    assert "hashes differ" in text
    assert "| score |" not in text

    comparison = _write_comparison(tmp_path, [direct, react], name="cli")
    with pytest.raises(SystemExit) as raised:
        compare_main([str(comparison), str(direct_dir), str(tmp_path / "missing")])
    assert raised.value.code == 1
    assert "| score |" not in capsys.readouterr().out


def _comparison(tmp_path: Path, named: list[tuple[str, dict]]) -> Comparison:
    path = _write_comparison(tmp_path, [spec for _, spec in named])
    return Comparison.load(path)


def _write_comparison(tmp_path: Path, specs: list[dict], *, name: str = "grid") -> Path:
    config_dir = tmp_path / name
    config_dir.mkdir(exist_ok=True)
    paths = []
    for spec in specs:
        path = config_dir / f"{spec['agent']['name']}.json"
        path.write_text(json.dumps(spec))
        paths.append(path)
    manifest = tmp_path / f"{name}.json"
    manifest.write_text(
        json.dumps(
            {
                "comparison": name,
                "ladder": str(ROOT / "experiments" / "ladders" / "gridworld.json"),
                "configs": [str(path) for path in paths],
            }
        )
    )
    return manifest

"""Tests for the web replay bundle exporter (`evaluation/replay_export.py`, #65)."""

from __future__ import annotations

import json
import struct
import subprocess
import sys
from pathlib import Path

import pytest

from agents.models import Message, ModelCall, ScriptedModel
from agents.protocol import Decision, Review
from agents.react import ReAct
from environments.gridworld import GridWorld, GridWorldConfig
from environments.protocol import ObservationMode, Press
from evaluation import replay_export
from evaluation.goals import Goal
from evaluation.replay_export import FORMAT, VERSION, export_replay
from evaluation.runner import Budgets, run
from evaluation.trace import reasoning as trace_reasoning


class ScriptedPlayer:
    """Deterministic player emitting actions, thoughts, prompts, and optional phases."""

    name = "scripted"

    def __init__(self, script: list[tuple[str | None, str, str | None]]) -> None:
        self._script = script
        self._idx = 0

    def mechanisms(self):
        return {"scripted": True}

    def start_trial(self, goal: str) -> None:
        self._idx = 0

    def decide(self, observation, legal_actions):
        key, thought, phase = self._script[min(self._idx, len(self._script) - 1)]
        self._idx += 1
        prompt_sentinel = f"SECRET_PROMPT_SYSTEM_MESSAGE_STEP_{self._idx}"
        call = ModelCall(
            model="test-model",
            messages=[{"role": "system", "content": prompt_sentinel}, {"role": "user", "content": "SECRET_USER_PROMPT"}],
            output=f"Thought: {thought}\nAction: {key or 'INVALID'}",
            thinking=None,
            prompt_tokens=42,
            completion_tokens=11,
            latency_seconds=0.01,
        )
        trace: dict[str, object] = {"thought": thought}
        if phase is not None:
            trace["phase"] = phase
        return Decision(action=Press(key) if key else None, trace=trace, calls=[call])

    def end_trial(self, outcome):
        return Review()


def _png_size(path: Path) -> tuple[int, int]:
    data = path.read_bytes()
    assert data.startswith(b"\x89PNG\r\n\x1a\n")
    return struct.unpack(">II", data[16:24])


def _make_gridworld_run(run_dir: Path) -> Path:
    env = GridWorld(GridWorldConfig(mode=ObservationMode.BOTH))
    script: list[tuple[str | None, str, str | None]] = [
        ("RIGHT", "Move right toward the person.", "explore"),
        ("UP", "Try moving north into the wall.", "explore"),  # wall bump: identical frame & progress
        ("UP", "Bump the wall a second time.", "explore"),  # identical consecutive frame again
        (None, "Produced an invalid action.", "recover"),  # invalid decision: reuses previous frame & progress
        ("DOWN", "Move down to line up with the person.", "approach"),
        ("RIGHT", "Face the person at [3, 2].", "approach"),
        ("A", "Talk to the person.", "interact"),
    ]
    player = ScriptedPlayer(script)
    goal = Goal("talk-to-person", "Talk to the person in the house.", {"talked": True})
    run(
        run_dir=run_dir,
        env=env,
        player=player,
        goal=goal,
        budgets=Budgets(max_steps=20),
        trials=1,
        config={"environment": {"name": "gridworld", "mode": "both"}, "model": {"id": "test-model"}},
    )
    return run_dir


def test_export_replay_bundle_contract(tmp_path):
    run_dir = _make_gridworld_run(tmp_path / "run")
    out_dir = tmp_path / "bundle"
    payload = export_replay(run_dir, trial=0, out_dir=out_dir, scale=2)

    replay_path = out_dir / "replay.json"
    assert replay_path.is_file()
    raw_json = replay_path.read_text()
    data = json.loads(raw_json)
    assert data == payload

    assert data["format"] == FORMAT == "porygon-replay"
    assert data["version"] == VERSION == 1
    assert data["run"]["game"] == "gridworld"
    assert data["run"]["agent"] == "scripted"
    assert data["run"]["model"] == "test-model"
    assert data["run"]["trial"] == 0
    assert len(data["run"]["config_hash"]) == 64
    assert data["run"]["outcome"]["success"] is True
    assert data["run"]["outcome"]["reason"] == "goal_met"

    # Step count equals decision count in steps.jsonl
    records = [json.loads(line) for line in (run_dir / "trials/000/steps.jsonl").read_text().splitlines()]
    decisions = [r for r in records if r["kind"] == "decision"]
    assert len(data["steps"]) == len(decisions) == 7
    assert [s["i"] for s in data["steps"]] == list(range(len(decisions)))

    # Reasoning matches evaluation.trace.reasoning and prompts are excluded
    for step, record in zip(data["steps"], decisions):
        assert step["reasoning"] == trace_reasoning(record["decision"])
        assert "calls" not in step
        assert "messages" not in step
    assert "SECRET_PROMPT_SYSTEM_MESSAGE" not in raw_json
    assert "SECRET_USER_PROMPT" not in raw_json

    # All frame paths exist on disk and identical consecutive frames share one file
    for step in data["steps"]:
        assert step["frame"] is not None
        assert (out_dir / step["frame"]).is_file()

    # Steps 0, 1, 2, 3 all show player at (2, 1) (wall bumps + invalid decision) -> single deduplicated file
    assert data["steps"][0]["frame"] == data["steps"][1]["frame"] == data["steps"][2]["frame"] == data["steps"][3]["frame"]
    # Step 4 moved to (2, 2) -> distinct frame file
    assert data["steps"][4]["frame"] != data["steps"][3]["frame"]
    # Invalid decision keeps null action and previous progress
    assert data["steps"][3]["action"] is None
    assert data["steps"][3]["progress"] == data["steps"][2]["progress"]
    # Optional phase preserved
    assert data["steps"][0]["phase"] == "explore"
    assert data["steps"][3]["phase"] == "recover"
    assert data["steps"][6]["phase"] == "interact"
    assert data["steps"][6]["progress"]["talked"] is True

    # Fewer files written on disk than total steps because consecutive duplicates share a file
    written_frames = list((out_dir / "frames").iterdir())
    assert len(written_frames) < len(data["steps"])


def test_png_fallback_and_nearest_neighbour_downscale(tmp_path, monkeypatch):
    run_dir = _make_gridworld_run(tmp_path / "run")
    monkeypatch.setattr(replay_export, "_has_pillow", lambda: (None, False))

    out_dir = tmp_path / "bundle_png"
    data = export_replay(run_dir, trial=0, out_dir=out_dir, scale=2)
    first_frame = out_dir / data["steps"][0]["frame"]
    assert first_frame.suffix == ".png"
    # GridWorld house map is 7*8 x 5*8 = 56x40; scale=2 -> 28x20
    assert _png_size(first_frame) == (28, 20)

    out_dir_1x = tmp_path / "bundle_png_1x"
    data_1x = export_replay(run_dir, trial=0, out_dir=out_dir_1x, scale=1)
    assert _png_size(out_dir_1x / data_1x["steps"][0]["frame"]) == (56, 40)


def test_cli_invocation_and_react_player(tmp_path):
    replies = iter([
        "Thought: Step right toward the person.\nAction: RIGHT",
        "Thought: Step down.\nAction: DOWN",
        "Thought: Turn to face the person.\nAction: RIGHT",
        "Thought: Talk to the person.\nAction: A",
    ])
    model = ScriptedModel(lambda messages: next(replies))
    player = ReAct(model)
    env = GridWorld(GridWorldConfig(mode=ObservationMode.BOTH))
    run_dir = tmp_path / "react_run"
    run(
        run_dir=run_dir,
        env=env,
        player=player,
        goal=Goal("talk", "Talk to the person.", {"talked": True}),
        budgets=Budgets(max_steps=10),
        config={"environment": {"name": "gridworld", "mode": "both"}, "model": {"id": "scripted"}},
    )
    out_dir = tmp_path / "cli_out"
    proc = subprocess.run(
        [sys.executable, "-m", "evaluation.replay_export", str(run_dir), "--trial", "0", "--out", str(out_dir), "--scale", "2"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    data = json.loads((out_dir / "replay.json").read_text())
    assert data["format"] == "porygon-replay"
    assert len(data["steps"]) == 4
    assert all((out_dir / s["frame"]).is_file() for s in data["steps"])
    # No phase key when agent did not set one
    assert all("phase" not in s for s in data["steps"])


def test_invalid_scale_raises(tmp_path):
    run_dir = _make_gridworld_run(tmp_path / "run")
    with pytest.raises(ValueError, match="scale"):
        export_replay(run_dir, trial=0, out_dir=tmp_path / "out", scale=0)


def test_committed_gridworld_fixture_is_valid_and_compact():
    fixture_dir = Path(__file__).resolve().parents[1] / "viewer-fixtures" / "gridworld"
    replay_path = fixture_dir / "replay.json"
    assert replay_path.is_file()
    data = json.loads(replay_path.read_text())
    assert data["format"] == FORMAT
    assert data["version"] == VERSION
    assert len(data["steps"]) > 0
    for step in data["steps"]:
        assert step["frame"] is not None
        assert (fixture_dir / step["frame"]).is_file()
    total_bytes = sum(p.stat().st_size for p in fixture_dir.rglob("*") if p.is_file())
    assert total_bytes < 1024 * 1024


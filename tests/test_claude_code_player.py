"""The Claude Code player with a stub `claude` (tests/fake_claude.py) driving the real MCP bridge, on GridWorld.

No test here runs the real `claude` binary or touches the network.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from agents.claude_code import ClaudeCodePlayer
from agents.claude_code.mcp_bridge import TOOL_NAMES
from environments.gridworld import GridWorld
from evaluation.goals import Goal
from evaluation.runner import Budgets, run

FAKE = Path(__file__).with_name("fake_claude.py")
BRIDGE = Path(__file__).resolve().parents[1] / "agents/claude_code/mcp_bridge.py"
TALK = Goal("talk", "Talk to the person in the house.", {"talked": True})
TO_THE_PERSON = [["press", "DOWN"], ["press", "RIGHT"], ["press", "A"]]  # GridWorld: down, right, face the person, talk


def play(tmp_path, monkeypatch, sessions, *, goal=TALK, budgets=Budgets(max_steps=50), **options):
    """Run one trial where session i of the stub follows sessions[i]. Returns (result, run dir, stub dir)."""
    stub = tmp_path / "stub"
    stub.mkdir()
    (stub / "script.json").write_text(json.dumps(sessions))
    monkeypatch.setenv("FAKE_CLAUDE_DIR", str(stub))
    env = GridWorld()
    player = ClaudeCodePlayer(
        notes_path=tmp_path / "notes.md", command=[sys.executable, str(FAKE)], read_progress=env.get_progress, **options
    )
    run_dir = tmp_path / "run"
    (result,) = run(run_dir=run_dir, env=env, player=player, goal=goal, budgets=budgets)
    return result, run_dir, stub


def steps(run_dir):
    lines = (run_dir / "trials/000/steps.jsonl").read_text().splitlines()
    return [json.loads(line) for line in lines]


def replies(stub):
    return [json.loads(line) for line in (stub / "replies.jsonl").read_text().splitlines()]


def test_bridge_exposes_exactly_the_five_tools():
    request = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/list"}) + "\n"
    done = subprocess.run([sys.executable, str(BRIDGE), "--socket", "/nonexistent"], input=request, capture_output=True, text=True)
    tools = json.loads(done.stdout)["result"]["tools"]
    assert sorted(t["name"] for t in tools) == ["get_progress", "notes_read", "notes_write", "observe", "press"]
    assert TOOL_NAMES == [t["name"] for t in tools]


def test_presses_are_logged_by_the_runner_and_goal_met_ends_the_trial(tmp_path, monkeypatch):
    result, run_dir, stub = play(tmp_path, monkeypatch, [{"steps": [["observe"], *TO_THE_PERSON, ["get_progress"]], "cost": 0.1}])
    assert result.success and result.reason == "goal_met" and result.steps == 3
    pressed = [r["decision"]["action"]["key"] for r in steps(run_dir) if r["kind"] == "decision"]
    assert pressed == ["DOWN", "RIGHT", "A"]
    assert steps(run_dir)[-2]["goal_met"] is True
    assert json.loads((stub / "tools.json").read_text()) == TOOL_NAMES
    seen = replies(stub)
    assert seen[0]["images"] == 1 and "Legal buttons" in seen[0]["text"]  # observe: image plus snapshot
    assert "trial is over" in seen[-1]["text"]  # the stub's last press was answered with the stop message


def test_illegal_button_is_refused_and_not_stepped(tmp_path, monkeypatch):
    result, run_dir, stub = play(tmp_path, monkeypatch, [{"steps": [["press", "WARP"], *TO_THE_PERSON]}])
    assert result.steps == 3 and result.success
    assert replies(stub)[0]["error"] and "Legal buttons" in replies(stub)[0]["text"]


def test_notes_persist_across_sessions_with_no_emulator_reset(tmp_path, monkeypatch):
    sessions = [
        {"steps": [["press", "DOWN"], ["notes_write", "went down; person is to the right"]], "cost": 0.1},
        {"steps": [["notes_read"], ["press", "RIGHT"], ["press", "A"]], "cost": 0.1},
    ]
    result, run_dir, stub = play(tmp_path, monkeypatch, sessions)
    assert result.success and result.steps == 3
    assert (tmp_path / "notes.md").read_text() == "went down; person is to the right"
    second = [r for r in replies(stub) if r["session"] == 2][0]
    assert second["text"] == "went down; person is to the right"
    # session 2 started where session 1 left off: no reset record after the first
    assert [r["kind"] for r in steps(run_dir)].count("reset") == 1
    assert len((stub / "argv.jsonl").read_text().splitlines()) == 2


def test_stop_on_step_budget(tmp_path, monkeypatch):
    result, _, _ = play(tmp_path, monkeypatch, [{"steps": [["press", "UP"]] * 10}], budgets=Budgets(max_steps=2))
    assert (result.success, result.reason, result.steps) == (False, "max_steps", 2)


def test_stop_on_wall_clock(tmp_path, monkeypatch):
    sessions = [{"steps": [["sleep", 0.3], ["press", "UP"]] * 20}]
    result, _, _ = play(tmp_path, monkeypatch, sessions, budgets=Budgets(max_steps=50, max_wall_seconds=0.5))
    assert result.reason == "max_wall_seconds" and 0 < result.steps < 20


def test_cost_cap_stops_the_run_and_limits_each_session(tmp_path, monkeypatch):
    sessions = [{"steps": [["press", "UP"], ["press", "DOWN"]], "cost": 0.6}]
    result, run_dir, stub = play(tmp_path, monkeypatch, sessions, max_cost_usd=1.0, session_cost_usd=0.75)
    assert result.reason == "cost_cap" and not result.success
    argvs = [json.loads(line)["argv"] for line in (stub / "argv.jsonl").read_text().splitlines()]
    budgets = [a[a.index("--max-budget-usd") + 1] for a in argvs]
    assert budgets == ["0.7500", "0.4000"]  # the second session gets only what is left
    assert len(argvs) == 2  # no third session after the cap
    last = [r for r in steps(run_dir) if r["kind"] == "decision"][-1]
    assert last["decision"]["trace"]["cost_usd_total"] == pytest.approx(1.2)  # both sessions' reported costs, as read from claude's JSON


def test_default_cost_cap_is_low():
    assert ClaudeCodePlayer(notes_path=Path("n.md")).max_cost_usd == 5.0


def test_sessions_that_never_press_stop_the_run(tmp_path, monkeypatch):
    result, _, stub = play(tmp_path, monkeypatch, [{"steps": [["observe"]]}], max_failed_sessions=2)
    assert result.reason == "sessions_failing" and result.steps == 0
    assert len((stub / "argv.jsonl").read_text().splitlines()) == 2


def test_hung_session_is_killed(tmp_path, monkeypatch):
    result, _, _ = play(tmp_path, monkeypatch, [{"steps": [["sleep", 30]]}], request_timeout=0.5, max_failed_sessions=1)
    assert result.reason == "sessions_failing"


def test_press_limit_ends_the_session_and_a_fresh_one_continues(tmp_path, monkeypatch):
    sessions = [{"steps": TO_THE_PERSON}, {"steps": TO_THE_PERSON[2:]}]
    result, _, stub = play(tmp_path, monkeypatch, sessions, session_presses=2)
    assert result.success and result.steps == 3
    assert "Session limit" in replies(stub)[1]["text"]  # session 1 was told to wrap up after two presses
    assert len((stub / "argv.jsonl").read_text().splitlines()) == 2


def test_chain3_config_builds_the_player():
    from experiments.run import make_model, make_player

    spec = json.loads((Path(__file__).resolve().parents[1] / "experiments/opus/firered_opus_chain3_claude_code.json").read_text())
    Budgets(**spec["budgets"])
    player = make_player(spec["agent"], make_model(spec["model"]))
    assert (player.name, player.model, player.max_cost_usd) == ("claude_code", "opus", 10.0)
    player._server.close()


def test_each_trial_starts_a_fresh_session_with_no_notes(tmp_path, monkeypatch):
    # Trial 0 writes notes, then plays; trial 1 reads its notes first and must find none.
    sessions = [{"steps": [["notes_write", "person is down and right"], *TO_THE_PERSON]}, {"steps": [["notes_read"], *TO_THE_PERSON]}]
    stub = tmp_path / "stub"
    stub.mkdir()
    (stub / "script.json").write_text(json.dumps(sessions))
    monkeypatch.setenv("FAKE_CLAUDE_DIR", str(stub))
    env = GridWorld()
    player = ClaudeCodePlayer(notes_path=tmp_path / "notes.md", command=[sys.executable, str(FAKE)], read_progress=env.get_progress)
    results = run(run_dir=tmp_path / "run", env=env, player=player, goal=TALK, budgets=Budgets(max_steps=50), trials=2)
    assert [(r.success, r.steps) for r in results] == [(True, 3), (True, 3)]
    assert [r["text"] for r in replies(stub) if r["session"] == 2][0] == "(no notes yet)"
    assert (tmp_path / "notes.trial-000.md").read_text() == "person is down and right"  # kept with its trial, not deleted


def test_an_earlier_runs_notes_are_refused(tmp_path):
    (tmp_path / "notes.md").write_text("from last night")
    with pytest.raises(FileExistsError):
        ClaudeCodePlayer(notes_path=tmp_path / "notes.md")

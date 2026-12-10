"""Audit tooling tests: budget enforcer, deterministic trajectory recorder, replay report.

No ROM, no model server: a ScriptedModel and LineWorld stand in for the real ones.
"""

from __future__ import annotations

import json
from pathlib import Path

from agents.models import Message, ModelCall, ScriptedModel
from agents.protocol import Decision, Review, TrialOutcome
from environments.lineworld import LineWorld
from environments.protocol import Press
from evaluation.audit import (
    BudgetedModel,
    BudgetEnforcer,
    TrajectoryRecorder,
    audit_run,
    load_trajectory,
    replay_report,
    state_hash,
)
from evaluation.goals import Goal
from evaluation.runner import Budgets, run

REACH_END = Goal("reach-end", "Walk to the far right.", {"x": 9})


def call(output: str = "RIGHT", prompt: int = 10, completion: int = 5) -> ModelCall:
    return ModelCall("scripted", [{"role": "user", "content": "prompt"}], output, None, prompt, completion, 0.0)


class FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        self.now += 1.0
        return self.now


def test_state_hash_ignores_key_order_and_is_sensitive():
    assert state_hash({"a": 1, "b": [2, 3]}) == state_hash({"b": [2, 3], "a": 1})
    assert state_hash({"a": 1}) != state_hash({"a": 2})
    assert len(state_hash({"a": 1})) == 16


def test_budget_enforcer_reports_each_budget():
    clock = FakeClock()
    enforcer = BudgetEnforcer(Budgets(max_steps=2, max_decisions=4, max_model_calls=3, max_tokens=100, max_wall_seconds=10), clock=clock)
    assert enforcer.stop_reason() == "" and not enforcer.exhausted
    enforcer.record_step()
    assert enforcer.stop_reason() == ""
    enforcer.record_step()
    assert enforcer.stop_reason() == "max_steps"

    enforcer = BudgetEnforcer(Budgets(max_steps=10, max_model_calls=2, max_tokens=100), clock=clock)
    enforcer.record_decision([call(prompt=10, completion=5), call(prompt=10, completion=5)])
    assert enforcer.model_calls == 2 and enforcer.tokens == 30
    assert enforcer.stop_reason() == "max_model_calls"
    enforcer2 = BudgetEnforcer(Budgets(max_steps=10, max_tokens=20), clock=clock)
    enforcer2.record_decision([call(prompt=10, completion=5), call(prompt=10, completion=5)])
    assert enforcer2.stop_reason() == "max_tokens"

    enforcer4 = BudgetEnforcer(Budgets(max_steps=10, max_wall_seconds=5), clock=clock)
    clock.now += 6.0
    assert enforcer4.stop_reason() == "max_wall_seconds"


def test_budget_enforcer_decisions_default_to_twice_steps():
    enforcer = BudgetEnforcer(Budgets(max_steps=2), clock=FakeClock())
    enforcer.record_decision()
    enforcer.record_decision()
    enforcer.record_decision()
    enforcer.record_decision()
    assert enforcer.stop_reason() == "max_decisions"


def test_budgeted_model_enforces_call_and_token_budgets():
    model = ScriptedModel(lambda messages: "RIGHT")
    enforcer = BudgetEnforcer(Budgets(max_steps=100, max_model_calls=2, max_tokens=1000), clock=FakeClock())
    budgeted = BudgetedModel(model, enforcer)
    assert budgeted.model_id == "scripted"
    first = budgeted.chat([Message("user", "one")], think=False)
    assert first.error is None and first.output == "RIGHT"
    second = budgeted.chat([Message("user", "two")], think=False)
    assert second.error is None
    third = budgeted.chat([Message("user", "three")], think=False)
    assert third.error == "budget_exceeded:max_model_calls" and third.output == ""
    assert len(model.calls) == 2  # the refused call never reached the model
    assert enforcer.model_calls == 2

    class TokenModel:
        model_id = "token-model"

        def chat(self, messages, *, think, stop=()):
            return ModelCall(self.model_id, [], "RIGHT", None, 10, 5, 0.0)

    enforcer = BudgetEnforcer(Budgets(max_steps=100, max_tokens=15), clock=FakeClock())
    budgeted = BudgetedModel(TokenModel(), enforcer)
    budgeted.chat([Message("user", "one")], think=False)  # 15 tokens
    refused = budgeted.chat([Message("user", "two")], think=False)
    assert refused.error == "budget_exceeded:max_tokens"


def record_session(path: Path, clock) -> None:
    """One deterministic session: three steps east, one invalid decision, one milestone."""
    with TrajectoryRecorder(path, clock=clock) as recorder:
        recorder.reset({"x": 0}, {"x": 0, "lamp": False})
        recorder.decision(0, Decision(Press("RIGHT"), None, (call("RIGHT"),)), {"x": 0, "lamp": False})
        recorder.step(1, "RIGHT", {"x": 1, "lamp": False}, frames_advanced=1)
        recorder.decision(1, Decision(Press("RIGHT"), None, (call("RIGHT"),)), {"x": 1, "lamp": False})
        recorder.step(2, "RIGHT", {"x": 2, "lamp": False}, frames_advanced=1)
        recorder.milestone("halfway", step=2)
        recorder.decision(2, Decision(None, None, (call("???"),)), {"x": 2, "lamp": False})


def test_trajectory_recorder_writes_hashes_tool_calls_and_timestamps(tmp_path):
    path = tmp_path / "traj.jsonl"
    record_session(path, FakeClock())
    records = load_trajectory(path)
    assert [r["kind"] for r in records] == ["reset", "decision", "step", "decision", "step", "milestone", "decision"]
    assert records[0]["state_hash"] == state_hash({"x": 0, "lamp": False})
    tool_calls = records[1]["tool_calls"]
    assert len(tool_calls) == 1 and tool_calls[0]["output"] == "RIGHT"
    assert tool_calls[0]["prompt_tokens"] == 10 and tool_calls[0]["completion_tokens"] == 5
    assert records[5]["name"] == "halfway" and isinstance(records[5]["timestamp"], float)
    assert records[-1]["invalid"] is True and records[-1]["action"] is None
    assert all("timestamp" in r for r in records)


def test_trajectory_recorder_is_deterministic(tmp_path):
    first, second = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    record_session(first, FakeClock())
    record_session(second, FakeClock())
    assert first.read_bytes() == second.read_bytes()


def test_replay_report_flags_loops_and_wasted_tokens(tmp_path):
    path = tmp_path / "traj.jsonl"
    with TrajectoryRecorder(path, clock=FakeClock()) as recorder:
        recorder.reset({"x": 0}, {"x": 0})
        for step in range(1, 5):  # bounce in place: RIGHT at x=0 never moves, then a LEFT/RIGHT cycle
            action = "RIGHT" if step % 2 else "LEFT"
            before = {"x": 0}
            recorder.decision(step - 1, Decision(Press(action), None, (call(action),)), before)
            recorder.step(step, action, {"x": 0})
        recorder.decision(4, Decision(None, None, (call("???"),)), {"x": 0})
    report = replay_report(load_trajectory(path))
    types = {loop["type"] for loop in report["loops"]}
    assert "repeated_state" in types and "stagnation" in types
    assert report["wasted_tokens"]["invalid_decisions"] == 15
    assert report["wasted_tokens"]["no_change_decisions"] == 4 * 15
    assert report["flags"] == ["loops", "wasted_tokens"]
    assert report["invalid_decisions"] == 1


def test_replay_report_detects_action_cycles(tmp_path):
    path = tmp_path / "traj.jsonl"
    with TrajectoryRecorder(path, clock=FakeClock()) as recorder:
        recorder.reset({}, {"x": 0})
        # walk right, left, right, left: the (state, action) pairs repeat
        states = [{"x": 0}, {"x": 1}, {"x": 0}, {"x": 1}, {"x": 0}, {"x": 1}]
        actions = ["RIGHT", "LEFT", "RIGHT", "LEFT", "RIGHT"]
        for step, action in enumerate(actions, start=1):
            recorder.decision(step - 1, Decision(Press(action), None, (call(action),)), states[step - 1])
            recorder.step(step, action, states[step])
    report = replay_report(load_trajectory(path))
    cycles = [loop for loop in report["loops"] if loop["type"] == "action_cycle"]
    assert cycles and cycles[0]["repeats"] >= 2


def test_replay_report_clean_run_has_no_flags():
    def token_call(step: int) -> dict:
        return {"prompt_tokens": 10, "completion_tokens": 5, "messages": [{"role": "user", "content": f"go {step}"}]}

    records = [
        {"kind": "reset", "step": 0, "progress": {"x": 0}},
        {"kind": "decision", "step": 0, "decision": {"action": {"key": "RIGHT"}, "calls": [token_call(0)]}, "progress": {"x": 1}},
        {"kind": "decision", "step": 1, "decision": {"action": {"key": "RIGHT"}, "calls": [token_call(1)]}, "progress": {"x": 2}},
    ]
    report = replay_report(records)
    assert report["loops"] == [] and report["wasted_tokens"]["total"] == 0 and report["flags"] == []
    assert report["steps"] == 3 and report["decisions"] == 2


class TokenPlayer:
    """Presses RIGHT, charging 15 tokens per decision; each prompt is distinct so a clean
    walk is not flagged as re-asking the same question."""

    name = "token-player"

    def __init__(self) -> None:
        self.turns = 0

    def mechanisms(self):
        return {}

    def start_trial(self, goal: str) -> None:
        pass

    def decide(self, observation, legal_actions):
        self.turns += 1
        call_ = ModelCall("scripted", [{"role": "user", "content": f"turn {self.turns}"}], "RIGHT", None, 10, 5, 0.0)
        return Decision(Press("RIGHT"), None, (call_,))

    def end_trial(self, outcome: TrialOutcome) -> Review:
        return Review()


def test_audit_run_reads_a_runner_trial(tmp_path):
    run_dir = tmp_path / "run"
    results = run(run_dir=run_dir, env=LineWorld(), player=TokenPlayer(), goal=REACH_END, budgets=Budgets(max_steps=50), config={"model": "scripted"})
    assert results[0].success
    report = audit_run(run_dir, trial=0)
    assert report["steps"] == 10  # the reset plus nine presses
    assert report["decisions"] == 9
    assert report["tokens"]["total"] == 9 * 15
    assert report["loops"] == [] and report["flags"] == []
    assert report["outcome"] == {"success": True, "reason": "goal_met", "steps": 9}


def test_audit_run_flags_a_stuck_runner_trial(tmp_path):
    class Stuck:
        name = "stuck"

        def mechanisms(self):
            return {}

        def start_trial(self, goal: str) -> None:
            pass

        def decide(self, observation, legal_actions):
            return Decision(Press("LEFT"), None, (call("LEFT"),))  # x is already 0: nothing ever changes

        def end_trial(self, outcome: TrialOutcome) -> Review:
            return Review()

    run_dir = tmp_path / "run"
    run(run_dir=run_dir, env=LineWorld(), player=Stuck(), goal=REACH_END, budgets=Budgets(max_steps=6))
    report = audit_run(run_dir, trial=0)
    assert any(loop["type"] == "stagnation" for loop in report["loops"])
    assert report["wasted_tokens"]["no_change_decisions"] == 6 * 15
    assert report["outcome"]["success"] is False

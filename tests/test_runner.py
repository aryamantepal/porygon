"""Runner, model client, and LineWorld tests. No ROM, no model server."""

from __future__ import annotations

import ast
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from agents.common import parse_action, render_observation
from agents.models import Message, ModelCall, OllamaChat, ScriptedModel
from agents.protocol import Decision, Review, TrialOutcome
from environments.lineworld import LineWorld, LineWorldConfig
from environments.protocol import Environment, ObservationMode, Press
from evaluation.goals import Goal
from evaluation.runner import Budgets, run

ROOT = Path(__file__).resolve().parents[1]
REACH_END = Goal("reach-end", "Walk to the far right.", {"x": 9})


class Always:
    """A player that presses one key, or returns no action when key is None."""

    name = "always"

    def __init__(self, key: str | None) -> None:
        self.key = key
        self.outcomes: list[TrialOutcome] = []

    def mechanisms(self):
        return {}

    def start_trial(self, goal: str) -> None:
        pass

    def decide(self, observation, legal_actions):
        action = Press(self.key) if self.key else None
        return Decision(action=action, trace=None)

    def end_trial(self, outcome):
        self.outcomes.append(outcome)
        return Review()


def test_lineworld_implements_protocol():
    env = LineWorld()
    assert isinstance(env, Environment)
    first = env.reset()
    assert env.observe() == first
    env.step(Press("RIGHT"))
    assert env.get_progress()["x"] == 1
    assert LineWorld(LineWorldConfig(mode=ObservationMode.VISUAL)).reset().state is None


def test_runner_stops_when_goal_met(tmp_path):
    player = Always("RIGHT")
    results = run(run_dir=tmp_path / "run", env=LineWorld(), player=player, goal=REACH_END, budgets=Budgets(max_steps=50))
    assert results[0].success and results[0].steps == 9 and results[0].reason == "goal_met"
    assert player.outcomes == [TrialOutcome(True, "goal_met", 9)]


class SeveralCalls:
    """One decision of several model calls, then a review with its own calls."""

    name = "several-calls"

    def __init__(self, decision_calls: int, review_calls: int, prompt_tokens: int) -> None:
        self.decision_calls = decision_calls
        self.review_calls = review_calls
        self.prompt_tokens = prompt_tokens
        self.decisions = 0

    def mechanisms(self):
        return {}

    def start_trial(self, goal: str) -> None:
        pass

    def decide(self, observation, legal_actions):
        self.decisions += 1
        calls = tuple(ModelCall("m", [], "", None, self.prompt_tokens, 0, 0.0) for _ in range(self.decision_calls))
        return Decision(Press("RIGHT"), None, calls)

    def end_trial(self, outcome):
        calls = tuple(ModelCall("m", [], "", None, self.prompt_tokens, 0, 0.0) for _ in range(self.review_calls))
        return Review(calls=calls)


def test_call_and_token_caps_let_the_crossing_decision_and_the_review_finish(tmp_path):
    """#49: call and token caps stop the next decision. The one that crossed them, and end_trial, still count."""
    player = SeveralCalls(decision_calls=3, review_calls=2, prompt_tokens=5)
    result = run(
        run_dir=tmp_path / "calls",
        env=LineWorld(),
        player=player,
        goal=REACH_END,
        budgets=Budgets(max_steps=50, max_model_calls=1, max_tokens=1),
    )[0]
    assert player.decisions == 1
    assert result.reason == "max_model_calls"
    assert result.steps == 1 and result.decisions == 1
    assert result.model_calls == 5  # 3 in the decision, 2 in the review
    assert result.prompt_tokens == 25

    tokens = SeveralCalls(decision_calls=1, review_calls=4, prompt_tokens=10)
    token_result = run(
        run_dir=tmp_path / "tokens",
        env=LineWorld(),
        player=tokens,
        goal=REACH_END,
        budgets=Budgets(max_steps=50, max_tokens=1),
    )[0]
    assert tokens.decisions == 1
    assert token_result.reason == "max_tokens"
    assert token_result.model_calls == 5
    assert token_result.prompt_tokens == 50


def test_runner_stops_on_step_budget(tmp_path):
    results = run(run_dir=tmp_path / "run", env=LineWorld(), player=Always("LEFT"), goal=REACH_END, budgets=Budgets(max_steps=5))
    assert not results[0].success and results[0].reason == "max_steps" and results[0].steps == 5


def test_invalid_decisions_press_nothing_and_are_counted(tmp_path):
    results = run(run_dir=tmp_path / "run", env=LineWorld(), player=Always(None), goal=REACH_END, budgets=Budgets(max_steps=5, max_decisions=3))
    assert results[0].steps == 0 and results[0].invalid_decisions == 3 and results[0].reason == "max_decisions"


def test_run_log_replays_on_its_own(tmp_path):
    run_dir = tmp_path / "run"
    run(run_dir=run_dir, env=LineWorld(), player=Always("RIGHT"), goal=REACH_END, budgets=Budgets(max_steps=50), trials=2, config={"model": "none"})
    config = json.loads((run_dir / "config.json").read_text())
    assert config["agent"] == "always" and config["model"] == "none" and config["goal"]["success"] == {"x": 9}
    for trial in ("000", "001"):
        records = [json.loads(line) for line in (run_dir / "trials" / trial / "steps.jsonl").read_text().splitlines()]
        assert records[0]["kind"] == "reset"
        assert records[-2]["goal_met"] is True
        assert records[-1]["kind"] == "trial_end" and records[-1]["success"] is True
        for record in records:
            if "observation" in record:
                assert (run_dir / "trials" / trial / record["observation"]["frame"]).read_bytes().startswith(b"\x89PNG")
    assert json.loads((run_dir / "summary.json").read_text())["successes"] == 2


def test_goal_is_decided_by_progress_not_words():
    assert not REACH_END.is_met({"x": 3})
    assert REACH_END.is_met({"x": 9, "lamp": False})
    assert not Goal("lamp", "Light the lamp.", {"lamp": True}).is_met({"x": 9})


@pytest.mark.parametrize(
    ("text", "label", "expected"),
    [
        ("RIGHT", False, "RIGHT"),
        (" right. ", False, "RIGHT"),
        ("Go RIGHT", False, None),
        ("Thought: go on.\nAction: LEFT", True, "LEFT"),
        ("Action: A\nAction: **RIGHT**", True, "RIGHT"),
        ("Thought: hmm", True, None),
        ("Action: JUMP", True, None),
    ],
)
def test_parse_action(text, label, expected):
    legal = LineWorld().legal_actions()
    action = parse_action(text, legal, require_label=label)
    assert (action.key if action else None) == expected


def test_render_respects_mode():
    text, images = render_observation(LineWorld(LineWorldConfig(mode=ObservationMode.STRUCTURED)).reset())
    assert '"x": 0' in text and images == []
    text, images = render_observation(LineWorld(LineWorldConfig(mode=ObservationMode.VISUAL)).reset())
    assert "State" not in text and images[0].startswith(b"\x89PNG")


def test_ollama_request_shape_and_reply():
    seen = {"seeds": []}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            seen["path"] = self.path
            seen["body"] = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen["seeds"].append(seen["body"]["options"]["seed"])
            reply = json.dumps({"message": {"content": "RIGHT", "thinking": ""}, "prompt_eval_count": 12, "eval_count": 1}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(reply)))
            self.end_headers()
            self.wfile.write(reply)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=lambda: [server.handle_request() for _ in range(2)], daemon=True).start()
    model = OllamaChat("test-model", host=f"http://127.0.0.1:{server.server_port}", seed=7)
    model.chat([Message("user", "go")], think=False)
    call = model.chat([Message("user", "go", images=[b"png"])], think=False)
    server.server_close()
    # a fixed seed would make every trial of a memoryless player identical, even with temperature > 0
    assert seen["seeds"] == [7, 8]
    assert seen["path"] == "/api/chat"
    assert seen["body"]["think"] is False and seen["body"]["stream"] is False
    assert seen["body"]["options"]["num_ctx"] == 16384 and call.context_length == 16384
    assert seen["body"]["messages"][0]["images"] == ["cG5n"]
    assert call.output == "RIGHT" and call.thinking is None and call.prompt_tokens == 12
    assert call.messages[0]["images"] == 1


def test_ollama_failure_is_logged_not_raised():
    call = OllamaChat("m", host="http://127.0.0.1:9", timeout_seconds=1).chat([Message("user", "go")], think=False)
    assert call.error and call.output == ""


def test_scripted_model_records_calls():
    model = ScriptedModel(lambda messages: "A")
    model.chat([Message("user", "hi")], think=False)
    assert model.calls[0].output == "A"


def test_agents_and_evaluation_import_no_game():
    forbidden = ("environments.pokemon_firered", "mgba")
    for package in ("agents", "evaluation"):
        for path in (ROOT / package).rglob("*.py"):
            for node in ast.walk(ast.parse(path.read_text())):
                names = []
                if isinstance(node, ast.Import):
                    names = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom):
                    names = [node.module or ""]
                for name in names:
                    assert not name.startswith(forbidden), f"{path} imports {name}"


def test_run_config_hashes_the_files_it_starts_from(tmp_path):
    import hashlib

    from experiments.run import file_hashes

    state = tmp_path / "start.state"
    state.write_bytes(b"saved")
    spec = {"environment": {"rom": str(tmp_path / "missing.gba"), "state": str(state)}, "agent": {"name": "direct"}}
    assert file_hashes(spec) == {str(tmp_path / "missing.gba"): None, str(state): hashlib.sha256(b"saved").hexdigest()}


def test_run_config_records_the_code_version():
    from experiments.run import code_version

    version = code_version()
    assert set(version) == {"commit", "dirty"}


def test_run_config_records_the_adapter_version():
    from environments.pokemon_firered import ADAPTER_VERSION
    from experiments.run import adapter_version

    assert adapter_version({"environment": {"name": "firered"}}) == {"name": "firered", "version": ADAPTER_VERSION}
    assert adapter_version({"environment": {"name": "gridworld"}}) is None


def test_results_report_efficiency_over_successful_trials_only(tmp_path):
    from evaluation.results import summarize, table

    run(run_dir=tmp_path / "won", env=LineWorld(), player=Always("RIGHT"), goal=REACH_END, budgets=Budgets(max_steps=20), trials=2)
    run(run_dir=tmp_path / "lost", env=LineWorld(), player=Always("LEFT"), goal=REACH_END, budgets=Budgets(max_steps=5))
    won, lost = summarize(tmp_path / "won"), summarize(tmp_path / "lost")
    assert (won["successes"], won["trials"], won["presses_to_goal"]) == (2, 2, 9)
    assert won["frames_to_goal"] > 0
    assert (lost["successes"], lost["presses_to_goal"]) == (0, None)
    assert "| won | 2/2 | 9 |" in table([won, lost])


def test_summary_reports_cost_to_goal_over_successful_trials(tmp_path):
    run(run_dir=tmp_path / "won", env=LineWorld(), player=Always("RIGHT"), goal=REACH_END, budgets=Budgets(max_steps=20), trials=2)
    summary = json.loads((tmp_path / "won" / "summary.json").read_text())
    assert summary["to_goal"]["presses"] == 9 and summary["to_goal"]["frames"] > 0
    outcome = json.loads((tmp_path / "won" / "trials/000/outcome.json").read_text())
    assert outcome["frames"] == summary["to_goal"]["frames"]
    run(run_dir=tmp_path / "lost", env=LineWorld(), player=Always("LEFT"), goal=REACH_END, budgets=Budgets(max_steps=3))
    assert json.loads((tmp_path / "lost" / "summary.json").read_text())["to_goal"]["presses"] is None


def test_the_runner_logs_what_an_adapter_did_beyond_the_action(tmp_path):
    import dataclasses

    class Waiting(LineWorld):
        def step(self, action):
            return dataclasses.replace(super().step(action), info={"input_wait_frames": 7})

    run(run_dir=tmp_path / "run", env=Waiting(), player=Always("RIGHT"), goal=REACH_END, budgets=Budgets(max_steps=2))
    records = [json.loads(line) for line in (tmp_path / "run/trials/000/steps.jsonl").read_text().splitlines()]
    assert [r["step_info"] for r in records if r["kind"] == "decision" and "step_info" in r] == [{"input_wait_frames": 7}] * 2


class Unavailable(Always):
    """Every call fails, as when a plan's usage limit is hit."""

    def decide(self, observation, legal_actions):
        from agents.models import ModelCall
        from agents.protocol import Decision

        return Decision(None, None, [ModelCall("m", [], "", None, None, None, 0.0, error="limit")])


def test_runner_stops_when_the_model_is_unavailable(tmp_path):
    budgets = Budgets(max_steps=50, max_error_streak=3)
    results = run(run_dir=tmp_path / "run", env=LineWorld(), player=Unavailable(None), goal=REACH_END, budgets=budgets)
    assert (results[0].reason, results[0].decisions) == ("model_unavailable", 3)


class Flaky(Always):
    """Failed model calls with call-free decisions between them, as while a tool keeps pressing."""

    def __init__(self):
        super().__init__("RIGHT")
        self.turn = 0

    def decide(self, observation, legal_actions):
        from agents.models import ModelCall
        from agents.protocol import Decision
        from environments.protocol import Press

        self.turn += 1
        if self.turn % 2:
            return Decision(None, None, [ModelCall("m", [], "", None, None, None, 0.0, error="limit")])
        return Decision(Press("LEFT"), None, [])


def test_call_free_decisions_do_not_reset_the_error_streak(tmp_path):
    import pytest

    results = run(run_dir=tmp_path / "run", env=LineWorld(), player=Flaky(), goal=REACH_END, budgets=Budgets(max_steps=50, max_error_streak=3))
    assert results[0].reason == "model_unavailable"
    with pytest.raises(ValueError):
        Budgets(max_steps=5, max_error_streak=0)


def test_a_goal_can_name_one_key_of_a_nested_progress_mapping():
    from evaluation.reward import ProgressReward

    goal = Goal("parcel", "Deliver it.", {"events": {"parcel_delivered": True}})
    before, after = {"events": {"got_starter": True, "parcel_delivered": False}}, {"events": {"got_starter": True, "parcel_delivered": True}}
    assert not goal.is_met(before) and goal.is_met(after)
    assert not goal.is_met({}) and not goal.is_met({"events": True}) and not goal.is_met({"events": {"got_starter": True}})
    scored = ProgressReward(goal)(before, after)  # the reward sees the nested key as one gained key, as it does a flat one
    assert (scored.gained, scored.lost, scored.goal_met) == (("events",), (), True)


class LockedLine(LineWorld):
    """LineWorld whose first `locked` steps say input is locked; WAIT presses nothing."""

    KEYS = (*LineWorld.KEYS, "WAIT")

    def __init__(self, locked: int) -> None:
        super().__init__(LineWorldConfig(mode=ObservationMode.STRUCTURED))
        self.locked = locked
        self.steps = 0

    def reset(self):
        self.steps = 0
        return super().reset()

    def step(self, action):
        self.steps += 1
        if action.key == "WAIT":
            self._frames += 1
            return StepResultFor(self.observe(), action)
        return super().step(action)

    def _state(self):
        return {**super()._state(), "context": "busy" if self.steps < self.locked else "overworld", "controls": {"wait": "WAIT"}}


def StepResultFor(observation, action):
    from environments.protocol import StepResult

    return StepResult(observation, action, frames_advanced=1, wall_seconds=0.0)


def test_auto_wait_presses_wait_while_locked_and_logs_it(tmp_path):
    player = Always("RIGHT")
    results = run(run_dir=tmp_path / "run", env=LockedLine(locked=3), player=player, goal=REACH_END, budgets=Budgets(max_steps=50), auto_wait=10)
    assert results[0].success and results[0].auto_waits == 3 and results[0].steps == 12 and results[0].decisions == 9
    lines = [json.loads(line) for line in (tmp_path / "run/trials/000/steps.jsonl").open()]
    assert [line["kind"] for line in lines[1:4]] == ["auto_wait"] * 3
    assert lines[1]["expansion"] == [{"key": "WAIT", "hold_frames": None}]
    assert json.loads((tmp_path / "run/config.json").read_text())["auto_wait"] == 10


def test_auto_wait_hands_back_to_the_player_past_its_cap(tmp_path):
    results = run(run_dir=tmp_path / "run", env=LockedLine(locked=5), player=Always("RIGHT"), goal=REACH_END, budgets=Budgets(max_steps=50), auto_wait=2)
    assert results[0].auto_waits == 2 and results[0].decisions == 9


def test_auto_wait_is_off_by_default(tmp_path):
    results = run(run_dir=tmp_path / "run", env=LockedLine(locked=3), player=Always("RIGHT"), goal=REACH_END, budgets=Budgets(max_steps=50))
    assert results[0].auto_waits is None and results[0].steps == 9

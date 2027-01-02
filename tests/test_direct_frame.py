from __future__ import annotations

import json

import pytest

from agents.direct import FramePolicy, RandomButtons
from agents.direct.frame import parse_answer, upscale
from agents.models import ScriptedModel
from environments.lineworld import LineWorld, LineWorldConfig
from environments.protocol import Frame, ObservationMode
from evaluation.goals import Goal
from evaluation.runner import Budgets, run

GOAL = Goal("reach-end", "Walk to the far right.", {"x": 9})


def visual() -> LineWorld:
    return LineWorld(LineWorldConfig(mode=ObservationMode.VISUAL))


def test_one_call_with_the_frame_and_no_history(tmp_path):
    model = ScriptedModel(lambda messages: "<answer>RIGHT</answer>")
    results = run(run_dir=tmp_path / "run", env=visual(), player=FramePolicy(model), goal=GOAL, budgets=Budgets(max_steps=20))
    assert results[0].success and results[0].model_calls == 9
    for call in model.calls:
        assert [m["role"] for m in call.messages] == ["system", "user"]
        assert call.messages[1]["images"] == 1 and "State" not in call.messages[1]["content"]


def test_the_prompt_is_the_training_prompt():
    from training.vlm_data import vlm_record

    env, model = visual(), ScriptedModel(lambda messages: "<answer>RIGHT</answer>")
    player = FramePolicy(model)
    player.start_trial(GOAL.text)
    legal = env.legal_actions()
    player.decide(env.reset(), legal)
    pair = {"presses": [{"key": "RIGHT"}], "legal_actions": [a.key for a in legal], "frame": "f.png", "step": 0}
    system, user, _ = vlm_record(pair, GOAL)["messages"]
    sent = model.calls[0].messages
    assert (sent[0]["content"], sent[1]["content"]) == (system["content"], user["content"][1]["text"])


def test_an_answer_that_is_missing_or_not_legal_is_invalid():
    assert parse_answer("<answer> right </answer>", ["RIGHT"]) == "RIGHT"
    assert parse_answer("RIGHT", ["RIGHT"]) is None
    assert parse_answer("<answer>JUMP</answer>", ["RIGHT"]) is None


def test_upscale_repeats_each_pixel():
    a, b = b"\x01\x02\x03\xff", b"\x04\x05\x06\xff"
    big = upscale(Frame(2, 1, a + b), 2)
    assert (big.width, big.height, big.rgba) == (4, 2, (a * 2 + b * 2) * 2)


def test_a_snapshot_without_a_frame_is_refused():
    env = LineWorld(LineWorldConfig(mode=ObservationMode.STRUCTURED))
    with pytest.raises(ValueError, match="needs a frame"):
        FramePolicy(ScriptedModel(lambda messages: "")).decide(env.reset(), env.legal_actions())


def test_random_buttons_replay_from_their_seed():
    env = visual()
    seen, legal = env.reset(), env.legal_actions()

    def presses(seed):
        player = RandomButtons(seed)
        return [player.decide(seen, legal).action for _ in range(20)]

    assert presses(3) == presses(3) != presses(4)
    assert set(presses(3)) <= set(legal)


class HiddenLock(LineWorld):
    """Visual only, with its first three steps locked: only `input_state` says so."""

    KEYS = (*LineWorld.KEYS, "WAIT")
    waited = 0

    def input_state(self):
        return {"context": "busy" if self.waited < 3 else "overworld", "controls": {"wait": "WAIT"}}

    def step(self, action):
        if action.key != "WAIT":
            return super().step(action)
        self.waited += 1
        from environments.protocol import StepResult

        return StepResult(self.observe(), action, frames_advanced=1, wall_seconds=0.0)


def test_auto_wait_works_in_visual_mode_without_showing_the_state(tmp_path):
    model = ScriptedModel(lambda messages: "<answer>RIGHT</answer>")
    env = HiddenLock(LineWorldConfig(mode=ObservationMode.VISUAL))
    results = run(run_dir=tmp_path / "run", env=env, player=FramePolicy(model), goal=GOAL, budgets=Budgets(max_steps=50), auto_wait=10)
    assert results[0].success and results[0].auto_waits == 3 and results[0].decisions == 9
    assert all("busy" not in json.dumps(call.messages) for call in model.calls)

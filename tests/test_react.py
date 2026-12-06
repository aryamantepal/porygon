from __future__ import annotations

import json

from agents.models import ScriptedModel
from agents.react import ReAct
from environments.lineworld import LineWorld
from evaluation.goals import Goal
from evaluation.runner import Budgets, run

GOAL = Goal("reach-end", "Walk to the far right.", {"x": 9})


def test_thought_and_action_each_turn(tmp_path):
    model = ScriptedModel(lambda messages: " The end is to the right.\nAction 1: RIGHT")
    run_dir = tmp_path / "run"
    results = run(run_dir=run_dir, env=LineWorld(), player=ReAct(model), goal=GOAL, budgets=Budgets(max_steps=20))
    assert results[0].success and results[0].model_calls == 9
    record = json.loads((run_dir / "trials/000/steps.jsonl").read_text().splitlines()[1])
    assert record["decision"]["trace"]["thought"] == "The end is to the right."
    assert record["decision"]["trace"]["action_retry"] is False


def test_history_carries_earlier_turns():
    model = ScriptedModel(lambda messages: "Keep going.\nAction: RIGHT")
    player = ReAct(model)
    env = LineWorld()
    player.start_trial(GOAL.text)
    observation = env.reset()
    for _ in range(3):
        decision = player.decide(observation, env.legal_actions())
        observation = env.step(decision.action).observation
    last = model.calls[-1].messages[1]["content"]
    assert "Observation 1:" in last and "Thought 1: Keep going." in last and "Action 2: RIGHT" in last
    assert last.rstrip().endswith("Thought 4:") is False and last.rstrip().endswith("Thought 3:")


def test_history_is_trimmed():
    model = ScriptedModel(lambda messages: "x\nAction: LEFT")
    player = ReAct(model, history_turns=2)
    env = LineWorld()
    player.start_trial(GOAL.text)
    observation = env.reset()
    for _ in range(5):
        observation = env.step(player.decide(observation, env.legal_actions()).action).observation
    last = model.calls[-1].messages[1]["content"]
    assert "(2 earlier turns omitted)" in last and "Thought 2:" not in last and "Thought 3: x" in last


def test_missing_action_triggers_one_action_only_call():
    replies = iter(["I should go right.", "RIGHT"])
    model = ScriptedModel(lambda messages: next(replies))
    player = ReAct(model)
    env = LineWorld()
    player.start_trial(GOAL.text)
    decision = player.decide(env.reset(), env.legal_actions())
    assert decision.action.key == "RIGHT" and len(decision.calls) == 2
    assert decision.trace["thought"] == "I should go right." and decision.trace["action_retry"] is True
    assert model.calls[1].messages[1]["content"].endswith("Thought 1: I should go right.\nAction 1:")


def test_invalid_action_is_recorded_in_history():
    replies = iter(["Jump!\nAction: JUMP", "JUMP", "Go.\nAction: RIGHT"])
    model = ScriptedModel(lambda messages: next(replies))
    player = ReAct(model, retry_illegal_action=True)
    env = LineWorld()
    player.start_trial(GOAL.text)
    observation = env.reset()
    assert player.decide(observation, env.legal_actions()).action is None
    player.decide(observation, env.legal_actions())
    assert "Action 1: JUMP" in model.calls[-1].messages[1]["content"] and "Invalid action: 'JUMP' is not a legal action" in model.calls[-1].messages[1]["content"]


def test_action_label_must_start_a_line():
    from agents.react.player import _split

    thought, action = _split("Thought 1: the best action: head for the stairs.\nAction 1: DOWN")
    assert action == "DOWN" and "head for the stairs" in thought


def test_illegal_action_is_invalid_without_a_retry_by_default():
    model = ScriptedModel(lambda messages: "Run away.\nAction 1: RUN")
    player = ReAct(model)
    env = LineWorld()
    player.start_trial(GOAL.text)
    decision = player.decide(env.reset(), env.legal_actions())
    assert decision.action is None and len(decision.calls) == 1 and decision.trace["action_retry"] is False
    assert decision.trace["thought"] == "Run away." and player.mechanisms()["retry_illegal_action"] is False


def test_illegal_action_gets_one_retry_naming_the_legal_ones():
    replies = iter(["Run away.\nAction 1: RUN", "RIGHT"])
    model = ScriptedModel(lambda messages: next(replies))
    player = ReAct(model, retry_illegal_action=True)
    env = LineWorld()
    player.start_trial(GOAL.text)
    decision = player.decide(env.reset(), env.legal_actions())
    assert decision.action.key == "RIGHT" and decision.trace["action_retry"] is True
    retry_prompt = model.calls[1].messages[1]["content"]
    assert "'RUN' is not a legal action" in retry_prompt and retry_prompt.endswith("Action 1:")
    assert player.mechanisms()["retry_illegal_action"] is True


def test_goal_status_says_the_goal_is_not_met_only_when_on():
    from experiments.run import make_player

    for on in (False, True):
        model = ScriptedModel(lambda messages: "Go.\nAction 1: RIGHT")
        player = make_player({"name": "reflexion", "goal_status": on}, model)
        env = LineWorld()
        player.start_trial(GOAL.text)
        player.decide(env.reset(), env.legal_actions())
        assert ("Goal status: not met yet" in model.calls[0].messages[1]["content"]) is on
        assert player.mechanisms()["goal_status"] is on


def test_reasoning_label_renames_every_thought_line():
    model = ScriptedModel(lambda messages: "Plan 9: go right.\nAction: RIGHT")
    player = ReAct(model, reasoning_label="Plan")
    env = LineWorld()
    player.start_trial(GOAL.text)
    observation = env.reset()
    for _ in range(3):
        decision = player.decide(observation, env.legal_actions())
        observation = env.step(decision.action).observation
    sent = "\n".join(message["content"] for call in model.calls for message in call.messages)
    assert "Thought" not in sent
    last = model.calls[-1].messages[1]["content"]
    assert "Plan 1: go right." in last and last.rstrip().endswith("Plan 3:")
    assert decision.trace["thought"] == "go right."


def test_reasoning_label_must_be_one_word():
    import pytest

    for bad in ("", "Action", "My plan", "Plan:"):
        with pytest.raises(ValueError):
            ReAct(ScriptedModel(lambda messages: ""), reasoning_label=bad)

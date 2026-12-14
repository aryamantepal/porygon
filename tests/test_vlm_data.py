"""VLM records from screen-action pairs (#98): filters, goal labels, split, reply format. No ROM, no frames."""

from __future__ import annotations

import json
from pathlib import Path

from evaluation.goals import Chain, Goal, Level
from training.vlm_data import parse_answer, reply_text, select, summarize

CHAIN = Chain("toy", (Level(Goal("leave", "Leave the house.", {"outside": True})),
                      Level(Goal("route", "Reach Route 1.", {"route": True}))))
LEGAL = ["UP", "DOWN", "LEFT", "RIGHT", "A", "B", "WAIT"]


def pair(step, key="UP", *, x=None, context="overworld", progress=None, frame=True, presses=None, battle=None):
    state = {"context": context, "x": step if x is None else x}
    if battle is not None:
        state["battle"] = battle
    return {
        "step": step, "frame": f"frames/{step:06d}.png" if frame else None, "state": state, "legal_actions": LEGAL,
        "presses": presses or [{"key": key, "hold_frames": 8}], "progress": progress or {"outside": False, "route": False},
    }


def test_record_shows_frame_goal_and_legal_actions_not_the_snapshot():
    train, heldout, dropped = select([pair(0, "RIGHT")], CHAIN, holdout_from=100)
    (record,) = train
    system, user, assistant = record["messages"]
    assert user["content"][0] == {"type": "image", "image": "frames/000000.png"}
    text = user["content"][1]["text"]
    assert "Goal: Leave the house." in text and "RIGHT" in text
    assert '"context"' not in text  # the structured snapshot is never shown
    assert assistant["content"] == "<answer>RIGHT</answer>"
    assert record["task_id"] == "leave" and not heldout and not dropped


def test_goal_moves_to_the_next_level_after_the_milestone():
    done = {"outside": True, "route": False}
    pairs = [pair(0), pair(1, progress=done), pair(2, progress=done)]
    train, _, _ = select(pairs, CHAIN, holdout_from=100)
    assert [r["task_id"] for r in train] == ["leave", "leave", "route"]


def test_filters_match_the_text_data():
    pairs = [
        pair(0, x=0),  # no-op: the next snapshot is identical
        pair(1, x=0),
        pair(2, context="busy"),  # input locked
        pair(3, context="battle", battle={"input_ready": False}),  # input locked
        pair(4, presses=[{"key": "UP", "hold_frames": 8}, {"key": "UP", "hold_frames": 8}]),  # navigator expansion
        pair(5, frame=False),
        pair(6, progress={"outside": True, "route": True}),
        pair(7, progress={"outside": True, "route": True}),  # route met here: the last level's step
        pair(8, progress={"outside": True, "route": True}),  # after the last level
    ]
    train, heldout, dropped = select(pairs, CHAIN, holdout_from=100)
    assert [r["step"] for r in train] == [1, 6, 7]
    assert [r["task_id"] for r in train] == ["leave", "leave", "route"]
    assert dropped == {"noop": 1, "locked": 2, "expansion": 1, "no_frame": 1, "after_last_level": 1}
    kept, _, _ = select(pairs, CHAIN, holdout_from=100, keep_locked=True, keep_noops=True)
    assert [r["step"] for r in kept] == [0, 1, 2, 3, 6, 7]


def test_held_out_by_step():
    train, heldout, _ = select([pair(s) for s in range(5)], CHAIN, holdout_from=3)
    assert [r["step"] for r in train] == [0, 1, 2] and [r["step"] for r in heldout] == [3, 4]


def test_tagged_reply_needs_a_teacher_label_and_keeps_the_action():
    teacher = {0: {"step": 0, "perception": "A door below.", "reasoning": "Go down to leave."}}
    train, _, dropped = select([pair(0, "DOWN"), pair(1)], CHAIN, holdout_from=100, tagged=True, teacher=teacher)
    (record,) = train
    assert record["messages"][-1]["content"] == (
        "<perception>A door below.</perception><reasoning>Go down to leave.</reasoning><answer>DOWN</answer>")
    assert record["teacher"] and dropped == {"no_teacher": 1}


def test_parse_answer_round_trips_and_rejects_illegal():
    assert parse_answer(reply_text("A"), LEGAL) == "A"
    assert parse_answer(reply_text("UP", {"perception": "p", "reasoning": "r"}), LEGAL) == "UP"
    assert parse_answer("<answer> left </answer>", LEGAL) == "LEFT"
    assert parse_answer("<answer>SELECT</answer>", LEGAL) is None
    assert parse_answer("UP", LEGAL) is None


def test_summary_majority_baseline():
    train, heldout, dropped = select([pair(0, "UP"), pair(1, "UP"), pair(2, "A"), pair(3, "UP"), pair(4, "A")],
                                     CHAIN, holdout_from=3)
    summary = summarize(train, heldout, dropped, {"holdout_from": 3})
    assert summary["majority_action"] == "UP" and summary["majority_heldout_accuracy"] == 0.5


def test_config_names_the_text_data_labels_and_split():
    config = json.loads(Path("experiments/rl40/vlm_data_qwen3vl8b.json").read_text())
    assert Path(config["labels"]).is_file()
    assert config["holdout_from"] == 8334 and config["reply"] in {"answer", "tagged"}

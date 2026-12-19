"""Checkpoint and resume: a run that was cut off and resumed is the run that was never cut off."""

from __future__ import annotations

import json
import os
import zlib
from pathlib import Path

import pytest

from agents.models import Message, ModelCall, loggable
from agents.react import ReAct
from agents.reflexion import Reflexion
from environments.lineworld import LineWorld
from environments.pokemon_firered import FireRedConfig, FireRedEnv
from environments.protocol import ObservationMode
from evaluation.goals import Goal
from evaluation.ladder import Ladder
from evaluation.runner import Budgets, run
from tests.fake_gba import FakeGBA

ROM, STATE = os.environ.get("PORYGON_ROM"), os.environ.get("PORYGON_STATE")
KEYS = ("RIGHT", "DOWN", "LEFT", "UP", "A", "B", "WAIT", "RUN")  # RUN is not legal: an invalid turn
GOAL = Goal("end", "Finish the game.", {"events": {"champion": True}})
LADDER = Ladder("l", (Goal("started", "", {"party_count": 0}), Goal("downstairs", "", {"map": [4, 0]}), GOAL))


class Scripted:
    """Answers from the whole prompt, so a turn or a note lost on resume changes the play. `down` holds the calls that fail; `die` kills the process."""

    model_id = "scripted"

    def __init__(self, down=(), die=None) -> None:
        self.down, self.die, self.made = set(down), die, 0

    def chat(self, messages: list[Message], *, think, stop=()) -> ModelCall:
        self.made += 1
        if self.made == self.die:
            raise KeyboardInterrupt
        if self.made in self.down:
            return ModelCall(self.model_id, loggable(messages), "", None, None, None, 0.0, error="HTTP 502")
        pick = KEYS[zlib.crc32(messages[-1].content.encode()) % len(KEYS)]
        return ModelCall(self.model_id, loggable(messages), f"Plan: press {pick}.\nAction: {pick}", None, 100, 10, 0.0)


def fake_env(tmp_path: Path) -> FireRedEnv:
    state = tmp_path / "start.state"
    env = FireRedEnv(FireRedConfig(Path("unused.gba"), state, ObservationMode.STRUCTURED, events=False), make_emulator=FakeGBA)
    if not state.exists():
        env.save(state)
    return env


def rom_env(tmp_path: Path) -> FireRedEnv:
    return FireRedEnv(FireRedConfig(Path(ROM), Path(STATE), ObservationMode.STRUCTURED, door_kinds=True, events=False))


def play(run_dir: Path, env, model, *, steps: int, resume: bool = False, config=None, streak=2):
    player = ReAct(model, history_turns=3, reasoning_label="Plan")
    return run(
        run_dir=run_dir, env=env, player=player, goal=GOAL, budgets=Budgets(max_steps=steps, max_error_streak=streak),
        config=config, milestones=LADDER, checkpoint=True, resume=resume,
    )[0]


def log(run_dir: Path) -> list[dict]:
    return [json.loads(line) for line in (run_dir / "trials/000/steps.jsonl").read_text().splitlines()]


def course(run_dir: Path) -> list[dict]:
    """The log without clocks and without the marks resuming leaves."""
    records = [r for r in log(run_dir) if r["kind"] not in ("resume", "trial_end")]
    return [{k: v for k, v in r.items() if k not in ("decision_seconds", "step_seconds")} for r in records]


def counts(result) -> dict:
    return {k: v for k, v in vars(result).items() if k != "wall_seconds"}


@pytest.mark.parametrize("make_env", [fake_env, pytest.param(rom_env, marks=pytest.mark.skipif(not (ROM and STATE), reason="needs PORYGON_ROM and PORYGON_STATE"))])
def test_a_killed_run_resumed_by_a_new_process_matches_one_that_was_never_cut(tmp_path, make_env):
    whole = play(tmp_path / "whole", make_env(tmp_path), Scripted(), steps=40)
    with pytest.raises(KeyboardInterrupt):
        play(tmp_path / "cut", make_env(tmp_path), Scripted(die=14), steps=40)
    with pytest.raises(KeyboardInterrupt):
        play(tmp_path / "cut", make_env(tmp_path), Scripted(die=9), steps=40, resume=True)
    resumed = play(tmp_path / "cut", make_env(tmp_path), Scripted(), steps=40, resume=True)
    assert course(tmp_path / "cut") == course(tmp_path / "whole")
    assert counts(resumed) == counts(whole) and resumed.invalid_decisions > 0
    assert [r["kind"] for r in log(tmp_path / "cut")].count("resume") == 2


def test_an_outage_leaves_no_trace_in_the_resumed_trial(tmp_path):
    whole = play(tmp_path / "whole", fake_env(tmp_path), Scripted(), steps=30)
    stopped = play(tmp_path / "cut", fake_env(tmp_path), Scripted(down=range(13, 99)), steps=30)
    assert stopped.reason == "model_unavailable"
    resumed = play(tmp_path / "cut", fake_env(tmp_path), Scripted(), steps=30, resume=True)
    assert course(tmp_path / "cut") == course(tmp_path / "whole") and counts(resumed) == counts(whole)
    discarded = next(r for r in log(tmp_path / "cut") if r["kind"] == "resume")["discarded"]
    assert discarded["model_calls"] == discarded["failed_calls"] == 4 and discarded["prompt_tokens"] == 0
    kept = (tmp_path / "cut/trials/000/discarded.jsonl").read_text().splitlines()
    assert len(kept) == discarded["records"] and json.loads(kept[-1])["reason"] == "model_unavailable"


def test_a_record_cut_off_mid_write_is_set_aside(tmp_path):
    play(tmp_path / "run", fake_env(tmp_path), Scripted(), steps=5)
    with (tmp_path / "run/trials/000/steps.jsonl").open("a") as steps:
        steps.write('{"kind": "decision", "step": 6, "deci')
    assert play(tmp_path / "run", fake_env(tmp_path), Scripted(), steps=9, resume=True).steps == 9  # a larger budget may carry a stopped run on
    assert [r["step"] for r in log(tmp_path / "run") if r["kind"] == "decision" and not r.get("invalid")] == list(range(1, 10))


def test_only_the_same_run_resumes_and_only_what_can_be_saved_is_checkpointed(tmp_path):
    play(tmp_path / "run", fake_env(tmp_path), Scripted(), steps=3, config={"model": {"id": "a"}})
    with pytest.raises(ValueError, match="different model"):
        play(tmp_path / "run", fake_env(tmp_path), Scripted(), steps=3, config={"model": {"id": "b"}}, resume=True)
    goal, budgets = Goal("g", "Go.", {"x": 9}), Budgets(max_steps=1)
    with pytest.raises(ValueError, match="LineWorld"):
        run(run_dir=tmp_path / "x", env=LineWorld(), player=ReAct(Scripted()), goal=goal, budgets=budgets, checkpoint=True)
    for player in (ReAct(Scripted(), action_interface="tools"), Reflexion(Scripted())):
        with pytest.raises(ValueError, match="buttons interface"):
            run(run_dir=tmp_path / "x", env=fake_env(tmp_path), player=player, goal=goal, budgets=budgets, checkpoint=True)
    assert not (tmp_path / "x").exists()

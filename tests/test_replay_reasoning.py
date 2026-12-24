"""Reflexion's reflections and Voyager's skill source in the replay bundle and the text trace (#104)."""

from __future__ import annotations

import json

from agents.reflexion import Reflexion
from agents.voyager import Voyager
from environments.lineworld import LineWorld
from evaluation import trace
from evaluation.replay_export import VERSION, export_replay
from evaluation.runner import Budgets, run
from tests.test_reflexion import GOAL
from tests.test_reflexion import scripted as reflexion_model
from tests.test_voyager import LAMP
from tests.test_voyager import scripted as voyager_model

PLAN = "Plan: I walked left into the wall. Press RIGHT every turn."
WALK = "skill walk_right\nuntil x == 9 (max 12):\n  RIGHT"
LIGHT = "skill light_lamp\ncall walk_right\nA"


def play(run_dir, player, goal, steps, trials=1):
    run(run_dir=run_dir, env=LineWorld(), player=player, goal=goal, budgets=Budgets(max_steps=steps), trials=trials)
    return run_dir


def read(run_dir, trial=0):
    return [json.loads(line) for line in (run_dir / f"trials/{trial:03d}/steps.jsonl").read_text().splitlines()]


def text_trace(run_dir, trial=0):
    return "\n".join(trace.describe(read(run_dir, trial), 0, trace.reflections_through(run_dir, trial)))


def test_reflections_round_trip(tmp_path):
    run_dir = play(tmp_path / "run", Reflexion(reflexion_model()), GOAL, steps=12, trials=2)
    r0 = {"id": "r0", "written_after_trial": 0, "failure": "max_steps after 12 steps", "text": PLAN}

    failed = export_replay(run_dir, trial=0, out_dir=tmp_path / "failed")
    assert failed["run"]["reflections"] == [r0] and failed["run"]["reflections_enabled"] is True
    assert all(step["reflections"] == [] for step in failed["steps"])

    retry = export_replay(run_dir, trial=1, out_dir=tmp_path / "retry")
    assert retry["run"]["reflections"] == [r0]
    assert all(step["reflections"] == ["r0"] for step in retry["steps"])
    assert retry["version"] == VERSION == 1
    raw = (tmp_path / "retry/replay.json").read_text()
    assert json.loads(raw) == retry and raw.count(PLAN) == 1
    assert "STATUS: FAIL" not in raw  # the reflection prompt stays out

    assert f"reflection r0 written (trial 0, max_steps after 12 steps)\n       | {PLAN}" in text_trace(run_dir, 0)
    assert text_trace(run_dir, 1).count("reflection r0 in context") == 1


def test_reflections_off_exports_as_off(tmp_path):
    run_dir = play(tmp_path / "run", Reflexion(reflexion_model(), reflections=False), GOAL, steps=3)
    meta = export_replay(run_dir, out_dir=tmp_path / "out")["run"]
    assert meta["reflections_enabled"] is False and meta["reflections"] == []


def test_a_reflection_whose_trial_log_is_gone_keeps_its_id(tmp_path):
    run_dir = play(tmp_path / "run", Reflexion(reflexion_model()), GOAL, steps=12, trials=2)
    (run_dir / "trials/000/steps.jsonl").unlink()
    payload = export_replay(run_dir, trial=1, out_dir=tmp_path / "out")
    assert payload["steps"][0]["reflections"] == ["r0"] and payload["run"]["reflections"] == []
    assert "not in this run's logs" in text_trace(run_dir, 1)


def test_skill_source_round_trips_with_the_library_skills_it_calls(tmp_path):
    run_dir = play(tmp_path / "run", Voyager(voyager_model()), LAMP, steps=40)
    payload = export_replay(run_dir, out_dir=tmp_path / "out")
    assert json.loads((tmp_path / "out/replay.json").read_text()) == payload
    assert payload["run"]["programs"] == [
        {"name": "walk_right", "attempt": 1, "source": WALK},
        {"name": "light_lamp", "attempt": 1, "source": LIGHT, "calls": {"walk_right": WALK}},
    ]
    steps = payload["steps"]
    assert [s["i"] for s in steps if "programs_written" in s] == [0, len(steps) - 1]
    assert [s["program_running"] for s in steps] == [0] * (len(steps) - 1) + [1]

    text = text_trace(run_dir)
    assert "program walk_right, attempt 1\n       | skill walk_right\n       | until x == 9 (max 12):\n       |   RIGHT" in text
    assert "calls walk_right\n       | skill walk_right" in text


def test_a_rejected_program_keeps_its_source_and_never_runs(tmp_path):
    model = voyager_model(action=lambda messages: "Explain: jump\nCode:\n```skill\nskill hop\nJUMP\n```")
    run_dir = play(tmp_path / "run", Voyager(model, max_calls_per_decision=2), LAMP, steps=1)
    payload = export_replay(run_dir, out_dir=tmp_path / "out")
    program = payload["run"]["programs"][0]
    assert program["source"].strip() == "skill hop\nJUMP" and "not a legal action" in program["error"] and "name" not in program
    assert all("program_running" not in step for step in payload["steps"])


def test_logs_without_the_new_fields_export_as_before(tmp_path):
    """A log from before `calls`, or from another architecture, gains no fields it has no data for."""
    run_dir = play(tmp_path / "run", Voyager(voyager_model()), LAMP, steps=40)
    path = run_dir / "trials/000/steps.jsonl"
    records = read(run_dir)
    for record in records:
        for program in trace.programs(record.get("decision") or {}):
            program.pop("calls", None)
    path.write_text("\n".join(map(json.dumps, records)) + "\n")
    assert all("calls" not in p for p in export_replay(run_dir, out_dir=tmp_path / "old")["run"]["programs"])

    for record in records:
        if record["kind"] == "decision":
            record["decision"]["trace"] = {"thought": "go"}
    path.write_text("\n".join(map(json.dumps, records)) + "\n")
    payload = export_replay(run_dir, out_dir=tmp_path / "plain")
    assert not {"reflections", "reflections_enabled", "programs"} & set(payload["run"])
    assert set(payload["steps"][0]) == {"i", "frame", "action", "reasoning", "progress"}

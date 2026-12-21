from __future__ import annotations

import json

import pytest

from agents.controls import Choice, KeywordControl, RandomControl, planner_choices
from agents.harness import CrystalHarness
from environments.gridworld import GridWorld
from evaluation.goals import Goal
from evaluation.runner import Budgets, run
from experiments.run import make_model, run_config

CHOICES = [Choice("door to the harbor", "door"), Choice("a statue", "sign"), Choice("lamp post")]
MILESTONE = Goal("milestone", "Reach the milestone in town.", {"milestone": True})


def draws(control, n=40):
    return [control.pick("goal", CHOICES) for _ in range(n)]


def test_random_is_deterministic_under_a_seed_and_stays_legal():
    assert draws(RandomControl(seed=3)) == draws(RandomControl(seed=3))
    assert draws(RandomControl(seed=3)) != draws(RandomControl(seed=4))
    assert set(draws(RandomControl(seed=1))) <= set(range(len(CHOICES)))


def test_keyword_picks_the_overlapping_choice():
    control = KeywordControl(seed=0)
    assert control.pick("Find the Harbor", CHOICES) == 0
    assert control.pick("Look at the statue", CHOICES) == 1
    assert control.pick("Find the harbor", [Choice("harbor_gate", "door")]) == 0  # underscores split words


def test_keyword_ties_and_no_overlap_are_seeded_and_legal():
    picks = [KeywordControl(seed=s).pick("nothing matches", CHOICES) for s in range(20)]
    assert set(picks) <= {0, 1, 2} and len(set(picks)) > 1
    first = KeywordControl(seed=5)
    second = KeywordControl(seed=5)
    assert [first.pick("zzz", CHOICES) for _ in range(5)] == [second.pick("zzz", CHOICES) for _ in range(5)]


def test_planner_choices_are_only_what_the_harness_offers():
    state = {"places": [{"id": "door_0", "role": "door", "position": [1, 1], "leads_to": "town"}, {"id": "person", "role": "person", "position": [2, 2]}]}
    offered = planner_choices(state, ["UP", "A"], ["go_to", "talk_to", "press"])
    replies = [reply for _, reply in offered]
    assert {"tool": "go_to", "args": {"place": "door_0"}} in replies
    assert {"tool": "talk_to", "args": {"place": "door_0"}} not in replies  # doors are walked through, not talked to
    assert {r["args"]["key"] for r in replies if r["tool"] == "press"} == {"UP", "A"}


def test_make_model_builds_a_control_and_the_config_records_it():
    control = make_model({"provider": "keyword", "id": "keyword", "seed": 7})
    harness = CrystalHarness(control, summarize_dialogue=False)
    config = run_config({"environment": {"name": "gridworld"}, "model": {"provider": "keyword", "seed": 7}, "agent": {}}, "c.json", harness, {})
    assert config["control"] == {"name": "keyword", "seed": 7, "tie_break": KeywordControl.tie_break, "model_calls": 0}


def test_a_control_cannot_be_asked_for_model_features():
    with pytest.raises(ValueError):
        CrystalHarness(RandomControl(), summarize_dialogue=True)
    with pytest.raises(ValueError):
        CrystalHarness(RandomControl(), summarize_dialogue=False, planner_think=True)


@pytest.mark.parametrize("provider", ["random", "keyword"])
def test_control_runs_the_harness_end_to_end_with_no_model_calls(tmp_path, provider):
    harness = CrystalHarness(make_model({"provider": provider, "id": provider, "seed": 0}), summarize_dialogue=False)
    results = run(run_dir=tmp_path / "run", env=GridWorld(), player=harness, goal=MILESTONE, budgets=Budgets(max_steps=300), trials=2)
    assert all(r.model_calls == 0 for r in results)
    if provider == "keyword":
        assert all(r.success for r in results)
    lines = [json.loads(l) for l in (tmp_path / "run/trials/000/steps.jsonl").read_text().splitlines()]
    assert any(e.get("why", "").endswith("control") for r in lines if r["kind"] == "decision" for e in r["decision"]["trace"]["events"])

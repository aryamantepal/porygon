"""Milestone ladders, scored from logs the real runner wrote: GridWorld, a scripted player, `evaluation.runner.run()`."""

from __future__ import annotations

import dataclasses
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
from hypothesis import given, strategies as st

from agents.models import ModelCall
from agents.protocol import Decision, Review
from environments.gridworld import GridWorld, GridWorldConfig
from environments.pokemon_firered import FireRedConfig, FireRedEnv
from environments.protocol import ObservationMode, Press
from evaluation import ladder as ladders
from evaluation.goals import Chain, Goal, Level
from evaluation.ladder import Ladder, Score, Spent, Trial, load_run, read_records
from evaluation.runner import Budgets, run
from tests.fake_gba import FakeGBA

ROOT = Path(__file__).resolve().parents[1]
GRIDWORLD_LADDER = ROOT / "experiments" / "ladders" / "gridworld.json"
FIRERED_LADDER = ROOT / "experiments" / "ladders" / "firered.json"
LADDER = Ladder.load(GRIDWORLD_LADDER)  # talked, town, caught, milestone
WANDER = Goal("wander", "Wander.", {"map": "nowhere"})  # never met, so a trial plays its whole script
SVG = "{http://www.w3.org/2000/svg}"

# From the start tile (1, 1) of the house in environments/gridworld.py. The comments give the press that counts.
TALK = ["RIGHT", "RIGHT", "DOWN", "A", "B"]  # bump the person, now facing them; A talks (press 4); B closes the dialogue
TO_TOWN = ["RIGHT", "DOWN", "DOWN", "LEFT", "DOWN"]  # around the person and out of the door: town (press 10)
CATCH = ["DOWN", "A", "A", "DOWN", "DOWN", "A"]  # into the grass, two tackles, cursor down to the ball: caught (press 16)
TO_MILESTONE = ["RIGHT", "RIGHT", "RIGHT", "DOWN"]  # along the grass to the milestone tile (press 20)
FULL = TALK + TO_TOWN + CATCH + TO_MILESTONE
OUT_FIRST = ["DOWN", "DOWN", "RIGHT", "RIGHT", "DOWN"]  # straight out of the door: town (press 5), never talking


def calls(n: int, tokens: int | None) -> tuple[ModelCall, ...]:
    """`n` model calls of `tokens` prompt tokens each (None: the server reported no count)."""
    return tuple(ModelCall("m", [], "", None, tokens, None if tokens is None else 0, 0.0) for _ in range(n))


class Scripted:
    """Plays one script per trial, in turn. An entry is a key, or None for a decision with no action; past its end a
    script makes decisions with no action. Every decision makes the calls `made`, and `end_trial` makes `review`."""

    name = "scripted"

    def __init__(self, *scripts, made=(), review=()):
        self.scripts, self.made, self.review = [list(script) for script in scripts], tuple(made), tuple(review)
        self.trials, self.script, self.index = 0, [], 0

    def mechanisms(self):
        return {}

    def start_trial(self, goal):
        self.script, self.index = self.scripts[self.trials % len(self.scripts)], 0
        self.trials += 1

    def next_goal(self, goal):
        """A chain level was met: keep playing the same script."""

    def decide(self, observation, legal_actions):
        key = self.script[self.index] if self.index < len(self.script) else None
        self.index += 1
        return Decision(Press(key) if key else None, None, self.made)

    def end_trial(self, outcome):
        return Review(None, self.review)


def play(tmp_path: Path, *scripts, slack=0, made=(), review=(), trials=None, name="run", env=None, goal=WANDER) -> Path:
    """Run the scripts through the runner, on GridWorld unless `env` says otherwise, one trial each unless `trials`
    does. The press budget is the most presses any script makes plus `slack`, and the decision budget is the longest
    script, so every trial plays exactly its script."""
    run_dir = tmp_path / name
    budgets = Budgets(max_steps=max(sum(key is not None for key in s) for s in scripts) + slack, max_decisions=max(map(len, scripts)))
    env = env or GridWorld(GridWorldConfig(mode=ObservationMode.STRUCTURED))
    player = Scripted(*scripts, made=made, review=review)
    run(run_dir=run_dir, env=env, player=player, goal=goal, budgets=budgets, trials=trials or len(scripts))
    return run_dir


def only_trial(run_dir: Path) -> Trial:
    (trial,) = load_run(run_dir).trials
    return trial


def presses(reached):
    return {key: spent.presses if spent else None for key, spent in reached.items()}


# Behavior on real runner logs


def test_first_reach_is_the_press_after_which_progress_first_satisfies_the_milestone(tmp_path):
    reached = LADDER.reached(only_trial(play(tmp_path, FULL, made=calls(1, 3))).records)
    assert presses(reached) == {"talked": 4, "town": 10, "caught": 16, "milestone": 20}
    assert reached["town"] == Spent(presses=10, calls=10, tokens=30)


def test_a_full_ladder_scores_one(tmp_path):
    score = LADDER.score(only_trial(play(tmp_path, FULL)))
    assert score.fraction == 1
    assert score.auc == pytest.approx(((20 - 4) + (20 - 10) + (20 - 16) + (20 - 20)) / (20 * 4), 4)


def test_no_progress_scores_zero(tmp_path):
    trial = only_trial(play(tmp_path, ["LEFT", "UP", "B"] * 5, slack=10))  # walls and an empty B: nothing changes
    assert LADDER.reached(trial.records) == dict.fromkeys(LADDER.ids)
    assert LADDER.score(trial) == Score(0.0, 0.0, 4)


def test_a_milestone_lost_then_regained_counts_once_at_its_first_reach(tmp_path):
    trial = only_trial(play(tmp_path, TALK + TO_TOWN + ["UP", "DOWN"]))  # back into the house (press 11), town again (12)
    maps = [record["progress"]["map"] for record in trial.records if record["kind"] == "decision" and "progress" in record]
    assert maps[9:] == ["town", "house", "town"]
    assert presses(LADDER.reached(trial.records)) == {"talked": 4, "town": 10, "caught": None, "milestone": None}
    assert LADDER.score(trial) == Score(0.5, ((12 - 4) + (12 - 10)) / (12 * 4), 4)


def test_milestones_count_in_any_order(tmp_path):
    # Out of the door first (press 5), back in (6), face the person from below (7) and talk (8).
    trial = only_trial(play(tmp_path, OUT_FIRST + ["UP", "UP", "A"]))
    assert presses(LADDER.reached(trial.records)) == {"talked": 8, "town": 5, "caught": None, "milestone": None}


def test_a_milestone_counts_without_the_ones_before_it_in_the_ladder(tmp_path):
    trial = only_trial(play(tmp_path, OUT_FIRST, slack=5))
    assert presses(LADDER.reached(trial.records)) == {"talked": None, "town": 5, "caught": None, "milestone": None}
    assert LADDER.score(trial) == Score(0.25, (10 - 5) / (10 * 4), 4)


def test_a_milestone_that_holds_at_reset_is_reached_at_press_zero(tmp_path):
    home = Ladder("home", (Goal("house", "", {"map": "house"}), Goal("town", "", {"map": "town"})))
    trial = only_trial(play(tmp_path, ["LEFT"] * 3, made=calls(2, 1)))
    assert home.reached(trial.records) == {"house": Spent(0, 0, 0), "town": None}
    assert home.score(trial) == Score(0.5, 0.5, 2)


def test_invalid_decisions_carry_the_last_progress_and_their_calls_count(tmp_path):
    trial = only_trial(play(tmp_path, ["RIGHT", None, "RIGHT", None, None, "DOWN", "A"], made=calls(2, 5)))
    invalid = [record for record in trial.records if record.get("invalid")]
    assert len(invalid) == 3 and not any("progress" in record for record in invalid)
    assert LADDER.reached(trial.records)["talked"] == Spent(presses=4, calls=7 * 2, tokens=7 * 2 * 5)


def test_tokens_add_prompt_and_completion_and_failed_calls_still_count(tmp_path):
    made = (ModelCall("m", [], "", None, 3, 2, 0.0), *calls(1, None), ModelCall("m", [], "", None, None, None, 0.0, error="timeout"))
    reached = LADDER.reached(only_trial(play(tmp_path, TALK + TO_TOWN, made=made)).records)
    assert reached["town"] == Spent(presses=10, calls=30, tokens=50)


class ThreeFrameGridWorld(GridWorld):
    """GridWorld that runs three frames per press, so frame counts and presses differ, as they do on the emulator."""

    def step(self, action):
        result = super().step(action)
        self._frames += 2
        return dataclasses.replace(result, observation=self.observe(), frames_advanced=3)


def test_first_reach_counts_presses_not_frames(tmp_path):
    run_dir = play(tmp_path, TALK + TO_TOWN, env=ThreeFrameGridWorld(GridWorldConfig(mode=ObservationMode.STRUCTURED)))
    assert json.loads((run_dir / "trials" / "000" / "outcome.json").read_text())["frames"] == 30
    assert presses(LADDER.reached(only_trial(run_dir).records)) == {"talked": 4, "town": 10, "caught": None, "milestone": None}


def test_a_chain_run_is_scored_from_progress_through_its_level_records(tmp_path):
    chain = Chain("c", (Level(Goal("talk", "Talk.", {"talked": True})), Level(Goal("out", "Go out.", {"map": "town"})), Level(WANDER)))
    trial = only_trial(play(tmp_path, FULL, made=calls(1, 3), goal=chain))
    assert sum(record["kind"] == "level" for record in trial.records) == 5  # three starts, two met
    reached = LADDER.reached(trial.records)
    assert presses(reached) == {"talked": 4, "town": 10, "caught": 16, "milestone": 20}
    assert reached["town"] == Spent(presses=10, calls=10, tokens=30)


def test_review_calls_after_the_last_press_count_in_spending_but_in_no_reach(tmp_path, capsys):
    run_dir = play(tmp_path, FULL, made=calls(1, 3), review=(ModelCall("m", [], "", None, 100, 7, 0.0),))
    ladders.main([str(run_dir), "--ladder", str(GRIDWORLD_LADDER), "--json"])
    (trial,) = json.loads(capsys.readouterr().out)[0]["trials"]
    assert trial["spent"] == {"presses": 20, "calls": 21, "tokens": 20 * 3 + 107}
    assert trial["reached"]["milestone"] == {"presses": 20, "calls": 20, "tokens": 60}


def test_a_trial_with_no_outcome_json_is_scored_from_its_steps(tmp_path):
    run_dir = play(tmp_path, FULL, trials=3)
    (run_dir / "summary.json").unlink()
    for name, last_press, half_line in (("001", 12, True), ("002", 10, False)):  # killed mid-write, or between records
        trial_dir = run_dir / "trials" / name
        (trial_dir / "outcome.json").unlink()
        lines = (trial_dir / "steps.jsonl").read_text().splitlines()
        cut = next(i for i, line in enumerate(lines) if json.loads(line)["kind"] == "decision" and json.loads(line)["step"] == last_press)
        (trial_dir / "steps.jsonl").write_text("\n".join(lines[: cut + 1]) + "\n" + (lines[cut + 1][:40] if half_line else ""))
    (run_dir / "trials" / "003").mkdir()
    (run_dir / "trials" / "003" / "steps.jsonl").write_text("")  # killed before the reset was written: not a trial
    trials = load_run(run_dir).trials
    assert [(trial.name, trial.complete) for trial in trials] == [("000", True), ("001", False), ("002", False)]
    assert presses(LADDER.reached(trials[0].records)) == {"talked": 4, "town": 10, "caught": 16, "milestone": 20}
    for stopped in trials[1:]:
        assert presses(LADDER.reached(stopped.records)) == {"talked": 4, "town": 10, "caught": None, "milestone": None}
        assert LADDER.score(stopped) == Score(0.5, ((20 - 4) + (20 - 10)) / (20 * 4), 4)


def test_a_line_that_is_not_json_is_an_error_unless_it_ends_a_stopped_trial(tmp_path):
    steps = tmp_path / "steps.jsonl"
    steps.write_text('{"kind": "reset", "step": 0, "progress": {}}\n{"kind": "dec')
    assert len(read_records(steps, complete=False)) == 1
    with pytest.raises(ValueError, match="steps.jsonl:2"):
        read_records(steps, complete=True)
    steps.write_text('{"kind": "reset"\n{"kind": "trial_end"}\n')
    with pytest.raises(ValueError, match="steps.jsonl:1"):
        read_records(steps, complete=False)


def _replayed(script, ladder, calls_each, tokens):
    """An independent model of first reach: play the script straight on GridWorld, checking after reset and each press."""
    env = GridWorld(GridWorldConfig(mode=ObservationMode.STRUCTURED))
    first = dict.fromkeys(ladder.ids)

    def check(spent):
        progress = env.get_progress()
        for milestone in ladder.milestones:
            if first[milestone.task_id] is None and all(progress[key] == value for key, value in milestone.success.items()):
                first[milestone.task_id] = spent

    check(Spent())
    pressed = 0
    for index, key in enumerate(script):
        if key is not None:
            env.step(Press(key))
            pressed += 1
            check(Spent(pressed, (index + 1) * calls_each, (index + 1) * calls_each * tokens))
    return first


@given(
    script=st.lists(st.sampled_from([*GridWorld.KEYS, None]), max_size=40),
    slack=st.integers(0, 8),
    calls_each=st.integers(0, 2),
    tokens=st.integers(0, 3),
    order=st.permutations(range(4)),
)
def test_first_reach_matches_a_replay_and_scores_stay_in_bounds(script, slack, calls_each, tokens, order, tmp_path_factory):
    """Any script, any ladder order: first reaches match a straight replay of the game, 0 <= auc <= fraction <= 1, nothing
    reached scores 0, and auc is the curve's mean over the press budget (a Riemann sum, exact for a step function)."""
    ladder = Ladder("shuffled", tuple(LADDER.milestones[i] for i in order))
    trial = only_trial(play(tmp_path_factory.mktemp("p"), script, slack=slack, made=calls(calls_each, tokens)))
    reached = ladder.reached(trial.records)
    assert reached == _replayed(script, ladder, calls_each, tokens)
    score = ladder.score(trial)
    assert 0 <= score.auc <= score.fraction <= 1
    assert score.fraction == sum(spent is not None for spent in reached.values()) / 4
    if score.fraction == 0:
        assert score.auc == 0
    budget = trial.max_steps
    curve = [sum(spent is not None and spent.presses <= x for spent in reached.values()) / 4 for x in range(budget)]
    assert score.auc == pytest.approx(sum(curve) / budget if budget else score.fraction)


# Ladder files


def test_ladders_need_milestones_with_distinct_ids_and_conditions():
    with pytest.raises(ValueError, match="no milestones"):
        Ladder.from_dict({"ladder": "empty", "milestones": []})
    with pytest.raises(ValueError, match="repeats"):
        Ladder.from_dict({"ladder": "twice", "milestones": [{"id": "a", "success": {"x": 1}}, {"id": "a", "success": {"x": 2}}]})
    with pytest.raises(ValueError, match="no success condition"):
        Ladder.from_dict({"ladder": "vacuous", "milestones": [{"id": "a", "success": {}}]})


def test_the_gridworld_ladder_names_gridworld_progress_keys_and_none_holds_at_reset():
    progress = GridWorld().get_progress()
    for milestone in LADDER.milestones:
        assert set(milestone.success) <= set(progress)
        assert not milestone.is_met(progress)


def test_the_firered_ladder_is_the_chain_v2_levels_then_the_parcel_then_the_first_badge():
    """No invented ids: every milestone but the parcel and the ceiling is a chain v2 level's condition, in chain order,
    and every chain v2 config has the same levels. Chain v2 has no parcel level, so the parcel rung is the one milestone
    that comes from an adapter event flag instead, placed where chain v3 puts the errand: after Route 1, before the badge."""
    ladder = Ladder.load(FIRERED_LADDER)
    chains = {
        json.dumps([[level.goal.task_id, dict(level.goal.success)] for level in Chain.from_dict(json.loads(path.read_text())["goal"]).levels])
        for path in sorted((ROOT / "experiments").glob("firered_7b_chain2_*.json"))
    }
    assert len(chains) == 1
    assert [[m.task_id, dict(m.success)] for m in ladder.milestones] == [
        *json.loads(chains.pop()),
        ["firered-deliver-parcel", {"events": {"parcel_delivered": True}}],
        ["firered-first-badge", {"badge_count": 1}],
    ]


def test_the_firered_ladder_names_only_keys_the_adapter_reports(tmp_path):
    state = tmp_path / "start.state"
    config = FireRedConfig(rom_path=Path("unused.gba"), initial_state=state, mode=ObservationMode.STRUCTURED)
    env = FireRedEnv(config, make_emulator=lambda _: FakeGBA(Path("unused.gba")))
    env.save(state)
    env.reset()
    progress = env.get_progress()

    def reported(success, available):
        return all(key in available and (not isinstance(value, dict) or reported(value, available[key])) for key, value in success.items())

    assert all(reported(milestone.success, progress) for milestone in Ladder.load(FIRERED_LADDER).milestones)


def test_a_run_logged_before_events_were_in_progress_shows_the_parcel_rung_as_not_observable(tmp_path, capsys):
    old = {"map": [3, 0], "x": 1, "y": 1, "badges": [False] * 8, "badge_count": 0, "party_count": 1}
    new = {**old, "events": {"got_starter": True, "parcel_delivered": False}}
    delivered = {**old, "events": {"got_starter": True, "parcel_delivered": True}}
    ladder = Ladder.load(FIRERED_LADDER)
    parcel = next(m for m in ladder.milestones if m.task_id == "firered-deliver-parcel")
    assert not parcel.is_met(old) and not parcel.is_met(new) and parcel.is_met(delivered)

    def row(*progress):
        records = [{"kind": "reset", "step": 0, "progress": progress[0]}]
        records += [{"kind": "decision", "step": n, "progress": p, "calls": [], "decision": {}} for n, p in enumerate(progress[1:], 1)]
        trial = Trial(records, max_steps=10)
        return ladders._scan(ladder.milestones, trial.records)

    reached, _, keys, _ = row(old, old)
    assert "events" not in keys and reached["firered-deliver-parcel"] is None
    assert set(parcel.success) <= row(new, delivered)[2]


def firered_run(tmp_path, name, *, events):
    """A one-trial FireRed run shaped like a real chain-v2 log: it left the house in 32 presses, and `events` is in
    its progress only when the adapter reported it (adapter 11 on)."""
    base = {"map": [4, 1], "x": 6, "y": 6, "badges": [False] * 8, "badge_count": 0, "party_count": 0}
    downstairs, outside = {**base, "map": [4, 0]}, {**base, "map": [3, 0]}
    extra = {"events": {"got_starter": False, "parcel_delivered": False}} if events else {}
    stages = [(0, base), (16, downstairs), (32, outside)]
    run_dir = tmp_path / name
    (run_dir / "trials" / "000").mkdir(parents=True)
    (run_dir / "config.json").write_text(json.dumps({"budgets": {"max_steps": 440}}))
    records = [{"kind": "reset" if n == 0 else "decision", "step": n, "progress": {**p, **extra}} for n, p in stages]
    (run_dir / "trials" / "000" / "steps.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    (run_dir / "trials" / "000" / "outcome.json").write_text("{}")
    return run_dir


def test_a_run_from_before_adapter_11_scores_out_of_the_rungs_it_could_show(tmp_path, capsys):
    ladder = Ladder.load(FIRERED_LADDER)
    assert len(ladder.ids) == 6
    run_dir = firered_run(tmp_path, "old", events=False)
    (trial,) = load_run(run_dir).trials
    assert "firered-deliver-parcel" not in ladder.observable({"map", "x", "y", "badges", "badge_count", "party_count"})
    score = ladder.score(trial)
    assert (score.fraction, score.of) == (2 / 5, 5)  # two of the five rungs it could show, not two of six
    ladders.main([str(run_dir), "--ladder", str(FIRERED_LADDER), "--json"])
    (row,) = json.loads(capsys.readouterr().out)
    assert (row["score"], row["trials"][0]["of"]) == (2 / 5, 5)
    assert row["first_reach"]["firered-deliver-parcel"]["observable"] is False
    ladders.main([str(run_dir), "--ladder", str(FIRERED_LADDER)])
    out = capsys.readouterr().out
    assert "n/a" in out and "0.40 (of 5)" in out


def test_a_run_from_after_adapter_11_that_never_delivers_the_parcel_counts_it_as_failed(tmp_path, capsys):
    ladder = Ladder.load(FIRERED_LADDER)
    run_dir = firered_run(tmp_path, "new", events=True)
    (trial,) = load_run(run_dir).trials
    score = ladder.score(trial)
    assert (score.fraction, score.of) == (2 / 6, 6)
    ladders.main([str(run_dir), "--ladder", str(FIRERED_LADDER)])
    row = capsys.readouterr().out.splitlines()[1]  # under the header, above the note
    assert "n/a" not in row and "0.33" in row and "(of" not in row


# The command


def test_the_table_has_one_row_per_run_and_skips_other_paths(tmp_path, capsys):
    full, stuck = play(tmp_path, FULL, trials=2, name="full"), play(tmp_path, ["LEFT"] * 6, name="stuck")
    (tmp_path / "queue").mkdir()
    ladders.main([str(stuck), str(full), str(tmp_path / "queue"), "--ladder", str(GRIDWORLD_LADDER), "--markdown"])
    captured = capsys.readouterr()
    rows = [line for line in captured.out.splitlines() if line.startswith("| ")]
    assert rows == [
        "| run | trials | press budget | reached (of 4) | talked | town | caught | milestone | score | auc |",
        "| full | 2 | 20 | 4 4 | 4 (2/2) | 10 (2/2) | 16 (2/2) | 20 (2/2) | 1.00 | 0.38 |",
        "| stuck | 1 | 6 | 0 | - (0/1) | - (0/1) | - (0/1) | - (0/1) | 0.00 | 0.00 |",
    ]
    assert "skipped 1 paths" in captured.err


def test_the_table_takes_medians_over_reaching_trials_and_means_over_all_and_marks_a_stopped_trial(tmp_path, capsys):
    # Trial 0 talks (press 4) and goes out (10); trial 1 only talks (4); trial 2 bumps a wall four times, then talks (8).
    run_dir = play(tmp_path, TALK + TO_TOWN, TALK, ["LEFT"] * 4 + TALK, slack=2, name="differ")
    (run_dir / "trials" / "002" / "outcome.json").unlink()
    ladders.main([str(run_dir), "--ladder", str(GRIDWORLD_LADDER), "--markdown"])
    out = capsys.readouterr().out
    assert "| differ | 3 | 12 | 2 1 1* | 4 (3/3) | 10 (1/3) | - (0/3) | - (0/3) | 0.33 | 0.15 |" in out
    assert "\n\nTrials marked * have no outcome.json" in out  # a paragraph, not a Markdown list item
    extent, points = ladders.curve(ladders.summarize(load_run(run_dir), LADDER), 4, "presses")
    assert extent == 12
    expected = [(0, 0, 0, 0), (4, 1 / 6, 0, 0.25), (8, 0.25, 0.25, 0.25), (10, 1 / 3, 0.25, 0.5), (12, 1 / 3, 0.25, 0.5)]
    assert len(points) == len(expected) and all(point == pytest.approx(want) for point, want in zip(points, expected))


def test_a_trial_whose_model_never_answered_is_flagged(tmp_path, capsys):
    down = (ModelCall("m", [], "", None, None, None, 0.0, error="connection refused"),)
    run_dir = play(tmp_path, [None] * 6, slack=4, made=down, name="down")
    ladders.main([str(run_dir), "--ladder", str(GRIDWORLD_LADDER), "--markdown"])
    out = capsys.readouterr().out
    assert "| down | 1 | 4 | 0! |" in out and "Trials marked ! made model calls and every one failed" in out
    flaky = play(tmp_path, TALK, made=(*calls(1, 3), *down), name="flaky")  # half its calls fail: still measured
    ladders.main([str(flaky), "--ladder", str(GRIDWORLD_LADDER), "--markdown"])
    out = capsys.readouterr().out
    assert "| flaky | 1 | 5 | 1 |" in out and "Trials marked !" not in out


def test_json_gives_every_trial_and_marks_what_no_trial_could_observe(tmp_path, capsys):
    # Out (press 5), back in (6), face the person (7), talk (8), close the dialogue (9), out again (10).
    run_dir = play(tmp_path, OUT_FIRST + ["UP", "UP", "A", "B", "DOWN"], made=calls(1, 2))
    ladder = tmp_path / "ladder.json"
    both, half = {"id": "both", "success": {"map": "town", "talked": True}}, {"id": "half", "success": {"map": "town", "badge_count": 1}}
    ladder.write_text(json.dumps({"ladder": "l", "milestones": [both, half]}))
    ladders.main([str(run_dir), "--ladder", str(ladder), "--json"])
    (row,) = json.loads(capsys.readouterr().out)
    (trial,) = row["trials"]
    assert trial["reached"] == {"both": {"presses": 10, "calls": 10, "tokens": 20}, "half": None}
    assert (trial["spent"], trial["failed_calls"]) == ({"presses": 10, "calls": 10, "tokens": 20}, 0)
    assert (row["score"], trial["of"], row["first_reach"]["both"]["presses"]) == (1.0, 1, 10)  # "half" is n/a: out of the denominator
    assert (row["first_reach"]["both"]["observable"], row["first_reach"]["half"]["observable"]) == (True, False)
    ladders.main([str(run_dir), "--ladder", str(ladder)])
    assert "n/a" in capsys.readouterr().out


@pytest.mark.parametrize("axis", ["presses", "calls", "tokens"])
def test_x_sets_the_svg_axis_and_the_table_stays_in_presses(tmp_path, capsys, axis):
    runs = [play(tmp_path, FULL[: 4 + 4 * i], made=calls(1, 3), trials=2, name=f"r{i}") for i in range(3)]
    out = tmp_path / "ladder.svg"
    ladders.main([*map(str, runs), "--ladder", str(GRIDWORLD_LADDER), "--markdown", "--svg", str(out), "--x", axis])
    assert "| r2 | 2 | 12 | 2 2 | 4 (2/2) | 10 (2/2) | - (0/2) | - (0/2) | 0.50 | 0.21 |" in capsys.readouterr().out
    root = ET.parse(out).getroot()
    assert sorted(path.get("class").split()[0] for path in root.iter(f"{SVG}path")) == ["band"] * 3 + ["line"] * 3
    assert root.find(f"{SVG}title").text == f"gridworld ladder: fraction reached vs {axis}"
    assert ladders._X_TITLES[axis] in [text.text for text in root.iter(f"{SVG}text")]


def test_more_runs_than_colors_split_into_panels_without_reusing_a_color_in_one(tmp_path, capsys):
    runs = [play(tmp_path, ["RIGHT"] * (i + 1), name=f"r{i}") for i in range(10)]
    out = tmp_path / "many.svg"
    ladders.main([*map(str, runs), "--ladder", str(GRIDWORLD_LADDER), "--svg", str(out)])
    text = out.read_text()
    assert "(1 of 2)" in text and "(2 of 2)" in text
    lines = [path.get("class") for path in ET.parse(out).getroot().iter(f"{SVG}path") if path.get("class").startswith("line")]
    assert lines == [f"line s{i}" for i in range(8)] + ["line s0", "line s1"]

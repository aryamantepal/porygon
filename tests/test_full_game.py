"""Open-ended runs: the player gets one goal, and the milestones it is scored on never reach it.

The six `experiments/firered_full_game_*.json` configs run here on the real adapter over a fake emulator whose
memory follows the quest line whatever the player presses, so every milestone is crossed while a scripted model
records each prompt it is sent. No ROM, no model server.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from agents.controls import KeywordControl, RandomControl
from agents.models import ScriptedModel
from agents.protocol import Decision, Review
from environments.gridworld import GridWorld
from environments.lineworld import LineWorld
from environments.pokemon_firered import FireRedConfig, FireRedEnv
from environments.pokemon_firered import symbols as sym
from environments.protocol import ObservationMode, Press
from evaluation import results as results_module
from evaluation.goals import Chain, Goal, Level, goal_from_dict
from evaluation.ladder import Ladder, Spent, read_records
from evaluation.runner import Budgets, run
from evaluation.scoreboard import Scoreboard
from experiments.run import hidden_ladder, make_player, run_config, scaffolding
from tests import test_continual, test_voyager
from tests.fake_gba import FakeGBA

ROOT = Path(__file__).resolve().parents[1]
PLAYERS = ("direct", "react", "reflexion", "voyager", "crystal_harness", "continual")
EVENT_NAMES = ("got_starter", "parcel_fetched", "parcel_delivered", "got_ss_ticket", "got_hm_cut", "elite_four_beaten", "champion")


def config(player: str) -> dict:
    return json.loads((ROOT / f"experiments/firered_full_game_{player}.json").read_text())


def scripted(player: str) -> ScriptedModel:
    """A model that answers in the player's own format and walks right."""
    if player == "voyager":
        return test_voyager.scripted(action=lambda messages: "Explain: go.\nPlan: walk.\nCode:\n```\nskill walk_right\nRIGHT x2\n```")
    if player == "continual":
        return test_continual.scripted()
    reply = {
        "direct": "RIGHT",
        "react": "Plan 1: go right.\nAction 1: press RIGHT",
        "reflexion": "Plan 1: go right.\nAction 1: press RIGHT",
        "crystal_harness": json.dumps({"why": "go", "tool": "press", "args": {"key": "RIGHT"}, "intention": "walk right"}),
    }[player]
    return ScriptedModel(lambda messages: reply)


class QuestLine(FireRedEnv):
    """The adapter over a fake emulator that moves one milestone along the quest line with each press."""

    def __init__(self, tmp_path: Path, events: bool = False) -> None:
        self.fake = FakeGBA(Path("unused.gba"))
        self.fake.set_map(4, 1)  # the bedroom
        state = tmp_path / "saves" / "start.state"
        super().__init__(FireRedConfig(Path("unused.gba"), state, ObservationMode.STRUCTURED, door_kinds=False, events=events), make_emulator=lambda _: self.fake)
        self.save(state)

    def reset(self):
        fake = self.fake
        self.at = 0
        self.story = [
            lambda: fake.set_map(4, 0),
            lambda: fake.set_map(3, 0),
            lambda: fake.set_flag(sym.FLAG_SYS_POKEMON_GET),
            lambda: fake.set_map(3, 19),
            lambda: fake.set_key_items([sym.ITEM_OAKS_PARCEL]),
            lambda: (fake.set_key_items([]), fake.set_flag(sym.FLAG_SYS_POKEDEX_GET)),
            *[lambda badge=badge: (fake.set_badge(badge), badge == 1 and fake.set_flag(sym.FLAG_GOT_SS_TICKET), badge == 2 and fake.set_flag(sym.FLAG_GOT_HM01)) for badge in range(sym.NUM_BADGES)],
            lambda: [fake.set_flag(flag) for flag in sym.FLAGS_DEFEATED_ELITE_FOUR],
            lambda: fake.set_flag(sym.FLAG_SYS_GAME_CLEAR),
        ]
        return super().reset()

    def step(self, action):
        if self.at < len(self.story):
            self.story[self.at]()
        self.at += 1
        return super().step(action)

    def save(self, path):
        super().save(path)
        path.with_name(path.name + ".story").write_text(str(getattr(self, "at", 0)))

    def load(self, path):
        super().load(path)
        self.at = int(path.with_name(path.name + ".story").read_text())


class Walker:
    """Presses these keys in order and records what the runner tells it. The runner calling `next_goal` is a failure."""

    name = "walker"

    def __init__(self, keys) -> None:
        self.keys, self.told = keys, []

    def mechanisms(self):
        return {}

    def start_trial(self, goal):
        self.told.append(goal)
        self._left = iter(self.keys)

    def next_goal(self, goal):
        raise AssertionError(f"an open-ended run told the player a new goal: {goal}")

    def decide(self, observation, legal_actions):
        return Decision(Press(next(self._left)), None)

    def end_trial(self, outcome):
        self.told.append(outcome)
        return Review()


def play(tmp_path: Path, player: str, name: str, *, hidden: bool, steps: int = 14, trials: int = 2):
    """Run a full-game config's player for `steps` presses a trial; returns the run directory and every prompt sent."""
    spec = config(player)
    model = scripted(player)
    agent = make_player(spec["agent"], model)
    told = []
    start_trial = agent.start_trial
    agent.start_trial = lambda goal: (told.append(goal), start_trial(goal))[1]
    agent.next_goal = lambda goal: pytest.fail(f"next_goal was called with {goal!r}")
    run(
        run_dir=tmp_path / name,
        env=QuestLine(tmp_path / f"{name}-env"),
        player=agent,
        goal=goal_from_dict(spec["goal"]),
        budgets=Budgets(max_steps=steps),
        trials=trials,
        config=run_config(spec, Path(f"{player}.json"), agent, {}),
        milestones=hidden_ladder(spec, agent) if hidden else None,
    )
    assert told == [spec["goal"]["text"]] * trials
    return tmp_path / name, [[message["content"] for message in call.messages] for call in model.calls]


def outcome(run_dir: Path, trial: int = 0) -> dict:
    return json.loads((run_dir / f"trials/{trial:03d}/outcome.json").read_text())


# The player never sees the scoreboard


@pytest.mark.parametrize("player", PLAYERS)
def test_no_prompt_holds_a_milestone_or_its_status_while_the_outcome_records_them(tmp_path, player):
    spec = config(player)
    run_dir, prompts = play(tmp_path, player, "hidden", hidden=True)
    texts = [text for prompt in prompts for text in prompt]
    assert any(spec["goal"]["text"] in text for text in texts)
    for text in texts:
        for milestone in spec["milestones"]:
            assert milestone["text"] not in text, milestone["id"]
        assert not [name for name in EVENT_NAMES if name in text]
    # the same player on the same game with no milestones at all is sent the same prompts, byte for byte
    _, without = play(tmp_path, player, "absent", hidden=False)
    assert prompts == without

    ids = [m["id"] for m in spec["milestones"]]
    for trial in range(2):
        scored = outcome(run_dir, trial)["milestones"]
        assert scored["milestones"] == ids and scored["reached"] == 14 and scored["highest"] == "badge-8"
        assert {key: at["step"] for key, at in scored["first_reached"].items()} == {key: step for step, key in enumerate(ids[:14], 1)}
        # the live scoreboard and the ladder read back from the log agree on steps, calls and tokens
        logged = Ladder.from_dict({"ladder": "x", "milestones": spec["milestones"]}).reached(read_records(run_dir / f"trials/{trial:03d}/steps.jsonl"))
        assert scored["first_reached"] == {k: {"step": s.presses, "model_calls": s.calls, "tokens": s.tokens} for k, s in logged.items() if s}


def test_the_snapshots_quest_flags_would_leak_so_the_mode_refuses_them(tmp_path):
    assert QuestLine(tmp_path / "on", events=True).reset().state["events"] == {"got_starter": False, "parcel_delivered": False, "got_ss_ticket": False, "got_hm_cut": False}
    env = QuestLine(tmp_path / "off")
    assert "events" not in env.reset().state and env.get_progress()["events"]["got_starter"] is False
    assert set(EVENT_NAMES) == set(env.get_progress()["events"]), "an event added to progress has to be looked for in the prompts too"

    spec, model = config("react"), scripted("react")
    shown = {**spec, "environment": {**spec["environment"], "events": True}}
    status = {**spec, "agent": {**spec["agent"], "goal_status": True}}
    chain = {**spec, "goal": {"task_id": "c", "chain": [spec["goal"]]}}
    for leaky, why in ((shown, "quest flags"), (status, "goal_status"), (chain, "chain")):
        with pytest.raises(ValueError, match=why):
            hidden_ladder(leaky, make_player(leaky["agent"], model))
    assert hidden_ladder({k: v for k, v in status.items() if k != "milestones"}, make_player(status["agent"], model)) is None


class Dies(ScriptedModel):
    """The scripted model in a process that is killed at its nth call."""

    def __init__(self, reply, at: int | None = None) -> None:
        super().__init__(reply)
        self.at = at

    def chat(self, messages, **how):
        if self.at is not None and len(self.calls) + 1 == self.at:
            raise KeyboardInterrupt
        return super().chat(messages, **how)


@pytest.mark.parametrize("player", ["react", "crystal_harness"])  # the two that can be checkpointed, ReAct with its tools off
def test_a_resumed_open_ended_trial_keeps_its_scoreboard_and_still_tells_the_player_nothing(tmp_path, player):
    spec = config(player)
    if player == "react":
        spec["agent"] |= {"action_interface": "buttons", "specialists": False}
    reply = {"react": lambda messages: "Plan: go right.\nAction: RIGHT"}.get(player, scripted(player).reply)

    def go(name, die=None, resume=False):
        model = Dies(reply, die)
        agent = make_player(spec["agent"], model)
        agent.next_goal = lambda goal: pytest.fail(f"next_goal was called with {goal!r}")
        try:
            run(
                run_dir=tmp_path / name, env=QuestLine(tmp_path / "env"), player=agent, goal=goal_from_dict(spec["goal"]), budgets=Budgets(max_steps=14),
                config=run_config(spec, Path("x.json"), agent, {}), milestones=hidden_ladder(spec, agent), checkpoint=True, resume=resume,
            )
        except KeyboardInterrupt:
            assert die is not None
        return [message["content"] for call in model.calls for message in call.messages]

    whole = go("whole")
    first, rest = go("cut", die=8), go("cut", resume=True)
    assert set(first + rest) == set(whole) and rest[-1] == whole[-1]
    assert not [text for text in first + rest for m in spec["milestones"] if m["text"] in text]
    assert not [text for text in first + rest for name in EVENT_NAMES if name in text]
    uncut, resumed = outcome(tmp_path / "whole"), outcome(tmp_path / "cut")
    assert resumed["milestones"] == uncut["milestones"] and resumed["coverage"] == uncut["coverage"]
    assert resumed["milestones"]["reached"] == 14 and resumed["milestones"]["first_reached"]["downstairs"]["step"] == 1


def test_a_scoreboard_resumes_only_on_its_own_ladder():
    goals = Goal("a", "", {"x": 1}), Goal("b", "", {"x": 2})
    board = Scoreboard(Ladder("l", goals))
    board.observe({"x": 1, "y": 0, "map": [3, 0]}, Spent(4, 2, 9))
    saved = json.loads(json.dumps(board.checkpoint()))
    again = Scoreboard(Ladder("l", goals))
    again.restore(saved)
    assert again.report() == board.report() and again.coverage.report() == {"maps": 1, "tiles": 1}
    assert again.observe({"x": 1, "y": 0, "map": [3, 0]}, Spent(5, 3, 10)) == () and again.report() == board.report()
    with pytest.raises(ValueError, match="different milestones"):
        Scoreboard(Ladder("l", goals[:1])).restore(saved)


def test_milestones_crossed_while_the_runner_waits_are_scored(tmp_path):
    class Locked(QuestLine):
        def _state(self):
            return {**super()._state(), "context": "busy" if self.at < 4 else "overworld"}

    spec, player = config("direct"), Walker(["RIGHT"] * 3)
    result = run(
        run_dir=tmp_path / "run", env=Locked(tmp_path), player=player, goal=goal_from_dict(spec["goal"]), budgets=Budgets(max_steps=7), milestones=hidden_ladder(spec, player), auto_wait=10
    )[0]
    assert (result.auto_waits, result.decisions) == (4, 3)
    first = result.milestones["first_reached"]
    assert [at["step"] for at in first.values()] == list(range(1, 8))
    logged = Ladder.from_dict({"ladder": "x", "milestones": spec["milestones"]}).reached(read_records(tmp_path / "run/trials/000/steps.jsonl"))
    assert {key: at["step"] for key, at in first.items()} == {key: spent.presses for key, spent in logged.items() if spent}


@pytest.mark.parametrize("control", [RandomControl, KeywordControl])
def test_a_no_model_control_is_offered_no_milestone(tmp_path, control):
    """A control ranks the choices by the goal's words, so either one naming a milestone would steer it."""
    spec = config("crystal_harness")
    offered = []

    class Listening(control):
        def pick(self, goal, choices):
            offered.append((goal, tuple(choices)))
            return super().pick(goal, choices)

    def go(name, hidden):
        offered.clear()
        agent = make_player({**spec["agent"], "summarize_dialogue": False}, Listening(seed=3))
        ladder = hidden_ladder(spec, agent) if hidden else None
        run(run_dir=tmp_path / name, env=QuestLine(tmp_path / f"{name}-env"), player=agent, goal=goal_from_dict(spec["goal"]), budgets=Budgets(max_steps=14), milestones=ladder)
        return list(offered)

    seen = go("hidden", True)
    assert seen and {goal for goal, _ in seen} == {spec["goal"]["text"]}
    assert not [name for name in EVENT_NAMES if name in repr(seen)]
    assert seen == go("absent", False)


def test_the_runner_refuses_a_chain_with_a_ladder(tmp_path):
    goal = Goal("end", "Walk right.", {"x": 9})
    with pytest.raises(ValueError, match="chain"):
        run(run_dir=tmp_path / "run", env=LineWorld(), player=Walker(["RIGHT"]), goal=Chain("c", (Level(goal),)), budgets=Budgets(max_steps=1), milestones=Ladder("l", (goal,)))
    assert not (tmp_path / "run").exists()


# The scoreboard


def test_a_whole_game_ends_at_the_champion(tmp_path):
    spec = config("direct")
    player = Walker(["RIGHT"] * 30)
    result = run(
        run_dir=tmp_path / "run", env=QuestLine(tmp_path), player=player, goal=goal_from_dict(spec["goal"]), budgets=Budgets(max_steps=30), milestones=hidden_ladder(spec, player)
    )[0]
    assert (result.success, result.reason, result.steps) == (True, "goal_met", 16)
    logged = outcome(tmp_path / "run")
    assert logged["milestones"]["reached"] == 16 and logged["milestones"]["highest"] == "champion"
    assert logged["coverage"] == {"maps": 4, "tiles": 17}  # the fake walks one tile a press, through four maps
    assert logged["final_progress"]["badge_count"] == 8 and logged["final_progress"]["party_levels"] == [5]
    assert player.told[0] == spec["goal"]["text"] and len(player.told) == 2


def test_milestones_score_in_any_order_once_each_on_gridworld(tmp_path):
    ladder = Ladder.from_dict({"ladder": "grid", "milestones": [
        {"id": "start", "success": {"map": "house"}}, {"id": "town", "success": {"map": "town"}},
        {"id": "caught", "success": {"caught": True}}, {"id": "talked", "success": {"talked": True}},
    ]})
    # talk to the person, out of the door, back in, out again
    keys = ["DOWN", "RIGHT", "A", "B", "DOWN", "RIGHT", "DOWN", "UP", "DOWN"]
    goal = Goal("all", "Finish the game.", {"milestone": True})
    result = run(run_dir=tmp_path / "run", env=GridWorld(), player=Walker(keys), goal=goal, budgets=Budgets(max_steps=len(keys)), milestones=ladder)[0]
    assert {k: v["step"] for k, v in result.milestones["first_reached"].items()} == {"start": 0, "town": 7, "talked": 3}
    assert result.milestones["reached"] == 3 and result.milestones["highest"] == "talked"  # the last on the ladder, not the last in time
    assert result.coverage == {"maps": 2, "tiles": 6}
    written = json.loads((tmp_path / "run/config.json").read_text())
    assert written["goal_mode"] == "open_ended" and written["milestones"] == ladder.to_list()
    assert written["goal"] == {"text": "Finish the game.", "success": {"milestone": True}}


# Configs and reporting


def test_the_six_configs_differ_only_in_the_player():
    assert {p.name for p in (ROOT / "experiments").glob("firered_full_game_*.json")} == {f"firered_full_game_{p}.json" for p in PLAYERS}
    specs = {p: config(p) for p in PLAYERS}
    for player, spec in specs.items():
        assert {k: v for k, v in spec.items() if k != "agent"} == {k: v for k, v in specs["direct"].items() if k != "agent"}, player
        assert spec["agent"]["name"] == player
        made = make_player(spec["agent"], scripted(player))
        support = scaffolding(spec, made)
        assert (support["goal"], support["knowledge"], support["feedback"]) == ("open_ended", "none", {"human": False, "automated": []}), player
        ladder = hidden_ladder(spec, made)
        assert ladder.ids[0] == "downstairs" and ladder.milestones[-1].success == spec["goal"]["success"]
        Budgets(**spec["budgets"])


def test_scaffolding_and_results_tell_open_ended_from_chained_and_assisted_runs(tmp_path):
    def finish(name, player, spec, **how):
        run(run_dir=tmp_path / name, env=QuestLine(tmp_path / f"{name}-env"), player=player, goal=goal_from_dict(spec["goal"]), budgets=Budgets(max_steps=3), config=run_config(spec, Path(name), player, {}), **how)
        return results_module.summarize(tmp_path / name)

    spec = config("crystal_harness")
    mapped = {**spec, "agent": {**spec["agent"], "backbone": str(ROOT / "experiments/knowledge/firered_claude_mapped.json")}}
    chained = {k: v for k, v in spec.items() if k != "milestones"} | {"goal": {"task_id": "c", "chain": [{"task_id": "d", "text": "Go down.", "success": {"map": [4, 0]}}, {**spec["goal"]}]}}
    single = {k: v for k, v in spec.items() if k != "milestones"}
    rows = []
    for name, each in (("a", spec), ("b", mapped), ("c", chained), ("d", single)):
        player = make_player(each["agent"], scripted("crystal_harness"))
        rows.append(finish(name, player, each, milestones=hidden_ladder(each, player)))
    assert [row["scaffolding"]["goal"] for row in rows] == ["open_ended", "open_ended", "chained", "single"]
    assert rows[0]["milestones_reached_mean"] == 3 and rows[0]["highest_milestone"] == "starter"
    assert rows[0]["first_reached"]["starter"]["trials"] == 1 and rows[0]["first_reached"]["starter"]["step"] == 3
    assert rows[0]["first_reached"]["champion"] == {"trials": 0, "step": None, "model_calls": None, "tokens": None}
    assert "goal_mode" not in rows[3] and rows[2]["goal_mode"] == "chained"

    header, _, *lines = results_module.table(rows, scaffolding=True).splitlines()
    assert "| goal | milestones | highest milestone |" in header
    assert "| open-ended | 3.0/16 | starter (step 3, call 3) |" in lines[0]
    assert "| open-ended, mapped knowledge |" in lines[1]
    assert "| chained | - | - |" in lines[2] and "| single | - | - |" in lines[3]
    assert "goal open_ended; structured" in lines[0] and "goal chained; structured" in lines[2]

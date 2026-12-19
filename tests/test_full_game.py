"""Open-ended runs: the player gets one goal, and the milestones it is scored on never reach it.

`experiments/gemini/firered_gemini4neon_full_game_react.json` runs here on the real adapter over a fake emulator whose
memory follows the quest line whatever the player presses, so every milestone is crossed while a scripted model
records each prompt it is sent. No ROM, no model server.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from agents.models import ScriptedModel
from agents.protocol import Decision, Review
from environments.gridworld import GridWorld
from environments.lineworld import LineWorld
from environments.pokemon_firered import FireRedConfig, FireRedEnv
from environments.pokemon_firered import symbols as sym
from environments.protocol import ObservationMode, Press
from evaluation.goals import Chain, Goal, Level, goal_from_dict
from evaluation.ladder import Ladder, read_records
from evaluation.runner import Budgets, run
from experiments.run import hidden_ladder, make_model, make_player, run_config, scaffolding
from tests.fake_gba import FakeGBA

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "experiments/gemini/firered_gemini4neon_full_game_react.json"
EVENT_NAMES = ("got_starter", "parcel_fetched", "parcel_delivered", "elite_four_beaten", "champion")


def config() -> dict:
    return json.loads(CONFIG.read_text())


def scripted() -> ScriptedModel:
    """A model that answers in the player's own format and walks right."""
    return ScriptedModel(lambda messages: "Plan 1: go right.\nAction 1: RIGHT")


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
        self.story = iter(
            [
                lambda: fake.set_map(4, 0),
                lambda: fake.set_map(3, 0),
                lambda: fake.set_flag(sym.FLAG_SYS_POKEMON_GET),
                lambda: fake.set_map(3, 19),
                lambda: fake.set_key_items([sym.ITEM_OAKS_PARCEL]),
                lambda: (fake.set_key_items([]), fake.set_flag(sym.FLAG_SYS_POKEDEX_GET)),
                *[lambda badge=badge: fake.set_badge(badge) for badge in range(sym.NUM_BADGES)],
                lambda: [fake.set_flag(flag) for flag in sym.FLAGS_DEFEATED_ELITE_FOUR],
                lambda: fake.set_flag(sym.FLAG_SYS_GAME_CLEAR),
            ]
        )
        return super().reset()

    def step(self, action):
        next(self.story, lambda: None)()
        return super().step(action)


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


def play(tmp_path: Path, name: str, *, hidden: bool, steps: int = 14, trials: int = 2):
    """Run the config's player for `steps` presses a trial; returns the run directory and every prompt sent."""
    spec = config()
    model = scripted()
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
        config=run_config(spec, CONFIG, agent, {}),
        milestones=hidden_ladder(spec, agent) if hidden else None,
    )
    assert told == [spec["goal"]["text"]] * trials
    return tmp_path / name, [[message["content"] for message in call.messages] for call in model.calls]


def outcome(run_dir: Path, trial: int = 0) -> dict:
    return json.loads((run_dir / f"trials/{trial:03d}/outcome.json").read_text())


# The player never sees the scoreboard


def test_no_prompt_holds_a_milestone_or_its_status_while_the_outcome_records_them(tmp_path):
    spec = config()
    run_dir, prompts = play(tmp_path, "hidden", hidden=True)
    texts = [text for prompt in prompts for text in prompt]
    assert any(spec["goal"]["text"] in text for text in texts)
    for text in texts:
        for milestone in spec["milestones"]:
            assert milestone["text"] not in text, milestone["id"]
        assert not [name for name in EVENT_NAMES if name in text]
    # the same player on the same game with no milestones at all is sent the same prompts, byte for byte
    _, without = play(tmp_path, "absent", hidden=False)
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
    assert QuestLine(tmp_path / "on", events=True).reset().state["events"] == {"got_starter": False, "parcel_delivered": False}
    env = QuestLine(tmp_path / "off")
    assert "events" not in env.reset().state and env.get_progress()["events"]["got_starter"] is False

    spec, model = config(), scripted()
    shown = {**spec, "environment": {**spec["environment"], "events": True}}
    status = {**spec, "agent": {**spec["agent"], "goal_status": True}}
    chain = {**spec, "goal": {"task_id": "c", "chain": [spec["goal"]]}}
    for leaky, why in ((shown, "quest flags"), (status, "goal_status"), (chain, "chain")):
        with pytest.raises(ValueError, match=why):
            hidden_ladder(leaky, make_player(leaky["agent"], model))
    assert hidden_ladder({k: v for k, v in status.items() if k != "milestones"}, make_player(status["agent"], model)) is None


def test_the_runner_refuses_a_chain_with_a_ladder(tmp_path):
    goal = Goal("end", "Walk right.", {"x": 9})
    with pytest.raises(ValueError, match="chain"):
        run(run_dir=tmp_path / "run", env=LineWorld(), player=Walker(["RIGHT"]), goal=Chain("c", (Level(goal),)), budgets=Budgets(max_steps=1), milestones=Ladder("l", (goal,)))
    assert not (tmp_path / "run").exists()


# The scoreboard


def test_a_whole_game_ends_at_the_champion(tmp_path):
    spec = config()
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


# The config


def test_the_config_is_react_on_buttons_with_no_help():
    spec = config()
    player = make_player(spec["agent"], make_model(spec["model"]))
    mechanisms = player.mechanisms()
    assert player.name == "react" and player.history_turns == 10
    assert not any(mechanisms[name] for name in ("tools", "specialists", "knowledge", "goal_status", "few_shot", "retry_illegal_action"))
    support = scaffolding(spec, player)
    assert (support["goal"], support["tools"], support["knowledge"], support["action_source"]) == ("open_ended", [], "none", "model")
    ladder = hidden_ladder(spec, player)
    assert ladder.ids[0] == "downstairs" and ladder.ids[-1] == "champion" and ladder.milestones[-1].success == spec["goal"]["success"]
    assert (spec["trials"], spec["budgets"]["max_steps"], spec["budgets"]["max_model_calls"]) == (1, 100000, 20000)
    model = player.model
    assert (model.model_id, model.max_tokens, model.effort, model.fast_effort) == ("google/gemini-4-neon", 8192, "medium", "low")

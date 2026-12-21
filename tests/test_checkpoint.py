"""Checkpoint and resume: a run that was cut off and resumed is the run that was never cut off."""

from __future__ import annotations

import json
import os
import zlib
from collections import Counter
from collections.abc import Mapping
from pathlib import Path

import pytest

from agents.harness import CrystalHarness
from agents.harness.memory import Journal
from agents.models import Message, ModelCall, loggable
from agents.protocol import Decision, Review
from agents.react import ReAct
from agents.reflexion import Reflexion
from environments.lineworld import LineWorld
from environments.pokemon_firered import FireRedConfig, FireRedEnv
from environments.protocol import Observation, ObservationMode, Press
from evaluation import checkpoint as checkpoints
from evaluation.goals import Chain, Goal, Level
from evaluation.ram_milestones import Milestone
from evaluation.runner import Budgets, run
from tests.fake_gba import FakeGBA
from tests.test_battle_choices import Fight, observed
from tests.test_game_events import Lab
from tests.test_handler_cycles import ShopLoop

ROM, STATE = os.environ.get("PORYGON_ROM"), os.environ.get("PORYGON_STATE")
BROCK = Path(__file__).resolve().parents[1] / "saves" / "brock.state"
needs_rom = pytest.mark.skipif(not (ROM and STATE and BROCK.exists()), reason="needs PORYGON_ROM, PORYGON_STATE and saves/brock.state")
KEYS = ("RIGHT", "DOWN", "LEFT", "UP", "A", "B", "WAIT", "RUN")  # RUN is not legal: an invalid turn
GOAL = Goal("end", "Finish the game.", {"events": {"champion": True}})
LEGAL = [Press(k) for k in ("UP", "DOWN", "LEFT", "RIGHT", "A", "B", "WAIT")]
BACKBONE = {"nodes": {"town": {"role": "place", "about": "the town and its gym"}, "person": {"role": "thing", "about": "people to talk to"}}, "edges": [["person", "lives_in", "town"]], "recipes": {"talking": "talk to people for leads"}}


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


class Everything:
    """A model for every prompt the Crystal harness can send, answering from a hash of all of it: the same prompts get the same answers, and a different
    journal, note, rung, intention or count of anything gives a different one."""

    model_id = "scripted"
    TOOLS = (
        ("press", {"key": "RIGHT", "times": 1}), ("press", {"key": "RIGHT", "times": 3}), ("press", {"key": "RIGHT", "times": 2}), ("press", {"key": "A", "times": 1}),
        ("press", {"key": "B", "times": 1}), ("press", {"key": "UP", "times": 2}), ("press", {"key": "DOWN", "times": 2}), ("go_to", {"place": "door_1"}),
        ("go_to", {"place": "door_0"}), ("talk_to", {"place": "person_1"}), ("note", {"node": "town", "text": "note"}), (None, None), ("press", {"key": "WAIT", "times": 1}),
        ("go_to", {"place": "person_2"}), ("note", {"node": "person", "text": "talk"}),
    )

    def __init__(self, die=None) -> None:
        self.die, self.made, self.mute = die, 0, False  # a mute model answers with nothing usable

    def chat(self, messages: list[Message], *, think, stop=()) -> ModelCall:
        self.made += 1
        if self.made == self.die:
            raise KeyboardInterrupt
        prompt = "\n".join(m.content for m in messages)
        h = zlib.crc32(prompt.encode())
        if self.mute:
            reply = "no idea"
        elif prompt.startswith("Read this dialogue"):
            reply = f"- lead {h % 5}\n- the tide is {h % 3}"
        elif prompt.startswith("A menu"):
            reply = json.dumps({"why": "it looks right", "option": h % 3})
        elif "You may choose: " in prompt:
            allowed = prompt.split("You may choose: ")[1].split("\n")[0].split(", ")
            reply = json.dumps({"why": "x", "tool": "battle_option", "args": {"option": allowed[h % len(allowed)]}, "intention": f"win the fight {h % 2}", "battle_goal": "defeat"})
        elif prompt.startswith("You are the planner"):
            tool, args = self.TOOLS[h % len(self.TOOLS)]
            reply = "I think we should go left" if tool is None else json.dumps({"why": f"because {h % 7}", "tool": tool, "args": args, "intention": f"intention {h // 7 % 4}", "battle_goal": ("defeat", "catch", "flee")[h // 3 % 3]})
        else:
            reply = json.dumps({"why": "pick", "option": "growl"})
        return ModelCall(self.model_id, loggable(messages), reply, None, 100, 10, 0.0)


class Killable(FireRedEnv):
    """An environment whose process dies on its nth press, as a crash or a closed laptop would end it."""

    die_on_press: int | None = None
    presses = 0

    def step(self, action):
        self.presses += 1
        if self.presses == self.die_on_press:
            raise KeyboardInterrupt
        return super().step(action)


def fake_env(tmp_path: Path, die=None) -> Killable:
    state = tmp_path / "start.state"
    env = Killable(FireRedConfig(Path("unused.gba"), state, ObservationMode.STRUCTURED), make_emulator=FakeGBA)
    if not state.exists():
        env.save(state)
    env.die_on_press = die
    return env


def rom_env(tmp_path: Path, die=None) -> Killable:
    env = Killable(FireRedConfig(Path(ROM), Path(STATE), ObservationMode.STRUCTURED, door_kinds=True))
    env.die_on_press = die
    return env


def brock_env(tmp_path: Path, die=None) -> Killable:
    env = Killable(FireRedConfig(Path(ROM), BROCK, ObservationMode.STRUCTURED, door_kinds=True))
    env.die_on_press = die
    return env


def play(run_dir: Path, env, model, *, steps: int, resume: bool = False, config=None, streak=2):
    player = ReAct(model, history_turns=3, reasoning_label="Plan")
    return run(
        run_dir=run_dir, env=env, player=player, goal=GOAL, budgets=Budgets(max_steps=steps, max_error_streak=streak),
        config=config, checkpoint=True, resume=resume,
    )[0]


def log(run_dir: Path) -> list[dict]:
    return [json.loads(line) for line in (run_dir / "trials/000/steps.jsonl").read_text().splitlines()]


def course(run_dir: Path) -> list[dict]:
    """The log without clocks and without the marks resuming leaves."""
    records = [r for r in log(run_dir) if r["kind"] not in ("resume", "trial_end")]
    return [{k: v for k, v in r.items() if k not in ("decision_seconds", "step_seconds")} for r in records]


def counts(result) -> dict:
    return {k: v for k, v in vars(result).items() if k != "wall_seconds"}


def outcome(run_dir: Path) -> dict:
    return {k: v for k, v in json.loads((run_dir / "trials/000/outcome.json").read_text()).items() if k != "wall_seconds"}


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
    with pytest.raises(ValueError, match="one trial"):
        run(run_dir=tmp_path / "x", env=fake_env(tmp_path), player=ReAct(Scripted()), goal=goal, budgets=budgets, trials=2, checkpoint=True)
    assert not (tmp_path / "x").exists()


class Presser:
    """A player that presses RIGHT whether or not its model answers, as the harness's battle handler falls back to a pick by code."""

    name = "presser"

    def __init__(self, down=False):
        self.error = "HTTP 502" if down else None

    def mechanisms(self):
        return {}

    def start_trial(self, goal):
        pass

    def decide(self, observation, legal_actions):
        return Decision(Press("RIGHT"), None, (ModelCall("scripted", [], "", None, None, None, 0.0, error=self.error),))

    def end_trial(self, outcome):
        return Review()

    def checkpoint(self, observation=None):
        return {}

    def restore(self, saved):
        pass


def test_presses_made_while_the_model_was_down_are_played_again(tmp_path):
    """Such a press is a valid step, but no model chose it: a resume goes back to before the outage and is not stopped by its failures."""

    def go_on(down, steps, resume=True):
        return run(
            run_dir=tmp_path / "run", env=fake_env(tmp_path), player=Presser(down), goal=GOAL,
            budgets=Budgets(max_steps=steps, max_error_streak=5), checkpoint=True, resume=resume,
        )[0]

    assert go_on(down=False, steps=3, resume=False).reason == "max_steps"
    for _ in range(2):  # still down at the first resume: it stops again and loses nothing
        stopped = go_on(down=True, steps=20)
        assert (stopped.reason, stopped.steps) == ("model_unavailable", 8)
    resumed = go_on(down=False, steps=20)
    assert (resumed.reason, resumed.steps, resumed.model_calls) == ("max_steps", 20, 20)
    assert not [r for r in log(tmp_path / "run") if r["kind"] == "decision" and any(call.get("error") for call in r["decision"]["calls"])]


# The Crystal harness


class Subclass(CrystalHarness):
    pass


@pytest.mark.parametrize(
    ("options", "why"),
    [({"plan": True}, "plan"), ({"explain_replan": True}, "explain_replan"), ({"knowledge_path": Path("kg.json")}, "knowledge_path")],
)
def test_the_harness_refuses_what_it_cannot_save_whole(tmp_path, options, why):
    harness = CrystalHarness(Everything(), **{**options, **({"knowledge_path": tmp_path / "kg.json"} if "knowledge_path" in options else {})})
    with pytest.raises(ValueError, match=why):
        harness.checkpoint()
    with pytest.raises(ValueError, match=why):
        harness.restore({})
    with pytest.raises(ValueError, match=why):
        run(run_dir=tmp_path / "x", env=fake_env(tmp_path), player=harness, goal=GOAL, budgets=Budgets(max_steps=1), checkpoint=True)
    assert not (tmp_path / "x").exists()


def test_the_harness_refuses_a_subclass_and_a_no_model_control(tmp_path):
    from agents.controls import RandomControl

    with pytest.raises(ValueError, match="a subclass"):
        Subclass(Everything()).checkpoint()
    with pytest.raises(ValueError, match="no-model control"):
        CrystalHarness(RandomControl(seed=1), summarize_dialogue=False).checkpoint()


def harness_for(model, **options) -> CrystalHarness:
    return CrystalHarness(model, backbone=BACKBONE, **options)


def chain_of(*goals: Goal) -> Chain:
    return Chain("crystal-chain", tuple(Level(goal) for goal in goals))


def x_at(x: int) -> Milestone:
    return Milestone(f"x{x}", lambda snapshot: snapshot["x"] >= x)


def crystal(run_dir: Path, env, model, *, goal, milestones, steps: int, resume: bool = False, checkpoint: bool = True, **options):
    return run(
        run_dir=run_dir, env=env, player=harness_for(model, **options), goal=goal, budgets=Budgets(max_steps=steps, max_error_streak=3),
        milestones=milestones, checkpoint=checkpoint, resume=resume,
    )[0]


def fake_case():
    """Walk right: x 5 to 13, then to 21. Each level is met by presses of RIGHT, whichever tool makes them."""
    return {"goal": chain_of(Goal("x13", "Walk to x=13.", {"x": 13}), Goal("x21", "Walk to x=21.", {"x": 21})), "milestones": (x_at(10), x_at(16)), "steps": 120}


def brock_case():
    from experiments.ram_milestones import FIRERED_MILESTONES

    return {"goal": chain_of(Goal("outside", "Leave the gym.", {"map": [3, 2]}), Goal("badges", "Win a second badge.", {"badge_count": 2})), "milestones": FIRERED_MILESTONES, "steps": 250}


CASES = [
    pytest.param(fake_env, fake_case, id="fake"),
    pytest.param(brock_env, brock_case, id="rom", marks=needs_rom),
]


def kill_points(saved: list[int], records: list[dict], cuts: int = 3) -> list[int]:
    """The press each process dies on, read from the uncut run: after a checkpoint of its own (the first after a level was met), on a later
    press of a multi-press tool. Read rather than fixed, because any change to the snapshot changes the scripted model's course."""
    press_of = {r["step"]: r["decision"]["trace"]["press"] for r in records if r["kind"] == "decision" and not r.get("invalid")}
    met = min(r["step"] for r in records if r["kind"] == "level" and r["event"] == "met")
    kills, begun = [], 0
    for _ in range(cuts):
        after = next((c for c in saved if c > begun and (kills or c >= met)), None)
        die = next((s for s in sorted(press_of) if after is not None and s > after and press_of[s] >= 2), None)
        if die is None:
            break
        kills.append(die - begun)
        begun = max(c for c in saved if c < die)
    return kills


@pytest.mark.parametrize(("make_env", "case"), CASES)
def test_a_killed_crystal_trial_resumed_in_new_processes_plays_the_course_of_one_never_cut(tmp_path, monkeypatch, make_env, case):
    case = case()
    plain = crystal(tmp_path / "plain", make_env(tmp_path), Everything(), checkpoint=False, **case)
    saved, original = [], checkpoints.save
    monkeypatch.setattr(checkpoints, "save", lambda trial_dir, env, state: (saved.append(state["result"]["steps"]), original(trial_dir, env, state))[1])
    whole = crystal(tmp_path / "whole", make_env(tmp_path), Everything(), **case)
    monkeypatch.undo()
    kills = kill_points(saved, log(tmp_path / "whole"))
    assert len(kills) >= 2, f"the uncut run leaves room for only {len(kills)} cuts"
    assert course(tmp_path / "plain") == course(tmp_path / "whole"), "taking checkpoints does not change the play"
    # each process dies on its nth press, so a cut falls inside a tool, and the next one inside the next
    for index, die in enumerate(kills):
        with pytest.raises(KeyboardInterrupt):
            crystal(tmp_path / "cut", make_env(tmp_path, die=die), Everything(), resume=index > 0, **case)
    resumed = crystal(tmp_path / "cut", make_env(tmp_path), Everything(), resume=True, **case)
    assert course(tmp_path / "cut") == course(tmp_path / "whole")
    assert counts(resumed) == counts(whole) and outcome(tmp_path / "cut") == outcome(tmp_path / "whole")
    records = log(tmp_path / "cut")
    resumes = [i for i, r in enumerate(records) if r["kind"] == "resume"]
    assert len(resumes) == len(kills)
    assert any(r["kind"] == "level" and r["event"] == "met" for r in records[: resumes[0]]), "a level changed before the first cut"
    assert whole.levels_reached >= 1 and resumed.levels == whole.levels and resumed.milestones == whole.milestones
    started = [0] + [records[i]["step"] for i in resumes]  # the step each process began at
    press_of = {r["step"]: r["decision"]["trace"]["press"] for r in log(tmp_path / "whole") if r["kind"] == "decision" and not r.get("invalid")}
    assert [press_of[begun + die] >= 2 for begun, die in zip(started, kills, strict=False)] == [True] * len(kills), "each cut fell on a later press of a multi-press tool"
    assert all(records[i]["discarded"]["records"] >= 1 for i in resumes)


def test_checkpoints_land_where_a_tool_has_ended(tmp_path, monkeypatch):
    """The runner saves after the presses that end a tool, never between them: a tool in flight is a generator and cannot be saved."""
    saved = []
    original = checkpoints.save

    def spy(trial_dir, env, state):
        saved.append(state["result"]["steps"])
        original(trial_dir, env, state)

    monkeypatch.setattr(checkpoints, "save", spy)
    from agents.models import ScriptedModel

    model = ScriptedModel(lambda messages: json.dumps({"why": "x", "tool": "press", "args": {"key": "RIGHT", "times": 3}, "intention": "walk"}))
    crystal(tmp_path / "run", fake_env(tmp_path), model, goal=Goal("far", "Walk.", {"x": 99}), milestones=None, steps=13)
    assert saved == [0, 3, 6, 9, 12]


def test_a_tool_in_flight_is_not_saved_and_peeking_changes_nothing():
    from agents.models import ScriptedModel

    model = ScriptedModel(lambda messages: json.dumps({"why": "x", "tool": "press", "args": {"key": "A", "times": 2}, "intention": "wait"}))
    harness = CrystalHarness(model)
    harness.start_trial("Wait.")
    state = {"context": "overworld", "map": "1.1", "position": [1, 1], "controls": {"confirm": "A", "cancel": "B"}}
    seen = Observation(ObservationMode.STRUCTURED, 0, None, state)
    assert harness.checkpoint(seen) is not None  # nothing runs yet
    assert harness.decide(seen, LEGAL).action.key == "A"
    assert harness.checkpoint(seen) is None and harness.checkpoint(seen) is None  # the second press is still to come
    assert harness.decide(seen, LEGAL).action.key == "A"
    saved = harness.checkpoint(seen)  # the tool has nothing left to press
    assert saved is not None and saved["running"]["end"] == ["done", "pressed A x2"]
    fresh = CrystalHarness(model)
    fresh.restore(json.loads(json.dumps(saved)))
    assert [(d.action.key, d.trace["events"]) for d in (harness.decide(seen, LEGAL), harness.decide(seen, LEGAL))] == [
        (d.action.key, d.trace["events"]) for d in (fresh.decide(seen, LEGAL), fresh.decide(seen, LEGAL))
    ]


# Every attribute of a played player comes back


EXEMPT = {
    "_legal": "overwritten at the start of every decide, before anything reads it",
    "last_rows": "the last retrieval's ranking, rewritten by every `relevant` call before it is read",
}


def plain(value):
    """A value as comparable data that keeps the types sets, tuples and Counters have; models and generators are named, not compared."""
    if value is None or isinstance(value, bool | int | float | str):
        return value
    if isinstance(value, Mapping):
        return (type(value).__name__, {repr(plain(k)): plain(v) for k, v in value.items()})
    if isinstance(value, set | frozenset):
        return (type(value).__name__, sorted(repr(plain(v)) for v in value))
    if isinstance(value, list | tuple):
        return (type(value).__name__, [plain(v) for v in value])
    if hasattr(value, "chat"):
        return "a model"
    if hasattr(value, "send"):
        return "a generator"
    if isinstance(value, Journal):
        return ("Journal", plain(value.entries), plain([value._stats.get(id(entry)) for entry in value.entries]))
    if hasattr(value, "__dict__"):
        return (type(value).__name__, {name: plain(v) for name, v in vars(value).items() if name not in EXEMPT and name != "_stats" or name == "_stats" and not isinstance(value, Journal)})
    return repr(value)


def names(value, seen=None) -> set[str]:
    """Every attribute name of an object and of the objects it holds."""
    seen = set() if seen is None else seen
    found = set()
    if hasattr(value, "__dict__") and not hasattr(value, "chat") and id(value) not in seen:
        seen.add(id(value))
        for name, held in vars(value).items():
            found.add(name)
            found |= names(held, seen)
    return found


class Menu:
    """A menu that comes back after a choice, as a shop's "anything else?" does: a second choice here takes the exit."""

    def __init__(self) -> None:
        self.shown = 0

    def observe(self) -> Observation:
        menu = {"prompt": "Anything else?", "options": ["BUY", "SELL", "QUIT"], "cursor": 0, "exit": 2}
        return Observation(ObservationMode.STRUCTURED, 0, None, {"context": "menu", "map": "5.3", "position": [2, 5], "menu": menu, "controls": ShopLoop().observe().state["controls"]})

    def step(self, key: str) -> None:
        self.shown += 1


def phases():
    """Screens that between them move every part of the harness: handler cycles, menus, busy waits, game events, a fight with no move left, plain walking.
    Each is (what the game shows, what a press does, decisions, the decision from which the model answers nothing usable)."""
    shop, menu, lab, fight, lab_late, shop_again = ShopLoop(), Menu(), Lab(deliver_at=3), Fight(run=True), Lab(deliver_at=2), ShopLoop()
    return [
        (shop.observe, shop.step, 70, None),
        (menu.observe, menu.step, 12, None),
        (lab.observe, lab.step, 14, None),
        (lambda: observed(fight.state()), fight.press, 40, None),
        (lab_late.observe, lab_late.step, 30, 2),
        (shop_again.observe, shop_again.step, 20, None),
    ]


@pytest.mark.parametrize("policy", [{}, {"utility_retrieval": True, "memory_decay": True, "notes_shown": 2}], ids=["plain", "memory"])
def test_everything_a_played_harness_holds_comes_back_whenever_it_can_be_saved(policy):
    moved, saved_at, fresh = set(), 0, harness_for(Everything(), **policy)
    harness = harness_for(Everything(), **policy)
    harness.start_trial("Fetch the parcel, then win the fight.")
    for observe, step, limit, mute_from in phases():
        for turn in range(limit):
            harness.model.mute = mute_from is not None and turn >= mute_from
            observation = observe()
            state = harness.checkpoint(observation)
            if state is not None:
                saved_at += 1
                again = harness_for(Everything(), **policy)
                again.restore(json.loads(json.dumps(state)))
                assert plain(again) == plain(harness)
                assert names(again) == names(harness)
                fresh.start_trial("")
                moved |= {name for name, value in vars(harness).items() if plain(value) != plain(vars(fresh)[name])}
                for part in ("_ladder", "_cycles", "_journal", "knowledge", "_specialists"):
                    moved |= {f"{part}.{name}" for name, value in vars(getattr(harness, part)).items() if plain(value) != plain(vars(getattr(fresh, part))[name])}
            decision = harness.decide(observation, LEGAL)
            if decision.action is None:
                continue
            step(decision.action.key)
    assert saved_at > 40
    private = {name for name in vars(harness) if name.startswith("_")} - {"_example_replies", "_specialists", "_legal", "_plan_run", "_bad_plan", "_clock"}  # a plan run and its bad plan are refused, not saved
    private -= set() if harness.policy.active else {"_shown_notes", "_chosen_notes"}
    assert private - moved == set(), f"the scenario never changed these, so a lost one would go unnoticed: {sorted(private - moved)}"


def test_the_comparison_notices_state_that_is_not_saved():
    harness = harness_for(Everything())
    harness.start_trial("Go.")
    harness.decide(Lab(deliver_at=0).observe(), LEGAL)
    state = json.loads(json.dumps(harness.checkpoint(Lab(deliver_at=0).observe())))
    harness._added_later = {"seen": 1}  # what a future change would add without covering it in `checkpoint`
    again = harness_for(Everything())
    again.restore(state)
    assert plain(again) != plain(harness) and names(again) != names(harness)
    assert set(EXEMPT) <= names(harness) | {"last_rows"}


def test_the_comparison_tells_sets_tuples_lists_and_counters_apart():
    """The test above is what makes `restore` give back the same types, so the comparison must see a list where a tuple was."""
    assert plain({1, 2}) != plain([1, 2]) and plain((1, 2)) != plain([1, 2]) and plain(Counter(a=1)) != plain({"a": 1}) and plain(frozenset({1})) != plain({1})
    assert plain({("a", 1), ("b", 2)}) == plain({("b", 2), ("a", 1)}) and plain({"a": (1, 2)}) != plain({"a": [1, 2]})

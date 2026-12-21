"""Two battle choices the harness used to make by itself, from the second-badge Opus run.

"Delete a move to make room for POISONPOWDER?" read as a message, so the battle handler confirmed it and the list
behind it: the first move, the only plain attack, was gone without a model call (step 532). Later no move with uses
left did damage, and the battle model opened the bag turn after turn (from step 3024). `LearnPrompt` and `Fight` play
those screens; tests/test_firered_rom.py has the same two on the ROM, from saves of that run.
"""

from __future__ import annotations

import json

import pytest

from agents.controls import RandomControl
from agents.harness import CrystalHarness
from agents.harness.battle import spent
from agents.harness.specialists import Specialists
from agents.models import ScriptedModel
from environments.protocol import Observation, ObservationMode, Press

LEGAL = [Press(k) for k in ("UP", "DOWN", "LEFT", "RIGHT", "A", "B", "WAIT")]
CONTROLS = {"up": "UP", "down": "DOWN", "left": "LEFT", "right": "RIGHT", "confirm": "A", "cancel": "B", "wait": "WAIT"}


def observed(state) -> Observation:
    return Observation(ObservationMode.STRUCTURED, 0, None, {"map": "3.21", "position": [36, 6], "controls": CONTROLS, **state})


def play(harness, env, presses):
    """Decide and press until the fight's screen is done; returns the keys and the trace events."""
    keys, events = [], []
    for _ in range(presses):
        if env.done():
            break
        decision = harness.decide(observed(env.state()), LEGAL)
        keys.append(decision.action.key)
        events += decision.trace["events"]
        env.press(decision.action.key)
    return keys, events


def of_type(events, kind):
    return [event for event in events if event["type"] == kind]


# Forgetting a move for a new one


class LearnPrompt:
    """The game's screens: a yes/no box, the move list behind YES, and "Stop learning?" behind NO, with waits between."""

    def __init__(self, in_battle: bool = True) -> None:
        self.in_battle = in_battle
        self.moves = ["tackle", "growl", "leech seed", "vine whip"]
        self.screen, self.cursor, self.waits, self.then = "ask", 0, 0, ""

    def done(self) -> bool:
        return self.screen == "closed"

    def state(self):
        prompt = self.battle()
        return {"context": "battle", "battle": prompt} if self.in_battle else {"context": "menu", "learn_move": prompt["learn_move"]}

    def battle(self):
        rows = {"ask": [0, 0, 0, 0, 1], "stop": [1, 1, 1, 1, 0], "list": [0, 1, 2, 3, 4]}.get(self.screen)
        options = []
        for name, row in zip([*self.moves, "skip"], rows or []):
            keys = ["DOWN" if row > self.cursor else "UP"] * abs(row - self.cursor) + ["A"]
            options.append({"id": name, "kind": "skip", "keys": keys} if name == "skip" else {"id": name, "kind": "forget", "power": 35, "keys": keys})
        return {"options": [], "message": "Delete a move to make room for POISONPOWDER?", "learn_move": {"new": {"id": "poisonpowder", "power": 0}, "options": options}}

    def _go(self, screen: str) -> None:
        self.screen, self.then, self.waits, self.cursor = "between", screen, 2, 0

    def press(self, key: str) -> None:
        if self.screen == "between":
            self.waits -= 1
            if self.waits == 0:
                self.screen = self.then
        elif key in ("UP", "DOWN"):
            self.cursor += 1 if key == "DOWN" else -1
        elif key == "A" and self.screen == "ask":
            self._go("list" if self.cursor == 0 else "stop")
        elif key == "A" and self.screen == "list":
            if self.cursor < 4:
                self.moves[self.cursor] = "poisonpowder"
            self._go("closed" if self.cursor < 4 else "stop")
        elif key == "A" and self.screen == "stop":
            self._go("closed" if self.cursor == 0 else "ask")


def learning_harness(reply):
    model = ScriptedModel(lambda messages: reply)
    harness = CrystalHarness(model)
    harness.start_trial("win")
    return harness, model


@pytest.mark.parametrize("in_battle", [True, False])
@pytest.mark.parametrize(
    ("choice", "left"),
    [
        ("growl", ["tackle", "poisonpowder", "leech seed", "vine whip"]),
        ("vine whip", ["tackle", "growl", "leech seed", "poisonpowder"]),
        ("skip", ["tackle", "growl", "leech seed", "vine whip"]),
    ],
)
def test_the_model_says_which_move_to_forget_or_to_skip_the_new_one(choice, left, in_battle):
    harness, model = learning_harness(json.dumps({"why": "keep the attacks", "option": choice}))
    env = LearnPrompt(in_battle)
    keys, events = play(harness, env, 60)
    assert env.done() and env.moves == left
    assert len(model.calls) == 1, "one question for the whole prompt"
    assert of_type(events, "learn_move") == [{"type": "learn_move", "new": "poisonpowder", "allowed": ["tackle", "growl", "leech seed", "vine whip", "skip"], "choice": choice, "why": "keep the attacks"}]
    assert keys.count("A") == 2, "a confirm on each of the two screens, none while nothing takes input"


def test_the_question_shows_the_moves_and_not_the_presses():
    harness, model = learning_harness('{"why": "", "option": "skip"}')
    play(harness, LearnPrompt(), 1)
    system, user = (m["content"] for m in model.calls[0].messages)
    assert "forget" in system and "poisonpowder" in user and "'id': 'tackle', 'power': 35" in user and "keys" not in user


@pytest.mark.parametrize("reply", ["no idea", '{"option": "poisonpowder"}', '{"option": 0}'])
def test_an_unusable_answer_forgets_nothing(reply):
    harness, _ = learning_harness(reply)
    env = LearnPrompt()
    _, events = play(harness, env, 60)
    assert env.done() and env.moves == ["tackle", "growl", "leech seed", "vine whip"]
    assert of_type(events, "learn_move")[0]["choice"] == "skip"


def test_other_agents_specialists_answer_it_outside_a_battle_too():
    model = ScriptedModel(lambda messages: '{"option": "skip"}')
    handled = Specialists(model).route(observed(LearnPrompt(in_battle=False).state()).state, {"confirm": "A", "cancel": "B"})
    assert (handled.run.handler, handled.run.tool, handled.events[0]["choice"]) == ("menu", "learn_move", "skip")


def test_one_long_answer_is_not_a_handler_cycle_but_a_prompt_that_keeps_coming_back_is():
    harness, model = learning_harness('{"option": "skip"}')
    cycles = []
    for _ in range(4):
        _, events = play(harness, LearnPrompt(in_battle=False), 60)
        events += harness.decide(observed({"context": "busy"}), LEGAL).trace["events"]  # the menu behind it
        cycles.append(len(of_type(events, "handler_cycle")))
    assert cycles == [0, 0, 0, 1]


def test_a_control_answers_without_a_model_call():
    harness = CrystalHarness(RandomControl(seed=1), summarize_dialogue=False)
    harness.start_trial("win")
    env = LearnPrompt()
    _, events = play(harness, env, 60)
    assert env.done() and len(of_type(events, "learn_move")) == 1


# A fight with no damaging move left


class Fight:
    """Four moves, the two attacks out of uses, and a fallback that appears once every move is. The bag changes nothing."""

    def __init__(self, uses=(2, 3, 0, 0), *, run=False, hp=2) -> None:
        self.uses = dict(zip(("sleep powder", "growl", "leech seed", "vine whip"), uses))
        self.run, self.hp, self.fled, self.bag_opened = run, hp, False, 0
        self.keys: list[str] = []

    def done(self) -> bool:
        return self.hp <= 0 or self.fled

    def state(self):
        return {"context": "battle", "battle": self.battle()}

    def battle(self):
        options = [
            {"id": name, "kind": "attack" if name == "vine whip" else "status", "power": 35 if name == "vine whip" else 0, "uses_left": left, "effectiveness": 0.5, "keys": ["A", str(index)]}
            for index, (name, left) in enumerate(self.uses.items())
        ]
        if not any(self.uses.values()):
            options.append({"id": "struggle", "kind": "fallback", "power": 50, "keys": ["A"]})
        options.append({"id": "bag", "kind": "item", "keys": ["RIGHT", "A"]})
        if self.run:
            options.append({"id": "run", "kind": "flee", "keys": ["DOWN", "A"]})
        return {"options": options, "opponent": {"hp": self.hp, "max_hp": 32, "catchable": self.run}}

    def press(self, key: str) -> None:
        self.keys.append(key)
        if self.keys[-2:] == ["RIGHT", "A"]:
            self.bag_opened += 1
            self.keys = []
        elif self.keys[-2:] == ["DOWN", "A"]:
            self.fled = True
        elif key.isdigit():
            self.uses[list(self.uses)[int(key)]] -= 1
            self.keys = []
        elif key == "A" and not any(self.uses.values()):
            self.hp -= 1
            self.keys = []


def fighting_harness(plan, battle_goal="defeat"):
    """`plan(prompt)` is the planner's tool call; the battle model always wants the bag, as it did in the run."""
    planned = []

    def reply(messages):
        if messages[0].content.startswith("You are the planner"):
            planned.append(messages[1].content)
            return json.dumps({"why": "reach the fallback", "intention": "win", "battle_goal": battle_goal, **plan(messages[1].content)})
        return '{"why": "it may hold something useful", "option": "bag"}'

    model = ScriptedModel(reply)
    harness = CrystalHarness(model)
    harness.start_trial("win")
    harness._battle_goal = battle_goal
    return harness, model, planned


def choose(option):
    return lambda prompt: {"tool": "battle_option", "args": {"option": option}}


def test_with_no_damaging_move_left_the_planner_chooses_and_the_fallback_is_reached():
    harness, model, planned = fighting_harness(choose("growl"))
    env = Fight()
    _, events = play(harness, env, 60)
    assert env.hp == 0 and env.bag_opened == 0
    assert len(planned) == 1 and len(model.calls) == 1, "its choice is repeated without asking again"
    assert "You may choose: sleep powder, growl\n" in planned[0] and "bag: it does no damage" in planned[0]
    assert [e["choice"] for e in of_type(events, "battle")] == ["growl", "growl", "sleep powder", "sleep powder", "struggle", "struggle"]


def test_the_planners_choice_is_asked_for_again_once_it_runs_out():
    harness, _, planned = fighting_harness(lambda prompt: choose("growl" if "growl" in prompt.split("You may choose: ")[1].split("\n")[0] else "sleep powder")(prompt))
    env = Fight(run=True)
    play(harness, env, 8)  # two presses a turn
    assert env.uses["growl"] == 0 and env.uses["sleep powder"] == 1 and len(planned) == 2


def test_running_stays_available():
    harness, _, planned = fighting_harness(choose("run"))
    env = Fight(run=True)
    play(harness, env, 10)
    assert env.fled and "You may choose: sleep powder, growl, run\n" in planned[0]


def test_the_planners_own_presses_are_not_overridden():
    harness, model, planned = fighting_harness(lambda prompt: {"tool": "press", "args": {"key": "LEFT"}})
    keys, _ = play(harness, Fight(), 3)
    assert keys == ["LEFT"] * 3 and len(planned) == len(model.calls) == 3


def test_the_planner_cannot_pick_an_option_that_is_ruled_out():
    replies = iter(["bag", "vine whip", "growl"])
    harness, _, _ = fighting_harness(lambda prompt: choose(next(replies))(prompt))
    env = Fight()
    keys, events = play(harness, env, 2)
    assert keys == ["A", "1"]
    failed = [e["result"] for e in of_type(events, "tool_end") if e["outcome"] == "failed"]
    assert [text.split(" cannot")[0] for text in failed] == ["'bag'", "'vine whip'"]


def test_a_damaging_move_with_uses_left_keeps_the_battle_model_and_its_bag():
    harness, model, planned = fighting_harness(choose("growl"))
    env = Fight(uses=(2, 3, 0, 5))
    play(harness, env, 2)
    assert env.bag_opened == 1 and planned == [] and len(model.calls) == 1


def test_spent_means_no_move_with_uses_left_can_do_damage():
    fight = Fight().battle()
    assert spent(fight, "defeat") and not spent(Fight(uses=(2, 3, 0, 1)).battle(), "defeat")
    assert spent(Fight(uses=(0, 0, 0, 0)).battle(), "defeat"), "the fallback is not a reason to open the bag"
    immune = [{"id": "tackle", "kind": "attack", "power": 35, "uses_left": 9, "effectiveness": 0.0}]
    assert spent({"options": immune}, "defeat")
    assert not spent({"options": []}, "defeat"), "a message is not a menu"
    assert spent(fight, "catch"), "a trainer's creature cannot be caught"
    assert not spent(Fight(run=True).battle(), "catch"), "catching one needs the bag"


def test_other_agents_battle_specialist_does_not_offer_the_bag_either():
    asked = []
    model = ScriptedModel(lambda messages: asked.append(messages[1].content) or '{"option": "bag"}')
    handled = Specialists(model).route(observed(Fight().state()).state, {"confirm": "A", "cancel": "B"})
    event = handled.events[0]
    assert event["allowed"] == ["sleep powder", "growl"] and event["choice"] in event["allowed"]
    assert "- bag: it does no damage" in asked[0]


# Switching to another party member


class Switch:
    """The screens of a switch: the battle menu (or the party screen at once, after a faint), the party screen, the member's menu."""

    PARTY = ["bulbasaur", "pidgey", "meowth"]

    def __init__(self, *, forced=False, able=("pidgey", "meowth"), uses_left=20) -> None:
        self.forced, self.able, self.uses_left = forced, able, uses_left
        self.screen, self.cursor, self.row, self.waits, self.then, self.out = ("party" if forced else "menu"), 0, 0, 0, "", "bulbasaur"

    def done(self) -> bool:
        return self.out != "bulbasaur" or self.screen == "attacked"

    def state(self):
        return {"context": "battle", "battle": self.battle()}

    def battle(self):
        def switch(name, keys):
            return {"id": f"switch to {name}", "kind": "switch", "name": name.upper(), "hp": 20, "max_hp": 30, "moves": [{"id": "gust", "power": 40}], "keys": keys}

        tackle = {"id": "tackle", "kind": "attack", "power": 35, "uses_left": self.uses_left, "keys": ["A", "A"]}
        options = {
            "menu": [tackle, {"id": "growl", "kind": "status", "power": 0, "uses_left": 5, "keys": ["A", "RIGHT", "A"]}, *[switch(name, ["A"] if self.cursor else ["DOWN", "A"]) for name in self.able], {"id": "bag", "kind": "item", "keys": ["RIGHT", "A"]}],
            "party": [switch(name, ["DOWN"] * (self.PARTY.index(name) - self.row) + ["UP"] * (self.row - self.PARTY.index(name)) + ["A"]) for name in self.able],
            "member": [switch(name, ["A"] if self.PARTY.index(name) == self.row else ["B"]) for name in self.able],
        }.get(self.screen, [])
        if options and not self.forced and self.screen != "menu":
            options = [{"id": "stay", "kind": "stay", "keys": ["B"]}, *options]
        return {"active": {"name": self.out.upper(), "hp": 0 if self.forced else 9, "max_hp": 35}, "opponent": {"name": "GEODUDE", "hp": 30}, "options": options, "message": ""}

    def press(self, key: str) -> None:
        if self.screen == "between":
            self.waits -= 1
            if self.waits == 0:
                self.screen = self.then
                if self.then == "sent":
                    self.out = self.PARTY[self.row]
        elif self.screen == "menu":
            if key == "A" and self.cursor == 0:
                self.screen = "attacked"
            elif key == "A":
                self.screen, self.waits, self.then = "between", 2, "party"
            elif key == "DOWN":
                self.cursor = 2
        elif self.screen == "party":
            self.row += {"DOWN": 1, "UP": -1}.get(key, 0)
            if key == "A":
                self.screen = "member"
        elif self.screen == "member" and key == "A":
            assert self.PARTY[self.row] in self.able, "the game refuses a fainted one"
            self.screen, self.waits, self.then = "between", 4, "sent"


def test_a_switch_is_followed_to_its_end_on_one_model_call():
    prompts = []
    model = ScriptedModel(lambda messages: prompts.append(messages[-1].content) or json.dumps({"why": "", "option": "switch to meowth"}))
    harness = CrystalHarness(model)
    harness.start_trial("win")
    env = Switch()
    keys, events = play(harness, env, 40)
    assert env.out == "meowth" and len(prompts) == 1
    assert keys == ["DOWN", "A", "WAIT", "WAIT", "DOWN", "DOWN", "A", "A", "WAIT", "WAIT", "WAIT", "WAIT"]
    assert [e["choice"] for e in of_type(events, "battle")] == ["switch to meowth"]
    assert "Your fighter now: {'name': 'BULBASAUR', 'hp': 9" in prompts[0]


def test_without_a_switch_on_offer_the_battle_prompt_is_as_before():
    prompts = []
    model = ScriptedModel(lambda messages: prompts.append(messages[-1].content) or json.dumps({"why": "", "option": "tackle"}))
    harness = CrystalHarness(model)
    harness.start_trial("win")
    play(harness, Switch(able=()), 5)
    assert prompts[0].startswith("Battle goal: defeat\nOpponent: {'name': 'GEODUDE', 'hp': 30}\nOptions you may choose:\n")


@pytest.mark.parametrize(("able", "calls"), [(("meowth",), 0), (("pidgey", "meowth"), 1)])
def test_after_a_faint_the_model_is_asked_only_when_there_is_a_choice(able, calls):
    model = ScriptedModel(lambda messages: json.dumps({"why": "", "option": "switch to meowth"}))
    harness = CrystalHarness(model)
    harness.start_trial("win")
    env = Switch(forced=True, able=able)
    _, events = play(harness, env, 40)
    assert env.out == "meowth" and len(model.calls) == calls


def test_a_reply_that_names_no_option_attacks_at_the_menu_and_sends_someone_in_after_a_faint():
    for forced, out in ((False, "bulbasaur"), (True, "pidgey")):
        harness = CrystalHarness(ScriptedModel(lambda messages: "no idea"))
        harness.start_trial("win")
        env = Switch(forced=forced)
        play(harness, env, 40)
        assert env.out == out and env.done()


def test_with_no_damaging_move_left_the_planner_is_told_a_switch_is_a_way_out():
    prompts = []
    plan = {"why": "growl does nothing", "tool": "battle_option", "args": {"option": "switch to pidgey"}, "intention": "win"}
    model = ScriptedModel(lambda messages: prompts.append(messages[-1].content) or json.dumps(plan))
    harness = CrystalHarness(model)
    harness.start_trial("win")
    env = Switch(uses_left=0)
    play(harness, env, 40)
    assert env.out == "pidgey" and len(prompts) == 1
    assert "A switch option sends in that party member" in prompts[0] and "'name': 'PIDGEY'" in prompts[0]


def test_a_switch_that_is_no_longer_offered_ends_the_tool():
    from agents.harness import tools

    run = tools.ToolRun("battle", "choose", {}, tools.switch_member(Switch().battle(), "switch to meowth", CONTROLS), {})
    env = Switch(able=("pidgey",))
    run.advance(observed(env.state()))
    end = run.advance(observed(env.state()))
    assert end.outcome == "failed" and "no longer" in end.result

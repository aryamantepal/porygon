"""The shop-menu loop from the first-badge Opus run, replayed against the Crystal harness.

The clerk's "Is there anything else I can do?" sat in a dialogue box with an undescribed menu
under it. The dialogue handler confirmed it (opening the buy list), the busy handler waited and
then backed out with cancel, and the box came back: 16 presses a lap, about 1,340 laps a trial,
and not one model call, so the stuck ladder never fired. `ShopLoop` plays the same screens.
"""

from __future__ import annotations

import json

from agents.harness import CrystalHarness
from agents.harness.stuck import HandlerCycles
from agents.models import ScriptedModel
from agents.protocol import TrialOutcome
from environments.protocol import Observation, ObservationMode, Press

LEGAL = [Press(k) for k in ("UP", "DOWN", "LEFT", "RIGHT", "A", "B", "WAIT")]
CONTROLS = {"up": "UP", "down": "DOWN", "left": "LEFT", "right": "RIGHT", "confirm": "A", "cancel": "B", "wait": "WAIT"}
ROOM = {"map": "5.3", "position": [2, 5], "grid": ["#####", "#...#", "#...#", "#...#", "#...#", "#...#", "#####"], "places": [{"id": "person_1", "role": "person", "position": [2, 3]}], "controls": CONTROLS}
ANYTHING_ELSE = "Is there anything else I can do?"
# Hand-back within this many presses of the loop starting: three laps of 16, with room to spare.
N = 60


class ShopLoop:
    """The logged screens: confirm pages the text, then opens the buy list; cancel closes it; cancel on the box leaves."""

    def __init__(self) -> None:
        self.screen, self.confirms = "anything_else", 0

    def observe(self) -> Observation:
        state = dict(ROOM)
        if self.screen == "anything_else":
            state.update(context="dialogue", dialogue={"text": ANYTHING_ELSE, "more": False})
        elif self.screen == "left":
            state.update(context="overworld")
        else:  # the buy list, then the frame it takes to close: the adapter cannot describe either
            state.update(context="busy")
        return Observation(ObservationMode.STRUCTURED, 0, None, state)

    def step(self, key: str) -> None:
        if self.screen == "anything_else":
            if key == "A":
                self.confirms += 1
                if self.confirms == 6:  # the first five pressed while the text still printed
                    self.screen, self.confirms = "buy_list", 0
            elif key == "B":
                self.screen = "left"
        elif self.screen == "buy_list" and key == "B":
            self.screen = "closing"
        elif self.screen == "closing":
            self.screen = "anything_else"


def shop_planner():
    """Planner replies cancel; the dialogue summary gets a fixed lead."""
    asked = []

    def reply(messages):
        first = messages[0].content
        if first.startswith("Read this dialogue"):
            return "- The clerk offers to help."
        asked.append(messages[1].content)
        return json.dumps({"why": "the handlers keep reopening the buy list", "tool": "press", "args": {"key": "B"}, "intention": "leave the shop"})

    return ScriptedModel(reply), asked


def play(harness, env, presses):
    decisions = []
    for _ in range(presses):
        decision = harness.decide(env.observe(), LEGAL)
        decisions.append(decision)
        env.step(decision.action.key)
        if env.screen == "left":
            break
    return decisions


def test_handler_cycle_hands_the_shop_loop_to_the_planner_within_n_presses():
    model, asked = shop_planner()
    harness = CrystalHarness(model)
    harness.start_trial("Fetch the parcel from the shop in the next town north.")
    env = ShopLoop()
    decisions = play(harness, env, 500)
    handlers = [d.trace["handler"] for d in decisions]
    assert "planner" in handlers[:N], handlers
    first = handlers.index("planner")
    events = [e for d in decisions for e in d.trace["events"]]
    cycles = [e for e in events if e["type"] == "handler_cycle"]
    plans = [e for e in events if e["type"] == "plan"]
    assert len(cycles) == 1 and set(cycles[0]["keys"]) == {"A", "WAIT", "B"}
    # the ladder counted it: the planner's first turn here starts a rung up, and the prompt says what looped
    assert plans[0]["rung"] == "remember"
    assert "went in circles" in asked[0] and ANYTHING_ELSE in asked[0]
    # the planner's cancel left the menu
    assert env.screen == "left" and decisions[first].action.key == "B"
    assert "Handler cycles handed to the planner: 1" in harness.end_trial(TrialOutcome(False, "level_max_steps", len(decisions))).trace["summary"]


def test_without_the_hand_back_the_loop_never_calls_the_planner():
    """The bug as it was: 500 presses round the loop, no planner turn."""
    model, asked = shop_planner()
    harness = CrystalHarness(model, handler_cycle_limit=0)
    harness.start_trial("Fetch the parcel from the shop in the next town north.")
    env = ShopLoop()
    decisions = play(harness, env, 500)
    assert len(decisions) == 500 and asked == [] and env.screen != "left"
    assert {d.trace["handler"] for d in decisions} == {"dialogue", "busy"}


def test_a_run_of_one_press_on_one_screen_is_not_a_cycle():
    """A long message or a cutscene repeats one pair back to back; only a pair coming back after others counts."""
    cycles = HandlerCycles(3)
    state = {"context": "dialogue", "map": "1", "position": [0, 0], "dialogue": {"text": "..."}}
    assert not any(cycles.press(state, "A") for _ in range(200))
    other = {**state, "dialogue": {"text": "next page"}}
    # the first lap only meets `other`; each lap after it revisits both pairs
    laps = [cycles.press(state, "A") or cycles.press(other, "A") for _ in range(4)]
    assert laps == [False, False, False, True]


class DescribedShop(ShopLoop):
    """The same shop once the adapter describes the clerk's menu (adapter 8): BUY / SELL / SEE YA!, exit 2."""

    def __init__(self) -> None:
        super().__init__()
        self.screen, self.cursor = "menu", 0

    def observe(self) -> Observation:
        if self.screen != "menu":
            return super().observe()
        prompt = "Hi, there! May I help you?" if self.confirms == 0 else ANYTHING_ELSE
        menu = {"name": "shop", "prompt": prompt, "options": ["BUY", "SELL", "SEE YA!"], "cursor": self.cursor, "exit": 2}
        return Observation(ObservationMode.STRUCTURED, 0, None, {**ROOM, "context": "menu", "menu": menu})

    def step(self, key: str) -> None:
        if self.screen == "menu":
            if key in ("UP", "DOWN"):
                self.cursor = max(0, min(2, self.cursor + (1 if key == "DOWN" else -1)))
            elif key == "B" or (key == "A" and self.cursor == 2):
                self.screen = "left"
            elif key == "A":
                self.screen, self.confirms = "buy_list", self.confirms + 1
        elif self.screen == "buy_list" and key == "B":
            self.screen = "closing"
        elif self.screen == "closing":
            self.screen, self.cursor = "menu", 0


def test_a_menu_that_comes_back_after_a_choice_takes_its_exit():
    """The model buys once; when the clerk asks again, code takes SEE YA! with no second menu call."""
    menu_calls = []

    def reply(messages):
        if messages[0].content.startswith("A menu in a video game"):
            menu_calls.append(messages[0].content)
            return '{"why": "look at the wares", "option": 0}'
        return json.dumps({"why": "x", "tool": "press", "args": {"key": "B"}, "intention": "x"})

    harness = CrystalHarness(ScriptedModel(reply))
    harness.start_trial("Buy something.")
    env = DescribedShop()
    decisions = play(harness, env, 100)
    menus = [e for d in decisions for e in d.trace["events"] if e["type"] == "menu"]
    assert env.screen == "left" and len(menu_calls) == 1
    assert [m["choice"] for m in menus] == [0, 2] and "exit option" in menus[1]["why"]
    assert [d.action.key for d in decisions[-3:]] == ["DOWN", "DOWN", "A"]

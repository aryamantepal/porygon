"""The intention follows the game's own record of progress, not the planner's memory of it.

In the first-badge Opus run the planner's intention still named the parcel errand after the
professor had taken the parcel, and it walked back towards the shop. The snapshot's `events`
(adapter flags) say when an errand is done; when one turns true the old intention is dropped and
the next planner prompt names the event.
"""

from __future__ import annotations

import json

from agents.harness import CrystalHarness
from agents.models import ScriptedModel
from environments.protocol import Observation, ObservationMode, Press

LEGAL = [Press(k) for k in ("UP", "DOWN", "LEFT", "RIGHT", "A", "B", "WAIT")]
CONTROLS = {"up": "UP", "down": "DOWN", "left": "LEFT", "right": "RIGHT", "confirm": "A", "cancel": "B", "wait": "WAIT"}
ERRAND = "walk back to the shop for the parcel"


class Lab:
    """An open room; the game records the parcel as delivered after `deliver_at` presses."""

    def __init__(self, deliver_at: int, delivered_from_start: bool = False) -> None:
        self.presses, self.deliver_at, self.start = 0, deliver_at, delivered_from_start

    def observe(self) -> Observation:
        delivered = self.start or self.presses >= self.deliver_at
        state = {
            "context": "overworld", "map": "4.3", "position": [6, 4], "controls": CONTROLS,
            "grid": ["#####", "#...#", "#...#", "#####"], "places": [],
            "events": {"got_starter": True, "parcel_delivered": delivered},
        }
        return Observation(ObservationMode.STRUCTURED, 0, None, state)

    def step(self, key: str) -> None:
        self.presses += 1


def planner():
    asked = []

    def reply(messages):
        asked.append(messages[-1].content)
        told = any("now records as done" in prompt for prompt in asked)  # the planner keeps its new aim once told
        intention = "head north to the forest" if told else ERRAND
        return json.dumps({"why": "x", "tool": "press", "args": {"key": "WAIT"}, "intention": intention})

    return ScriptedModel(reply), asked


def play(harness, env, presses):
    decisions = []
    for _ in range(presses):
        decision = harness.decide(env.observe(), LEGAL)
        decisions.append(decision)
        env.step(decision.action.key)
    return decisions


def test_an_event_turning_true_drops_the_intention_and_tells_the_planner():
    model, asked = planner()
    harness = CrystalHarness(model)
    harness.start_trial("Deliver the parcel, then reach the forest.")
    env = Lab(deliver_at=3)
    decisions = play(harness, env, 6)
    events = [e for d in decisions for e in d.trace["events"] if e["type"] == "game_events"]
    assert events == [{"type": "game_events", "new": ["parcel_delivered"], "dropped_intention": ERRAND}]
    told = [i for i, prompt in enumerate(asked) if "now records as done: parcel_delivered" in prompt]
    assert len(told) == 1 and ERRAND in asked[told[0]]  # once, naming the intention it outdated
    assert harness._intention == "head north to the forest"


def test_events_already_true_at_the_start_are_not_news():
    model, asked = planner()
    harness = CrystalHarness(model)
    harness.start_trial("Reach the forest.")
    decisions = play(harness, Lab(deliver_at=0, delivered_from_start=True), 4)
    assert not [e for d in decisions for e in d.trace["events"] if e["type"] == "game_events"]
    assert not any("now records as done" in prompt for prompt in asked)

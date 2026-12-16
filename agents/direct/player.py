"""Direct policy: the current snapshot and the legal actions in, one action out.

No earlier turns, reflections, skills, curriculum, or reasoning trace. The
model's thinking is turned off so its output is the decision. This is the
floor the other architectures are measured against.

With `examples`, a few (snapshot, action) pairs from another task come first,
in the same request. They carry no thoughts: this player has no trace.

With `knowledge` (`agents/knowledge.py`: a read-only backbone), one "What you know" section
selected for the goal and this snapshot comes before the snapshot. The request still has no earlier
turns. The trace is then the entries shown; with no backbone there is no trace and the request is
exactly what it was.
"""

from __future__ import annotations

from collections.abc import Sequence

from agents.common import describe_actions, parse_action, render_observation
from agents.direct.prompts import EXAMPLES, SYSTEM
from agents.examples import Examples
from agents.knowledge import Knowledge
from agents.models import ChatModel, Message
from agents.protocol import Decision, Review, TrialOutcome
from environments.protocol import Action, Observation


def build_prompt(goal: str, snapshot: str, legal_actions: Sequence[Action], *, shots: str = "", section: str = "") -> str:
    """The user message of one decision. Training data is built with this too, so it matches play exactly."""
    return (
        f"{shots}Goal: {goal}\n{section}{snapshot}\n"
        f"Legal actions: {describe_actions(legal_actions)}\n"
        "Reply with exactly one action name and nothing else."
    )


class DirectPolicy:
    name = "direct"

    def __init__(self, model: ChatModel, examples: Examples | None = None, knowledge: Knowledge | None = None) -> None:
        self.model = model
        self.knowledge = knowledge
        self._examples = examples.pairs_text() if examples else ""
        self._goal = ""

    def mechanisms(self) -> dict[str, bool]:
        return {"history": False, "thinking": False, "few_shot": bool(self._examples), "knowledge": self.knowledge is not None}

    def start_trial(self, goal: str) -> None:
        self._goal = goal

    def next_goal(self, goal: str) -> None:
        self._goal = goal

    def decide(self, observation: Observation, legal_actions: Sequence[Action]) -> Decision:
        snapshot, images = render_observation(observation)
        shots = f"{EXAMPLES}\n\n{self._examples}\n\nNow your task.\n" if self._examples else ""
        shown = self.knowledge.show(self._goal, snapshot) if self.knowledge else None
        section = f"{shown.text}\n" if shown and shown.text else ""
        prompt = build_prompt(self._goal, snapshot, legal_actions, shots=shots, section=section)
        call = self.model.chat([Message("system", SYSTEM), Message("user", prompt, images)], think=False)
        action = parse_action(call.output, legal_actions, require_label=False)
        return Decision(action=action, trace={"knowledge": shown.event()} if shown else None, calls=(call,))

    def end_trial(self, outcome: TrialOutcome) -> Review:
        return Review()

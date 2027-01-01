"""Frame-only direct policy: the screen, the goal and the legal actions in, one action out.

The player `training/vlm_sft.py` trains for. It differs from `DirectPolicy` in its prompt, its
`<answer>ACTION</answer>` reply and the upscaled frame, which all match the training records
(`training/vlm_data.py` builds them with the functions here). No state, no earlier turns, no trace.
"""

from __future__ import annotations

import random
import re
from collections.abc import Sequence

from agents.direct.prompts import FRAME_ANSWER, FRAME_SYSTEM
from agents.models import ChatModel, Message
from agents.protocol import Decision, Review, TrialOutcome
from environments.protocol import Action, Frame, Observation

_ANSWER = re.compile(r"<answer>\s*([^<]*?)\s*</answer>", re.IGNORECASE)


def build_frame_prompt(goal: str, legal: Sequence[str], instruction: str = FRAME_ANSWER) -> str:
    """The text that follows the screen in the user turn."""
    return f"Goal: {goal}\nLegal actions: {', '.join(legal)}\n{instruction}"


def parse_answer(reply: str, legal: Sequence[str]) -> str | None:
    """The action in the last `<answer>` of `reply`, or None when it is missing or not legal."""
    found = _ANSWER.findall(reply)
    if not found:
        return None
    action = found[-1].upper()
    return action if action in legal else None


def upscale(frame: Frame, scale: int) -> Frame:
    """Nearest-neighbour enlargement by a whole factor."""
    if scale == 1:
        return frame
    stride = frame.width * 4
    rows = []
    for y in range(frame.height):
        row = frame.rgba[y * stride : (y + 1) * stride]
        rows.append(b"".join(row[x : x + 4] * scale for x in range(0, stride, 4)) * scale)
    return Frame(frame.width * scale, frame.height * scale, b"".join(rows))


class FramePolicy:
    name = "direct_frame"

    def __init__(self, model: ChatModel, frame_scale: int = 4) -> None:
        if frame_scale < 1:
            raise ValueError("frame_scale must be at least 1")
        self.model = model
        self.frame_scale = frame_scale
        self._goal = ""

    def mechanisms(self) -> dict[str, bool]:
        return {"history": False, "thinking": False, "few_shot": False, "knowledge": False}

    def start_trial(self, goal: str) -> None:
        self._goal = goal

    def next_goal(self, goal: str) -> None:
        self._goal = goal

    def decide(self, observation: Observation, legal_actions: Sequence[Action]) -> Decision:
        if observation.frame is None:
            raise ValueError("the frame-only player needs a frame: run it in visual mode")
        legal = [action.key for action in legal_actions]
        image = upscale(observation.frame, self.frame_scale).to_png()
        call = self.model.chat(
            [Message("system", FRAME_SYSTEM), Message("user", build_frame_prompt(self._goal, legal), [image])], think=False
        )
        key = parse_answer(call.output, legal)
        action = next((a for a in legal_actions if a.key == key), None)
        return Decision(action=action, trace=None, calls=(call,))

    def end_trial(self, outcome: TrialOutcome) -> Review:
        return Review()


class RandomButtons:
    """The no-model floor for a button player: one legal action, uniformly, from a seeded generator."""

    name = "random_buttons"

    def __init__(self, seed: int = 0) -> None:
        self._rng = random.Random(seed)

    def mechanisms(self) -> dict[str, bool]:
        return {"history": False, "thinking": False, "few_shot": False, "knowledge": False}

    def start_trial(self, goal: str) -> None:
        pass

    def next_goal(self, goal: str) -> None:
        pass

    def decide(self, observation: Observation, legal_actions: Sequence[Action]) -> Decision:
        return Decision(action=self._rng.choice(list(legal_actions)), trace=None)

    def end_trial(self, outcome: TrialOutcome) -> Review:
        return Review()

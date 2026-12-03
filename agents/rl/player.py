"""A trained PPO policy as a Porygon `Player`, with the same shape as `DirectPolicy`.

The snapshot and the legal actions go in; one action comes out. There is no language model,
so a decision makes no model calls and spends no tokens. The only memory is the encoder's
history of this player's own last presses (see `agents/rl/encoding.py`), cleared at each trial.

`greedy=True` takes the most likely legal action; otherwise the action is sampled with `seed`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

from agents.protocol import Decision, Review, TrialOutcome
from agents.rl.encoding import EncoderConfig, ObservationEncoder
from agents.rl.ppo import ActorCritic
from environments.protocol import Action, Observation, Press


class PPOPlayer:
    def __init__(self, checkpoint: Path, *, greedy: bool = True, seed: int = 0) -> None:
        data = torch.load(checkpoint, map_location="cpu", weights_only=False)
        self.checkpoint = str(checkpoint)
        self.meta: Mapping[str, Any] = data["meta"]
        self.actions: list[Action] = [Press(**a) for a in data["actions"]]
        self.encoder = ObservationEncoder(EncoderConfig.from_dict(data["encoder"]))
        self.net = ActorCritic(self.encoder.size, len(self.actions), hidden=data["hidden"])
        self.net.load_state_dict(data["model"])
        self.net.eval()
        self.greedy = greedy
        self.rnd = bool(data["meta"].get("rnd", False))
        self.name = "rl_ppo_rnd" if self.rnd else "rl_ppo"
        self._rng = np.random.default_rng(seed)

    def mechanisms(self) -> dict[str, bool]:
        return {
            "history": False,
            "thinking": False,
            "action_history": self.encoder.config.history > 0,
            "rnd_trained": self.rnd,
            "greedy": self.greedy,
        }

    def start_trial(self, goal: str) -> None:
        self.encoder.reset()

    def next_goal(self, goal: str) -> None:
        """One policy per goal set; a new level keeps the press history."""

    def decide(self, observation: Observation, legal_actions: Sequence[Action]) -> Decision:
        obs = torch.as_tensor(self.encoder.encode(observation)).unsqueeze(0)
        with torch.no_grad():
            logits = self.net(obs)[0][0].numpy().astype(np.float64)
        legal = [i for i, action in enumerate(self.actions) if action in legal_actions]
        if not legal:
            return Decision(action=None, trace={"error": "no trained action is legal now"})
        masked = np.full_like(logits, -np.inf)
        masked[legal] = logits[legal]
        probs = np.exp(masked - masked.max())
        probs /= probs.sum()
        index = int(np.argmax(probs)) if self.greedy else int(self._rng.choice(len(probs), p=probs))
        self.encoder.record(index)
        return Decision(
            action=self.actions[index],
            trace={"probs": {a.key: round(float(p), 4) for a, p in zip(self.actions, probs)}, "chosen": asdict(self.actions[index])},
        )

    def end_trial(self, outcome: TrialOutcome) -> Review:
        return Review()

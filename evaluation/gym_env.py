"""A `gymnasium.Env` over any `Environment`, scored by `evaluation/reward.py`.

- Actions are indices into the adapter's `legal_actions()` at construction time.
- Observations come from an injected encoder (the agent's own, e.g. `agents/rl/encoding.py`),
  so this module stays independent of any agent's internals.
- Reward is the change in `get_progress()` against the goal. `terminated` means the goal holds
  in `get_progress()`; `truncated` means the step budget ran out.
- `info` carries the progress snapshot and which goal keys changed, for logging.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Protocol

import gymnasium as gym
import numpy as np

from environments.protocol import Environment, Observation
from evaluation.reward import ProgressReward


class Encoder(Protocol):
    size: int

    def reset(self) -> None: ...

    def record(self, action_index: int) -> None: ...

    def encode(self, observation: Observation) -> np.ndarray: ...


class EnvironmentGym(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, env: Environment, reward: ProgressReward, encoder: Encoder, max_episode_steps: int) -> None:
        self.env, self.reward, self.encoder = env, reward, encoder
        self.max_episode_steps = max_episode_steps
        self.actions = list(env.legal_actions())
        self.action_space = gym.spaces.Discrete(len(self.actions))
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, shape=(encoder.size,), dtype=np.float32)
        self._progress: dict[str, Any] = {}
        self._steps = 0

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        super().reset(seed=seed)
        observation = self.env.reset()  # same config, same world: seed has nothing to randomize
        self.encoder.reset()
        self._progress = dict(self.env.get_progress())
        self._steps = 0
        return self.encoder.encode(observation), {"progress": self._progress}

    def step(self, action: int):
        chosen = self.actions[int(action)]
        result = self.env.step(chosen)
        self.encoder.record(int(action))
        self._steps += 1
        progress = dict(self.env.get_progress())
        scored = self.reward(self._progress, progress)
        self._progress = progress
        truncated = not scored.goal_met and self._steps >= self.max_episode_steps
        info = {"progress": progress, "gained": scored.gained, "lost": scored.lost, "goal_met": scored.goal_met}
        return self.encoder.encode(result.observation), scored.total, scored.goal_met, truncated, info


def make_factory(make_env: Callable[[], Environment], reward: ProgressReward, make_encoder: Callable[[Environment], Encoder], max_episode_steps: int) -> Callable[[], EnvironmentGym]:
    """A thunk for `gymnasium.vector.*VectorEnv`: each copy gets its own adapter and encoder."""

    def thunk() -> EnvironmentGym:
        env = make_env()
        return EnvironmentGym(env, reward, make_encoder(env), max_episode_steps)

    return thunk

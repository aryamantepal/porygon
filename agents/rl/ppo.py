"""PPO's networks, plus Random Network Distillation (Burda et al. 2018, arXiv:1810.12894).

Only networks and statistics live here; the rollout loop is in `experiments/train_rl.py`.

RND as in the paper:
- a fixed, randomly initialised target network and a trained predictor, both reading
  observations normalised by running mean/std and clipped to [-5, 5];
- intrinsic reward = predictor error, divided by a running std of the discounted intrinsic return;
- a second value head for intrinsic return, treated as non-episodic (no reset at episode end);
- advantages combined as `ext_coef * A_ext + int_coef * A_int`.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn


def _layer(inputs: int, outputs: int, std: float = np.sqrt(2)) -> nn.Linear:
    layer = nn.Linear(inputs, outputs)
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, 0.0)
    return layer


class ActorCritic(nn.Module):
    def __init__(self, obs_size: int, n_actions: int, hidden: int = 256) -> None:
        super().__init__()
        self.body = nn.Sequential(_layer(obs_size, hidden), nn.Tanh(), _layer(hidden, hidden), nn.Tanh())
        self.actor = _layer(hidden, n_actions, 0.01)
        self.value_ext = _layer(hidden, 1, 1.0)
        self.value_int = _layer(hidden, 1, 1.0)

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.body(obs)
        return self.actor(h), self.value_ext(h).squeeze(-1), self.value_int(h).squeeze(-1)


class RND(nn.Module):
    def __init__(self, obs_size: int, out: int = 64, hidden: int = 256) -> None:
        super().__init__()
        self.target = nn.Sequential(_layer(obs_size, hidden), nn.LeakyReLU(), _layer(hidden, out))
        self.predictor = nn.Sequential(
            _layer(obs_size, hidden), nn.ReLU(), _layer(hidden, hidden), nn.ReLU(), _layer(hidden, out)
        )
        for parameter in self.target.parameters():
            parameter.requires_grad = False

    def error(self, obs_norm: torch.Tensor) -> torch.Tensor:
        """Per-sample squared prediction error (the raw intrinsic reward)."""
        return (self.predictor(obs_norm) - self.target(obs_norm)).pow(2).mean(-1)


class RunningMeanStd:
    """Parallel-algorithm running moments (as in OpenAI baselines)."""

    def __init__(self, shape: tuple[int, ...] = ()) -> None:
        self.mean = np.zeros(shape, dtype=np.float64)
        self.var = np.ones(shape, dtype=np.float64)
        self.count = 1e-4

    def update(self, batch: np.ndarray) -> None:
        mean, var, count = batch.mean(axis=0), batch.var(axis=0), batch.shape[0]
        delta, total = mean - self.mean, self.count + count
        self.mean = self.mean + delta * count / total
        m2 = self.var * self.count + var * count + delta**2 * self.count * count / total
        self.var, self.count = m2 / total, total

    def normalize(self, x: np.ndarray, clip: float = 5.0) -> np.ndarray:
        return np.clip((x - self.mean) / np.sqrt(self.var + 1e-8), -clip, clip).astype(np.float32)

    def state(self) -> dict:
        return {"mean": self.mean.tolist(), "var": self.var.tolist(), "count": self.count}


class DiscountedReturn:
    """The running discounted intrinsic return whose std normalises intrinsic reward."""

    def __init__(self, gamma: float) -> None:
        self.gamma, self.value = gamma, None

    def update(self, rewards: np.ndarray) -> np.ndarray:
        self.value = rewards if self.value is None else self.value * self.gamma + rewards
        return self.value


def gae(rewards: np.ndarray, values: np.ndarray, next_value: np.ndarray, dones: np.ndarray, next_done: np.ndarray, gamma: float, lam: float) -> np.ndarray:
    """Generalised advantage estimation over a [T, N] rollout. Pass zero `dones` for a non-episodic stream."""
    steps = rewards.shape[0]
    advantages = np.zeros_like(rewards)
    last = 0.0
    for t in reversed(range(steps)):
        nonterminal = 1.0 - (next_done if t == steps - 1 else dones[t + 1])
        following = next_value if t == steps - 1 else values[t + 1]
        delta = rewards[t] + gamma * following * nonterminal - values[t]
        last = delta + gamma * lam * nonterminal * last
        advantages[t] = last
    return advantages

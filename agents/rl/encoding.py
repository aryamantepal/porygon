"""Turn a snapshot into a fixed-length vector a policy network can read.

The encoder is the RL player's eyes, so it lives with the agent. It never branches on
which game is running:

- **frame** (modes with a frame): RGB, padded or cropped to `frame_size`, average-pooled by
  `frame_pool`, scaled to [0, 1].
- **state** (modes with state): every leaf of the snapshot mapping becomes a token
  `path=value` (numbers also contribute their value) and is feature-hashed into
  `state_dim` signed buckets. No field name is special.
- **action history**: one-hot of the player's own last `history` actions. Many screens do not
  show what the player just did (facing, a menu cursor); the player remembers its own
  presses instead of reading anything more from the game.

Same config, same vector, in training (through `evaluation/gym_env.py`) and at play time
(through `agents/rl/player.py`).
"""

from __future__ import annotations

import hashlib
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from environments.protocol import Observation, ObservationMode


@dataclass(frozen=True)
class EncoderConfig:
    mode: ObservationMode
    n_actions: int
    frame_size: tuple[int, int] = (48, 72)  # (height, width) after padding/cropping
    frame_pool: int = 8
    state_dim: int = 256
    history: int = 8

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["mode"] = self.mode.value
        data["frame_size"] = list(self.frame_size)
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> EncoderConfig:
        return cls(**{**data, "mode": ObservationMode(data["mode"]), "frame_size": tuple(data["frame_size"])})


class ObservationEncoder:
    def __init__(self, config: EncoderConfig) -> None:
        if config.frame_size[0] % config.frame_pool or config.frame_size[1] % config.frame_pool:
            raise ValueError("frame_size must be a multiple of frame_pool")
        self.config = config
        self._history: deque[int] = deque(maxlen=config.history)

    @property
    def size(self) -> int:
        c = self.config
        frame = (c.frame_size[0] // c.frame_pool) * (c.frame_size[1] // c.frame_pool) * 3 if c.mode.has_frame else 0
        state = c.state_dim if c.mode.has_state else 0
        return frame + state + c.history * (c.n_actions + 1)

    def reset(self) -> None:
        self._history.clear()

    def record(self, action_index: int) -> None:
        self._history.append(action_index)

    def encode(self, observation: Observation) -> np.ndarray:
        c = self.config
        parts = []
        if c.mode.has_frame:
            parts.append(self._frame(observation))
        if c.mode.has_state:
            parts.append(self._state(observation.state or {}))
        parts.append(self._actions())
        vector = np.concatenate(parts).astype(np.float32)
        assert vector.shape == (self.size,)
        return vector

    def _frame(self, observation: Observation) -> np.ndarray:
        c = self.config
        height, width = c.frame_size
        canvas = np.zeros((height, width, 3), dtype=np.float32)
        frame = observation.frame
        if frame is not None:
            rgb = np.frombuffer(frame.rgba, dtype=np.uint8).reshape(frame.height, frame.width, 4)[..., :3]
            h, w = min(height, frame.height), min(width, frame.width)
            canvas[:h, :w] = rgb[:h, :w] / 255.0
        p = c.frame_pool
        return canvas.reshape(height // p, p, width // p, p, 3).mean(axis=(1, 3)).ravel()

    def _state(self, state: Mapping[str, Any]) -> np.ndarray:
        vector = np.zeros(self.config.state_dim, dtype=np.float32)
        for path, value in _leaves(state, ""):
            if isinstance(value, bool) or value is None or isinstance(value, str):
                self._add(vector, f"{path}={value}", 1.0)
            elif isinstance(value, (int, float)):
                self._add(vector, f"{path}={value}", 1.0)
                self._add(vector, path, float(np.tanh(value / 10.0)))
            else:
                self._add(vector, f"{path}={value!r}", 1.0)
        return vector

    def _add(self, vector: np.ndarray, token: str, value: float) -> None:
        digest = hashlib.blake2b(token.encode(), digest_size=8).digest()
        index = int.from_bytes(digest[:4], "little") % self.config.state_dim
        sign = 1.0 if digest[4] & 1 else -1.0
        vector[index] += sign * value

    def _actions(self) -> np.ndarray:
        c = self.config
        onehot = np.zeros((c.history, c.n_actions + 1), dtype=np.float32)
        recent = list(self._history)
        for slot in range(c.history):
            # slot 0 is the most recent; an empty slot sets the extra "none" column
            offset = len(recent) - 1 - slot
            onehot[slot, recent[offset] if offset >= 0 else c.n_actions] = 1.0
        return onehot.ravel()


def _leaves(value: Any, path: str):
    if isinstance(value, Mapping):
        for key, item in value.items():
            yield from _leaves(item, f"{path}.{key}" if path else str(key))
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        for index, item in enumerate(value):
            yield from _leaves(item, f"{path}[{index}]")
    else:
        yield path, value

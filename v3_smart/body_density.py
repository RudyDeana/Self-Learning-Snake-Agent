"""Body-density reward penalty using tail center of mass.

Per Theo's feedback: min-distance is too local (always 1 if moving along the
body). Instead, we measure how far the head is from the *center of mass* of
the tail (excluding the head and immediate neighbor to avoid trivial collapsing).
Moving toward the COM is discouraged (penalty), moving away is free.

    COM = mean of (x, y) over tail cells (snake[2:])
    penalty = -alpha * (COM distance reduction)

The wrapper is a gymnasium.RewardWrapper, so it composes with our image
env and MemoryEnvWrapper naturally.
"""
from __future__ import annotations

import gymnasium as gym
import numpy as np


class BodyDensityWrapper(gym.RewardWrapper):
    """Penalty proportional to head→tail-COM distance reduction."""

    def __init__(self, env, alpha: float = 0.05) -> None:
        super().__init__(env)
        self.alpha = alpha
        self._prev_com_dist: float | None = None

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._prev_com_dist = self._com_dist()
        return obs, info

    def _com_dist(self) -> float:
        if len(self.env.snake) <= 2:
            return float(self.env.grid_size * 2)
        tail = np.asarray(self.env.snake[2:], dtype=np.float32)
        com = tail.mean(axis=0)
        hx, hy = self.env.snake[0]
        return float(abs(com[0] - hx) + abs(com[1] - hy))

    def reward(self, reward: float):
        new_dist = self._com_dist()
        prev = self._prev_com_dist if self._prev_com_dist is not None else new_dist
        delta = prev - new_dist  # positive if moved closer to COM
        penalty = -self.alpha * max(0.0, float(delta))
        self._prev_com_dist = new_dist
        return float(reward + penalty)

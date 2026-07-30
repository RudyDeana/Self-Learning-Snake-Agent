"""Snake environment with image observation (C, H, W) for CNN policies.

Channels:
    0 = body cells (1 where body is, 0 elsewhere)            — bright green
    1 = head cell (1 at head, 0 elsewhere)                   — bright red
    2 = food cell (1 at food, 0 elsewhere)                   — bright yellow
    (Optional) 3 = wall ring: 1 on boundary cells             — sky blue

Same reward shaping as SnakeEnv (alive bonus, +food, -death, distance delta).
"""
from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from v1_snake_rl.env.snake_env import SnakeEnv


class SnakeImageEnv(SnakeEnv):
    """Image-observation variant of SnakeEnv."""

    def __init__(
        self,
        grid_size: int = 10,
        include_wall_channel: bool = True,
        max_steps_without_eating: int | None = None,
        seed: int | None = None,
    ) -> None:
        super().__init__(
            grid_size=grid_size,
            max_steps_without_eating=max_steps_without_eating,
            seed=seed,
        )
        self.include_wall_channel = include_wall_channel
        n_channels = 3 + (1 if include_wall_channel else 0)
        shape = (n_channels, grid_size, grid_size)
        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=shape, dtype=np.float32
        )

    def _build_image(self) -> np.ndarray:
        n = self.image_channels()
        img = np.zeros((n, self.grid_size, self.grid_size), dtype=np.float32)
        # Clip coords to grid — snake head / body may sit out-of-bounds after death
        g = self.grid_size
        def _clip(v: int) -> int:
            return max(0, min(g - 1, int(v)))

        # body (channel 0)
        for x, y in self.snake[1:]:
            img[0, _clip(y), _clip(x)] = 1.0
        # head (channel 1)
        hx, hy = self.snake[0]
        img[1, _clip(hy), _clip(hx)] = 1.0
        # food (channel 2)
        fx, fy = self.food
        img[2, _clip(fy), _clip(fx)] = 1.0
        if self.include_wall_channel:
            img[3, 0, :] = 1.0
            img[3, -1, :] = 1.0
            img[3, :, 0] = 1.0
            img[3, :, -1] = 1.0
        return img

    def image_channels(self) -> int:
        return 4 if self.include_wall_channel else 3

    def _get_obs(self) -> np.ndarray:
        return self._build_image()

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        obs, info = super().reset(seed=seed, options=options)
        return self._build_image(), info


class FeatureObsEnv(SnakeEnv):
    """Same as SnakeEnv but enforces float32 obs (alias / convenience)."""

    def _get_obs(self) -> np.ndarray:
        return super()._get_obs().astype(np.float32, copy=False)

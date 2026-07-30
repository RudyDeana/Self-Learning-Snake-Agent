"""Snake Gymnasium environment.

Relative actions (3): straight, turn-right, turn-left.
Observation (9 features):
    - 3 danger flags (straight, right, left relative to current direction)
    - 4 direction one-hot
    - 2 food location (dx, dy) normalized to [-1, 1]

Reward shaping:
    + eat food
    - death
    +/- per-step shaping based on distance-to-food delta
"""
from __future__ import annotations

import random
from enum import IntEnum
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces


class Direction(IntEnum):
    RIGHT = 0
    DOWN = 1
    LEFT = 2
    UP = 3


# Turning right/left relative to current direction
_RIGHT_TURN = {
    Direction.RIGHT: Direction.DOWN,
    Direction.DOWN: Direction.LEFT,
    Direction.LEFT: Direction.UP,
    Direction.UP: Direction.RIGHT,
}
_LEFT_TURN = {
    Direction.RIGHT: Direction.UP,
    Direction.UP: Direction.LEFT,
    Direction.LEFT: Direction.DOWN,
    Direction.DOWN: Direction.RIGHT,
}


class SnakeEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 30}

    def __init__(
        self,
        grid_size: int = 10,
        max_steps_without_eating: int | None = None,
        seed: int | None = None,
    ) -> None:
        super().__init__()
        self.grid_size = grid_size
        self.max_steps_without_eating = max_steps_without_eating or (
            grid_size * grid_size * 2
        )
        self._rng = random.Random()
        self._np_rng = np.random.default_rng()
        if seed is not None:
            self._rng.seed(seed)
            self._np_rng = np.random.default_rng(seed)

        # Action: 0=straight, 1=turn right, 2=turn left
        self.action_space = spaces.Discrete(3)
        # Observation: 3 dangers + 4 dir one-hot + 2 food dx/dy
        self.observation_space = spaces.Box(
            low=-1.0, high=1.0, shape=(9,), dtype=np.float32
        )

        self._reset_state()

    # ------------------------------------------------------------------ #
    # State helpers
    # ------------------------------------------------------------------ #
    def _reset_state(self) -> None:
        self.direction: Direction = Direction.RIGHT
        cx, cy = self.grid_size // 2, self.grid_size // 2
        self.snake: list[tuple[int, int]] = [(cx, cy), (cx - 1, cy), (cx - 2, cy)]
        self.food: tuple[int, int] = self._spawn_food()
        self.steps = 0
        self.steps_since_food = 0
        self.score = 0
        self.alive = True
        self.last_distance = self._distance_to_food()
        self.death_cause: str | None = None

    def _spawn_food(self) -> tuple[int, int]:
        empty = [
            (x, y)
            for x in range(self.grid_size)
            for y in range(self.grid_size)
            if (x, y) not in self.snake
        ]
        return self._rng.choice(empty)

    def _distance_to_food(self) -> float:
        hx, hy = self.snake[0]
        fx, fy = self.food
        return abs(hx - fx) + abs(hy - fy)

    def _next_head(self, direction: Direction) -> tuple[int, int]:
        hx, hy = self.snake[0]
        if direction == Direction.RIGHT:
            return (hx + 1, hy)
        if direction == Direction.LEFT:
            return (hx - 1, hy)
        if direction == Direction.UP:
            return (hx, hy - 1)
        return (hx, hy + 1)  # DOWN

    def _is_collision(self, pos: tuple[int, int]) -> bool:
        x, y = pos
        if x < 0 or y < 0 or x >= self.grid_size or y >= self.grid_size:
            return True
        # Body collision (allow tail since it moves)
        return pos in self.snake[:-1]

    # ------------------------------------------------------------------ #
    # Observation
    # ------------------------------------------------------------------ #
    def _danger_flags(self) -> tuple[float, float, float]:
        """Danger straight, danger right, danger left (relative)."""
        candidates = [
            self.direction,
            _RIGHT_TURN[self.direction],
            _LEFT_TURN[self.direction],
        ]
        flags = [1.0 if self._is_collision(self._next_head(d)) else 0.0
                 for d in candidates]
        return flags[0], flags[1], flags[2]

    def _collision_cause(self, pos: tuple[int, int]) -> str | None:
        """Return 'wall' / 'self' / None for a candidate next position."""
        x, y = pos
        if x < 0 or y < 0 or x >= self.grid_size or y >= self.grid_size:
            return "wall"
        if pos in self.snake[:-1]:
            return "self"
        return None

    def _direction_onehot(self) -> np.ndarray:
        v = np.zeros(4, dtype=np.float32)
        v[int(self.direction)] = 1.0
        return v

    def _food_relative(self) -> tuple[float, float]:
        hx, hy = self.snake[0]
        fx, fy = self.food
        max_d = max(1, self.grid_size - 1)
        dx = (fx - hx) / max_d
        dy = (fy - hy) / max_d
        return float(np.clip(dx, -1.0, 1.0)), float(np.clip(dy, -1.0, 1.0))

    def _get_obs(self) -> np.ndarray:
        d_straight, d_right, d_left = self._danger_flags()
        food_dx, food_dy = self._food_relative()
        return np.array(
            [d_straight, d_right, d_left, *self._direction_onehot(), food_dx, food_dy],
            dtype=np.float32,
        )

    # ------------------------------------------------------------------ #
    # Gymnasium API
    # ------------------------------------------------------------------ #
    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        if seed is not None:
            self._rng.seed(seed)
            self._np_rng = np.random.default_rng(seed)
        self._reset_state()
        return self._get_obs(), self._get_info()

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        assert self.alive, "Call reset() before step()."
        # Translate relative action into a new direction
        if action == 0:
            new_dir = self.direction
        elif action == 1:
            new_dir = _RIGHT_TURN[self.direction]
        elif action == 2:
            new_dir = _LEFT_TURN[self.direction]
        else:
            raise ValueError(f"Invalid action: {action}")

        self.direction = new_dir
        new_head = self._next_head(self.direction)
        self.steps += 1
        self.steps_since_food += 1

        # Per-step alive bonus so long survival isn't punished by distance shaping alone
        reward = 0.01
        cause = self._collision_cause(new_head)
        if cause is not None:
            self.alive = False
            self.snake.insert(0, new_head)  # keep head for analysis/visuals
            self.death_cause = cause
            reward = -10.0
            return self._get_obs(), reward, True, False, self._get_info()

        # Move snake
        self.snake.insert(0, new_head)
        if new_head == self.food:
            self.score += 1
            self.steps_since_food = 0
            self.food = self._spawn_food()
            self.last_distance = self._distance_to_food()
            reward = 10.0
        else:
            self.snake.pop()
            # Distance shaping: encourage moving toward food
            new_distance = self._distance_to_food()
            delta = self.last_distance - new_distance  # positive if closer
            self.last_distance = new_distance
            reward += 0.1 if delta > 0 else (-0.05 if delta < 0 else 0.0)

        # Stagnation guard
        if self.steps_since_food >= self.max_steps_without_eating:
            self.alive = False
            self.death_cause = "timeout"
            reward = -5.0
            return self._get_obs(), reward, True, False, self._get_info()

        return self._get_obs(), reward, False, False, self._get_info()

    def _get_info(self) -> dict[str, Any]:
        return {
            "score": self.score,
            "steps": self.steps,
            "snake_length": len(self.snake),
            "death_cause": self.death_cause,
            "grid_size": self.grid_size,
        }

    # ------------------------------------------------------------------ #
    # Rendering
    # ------------------------------------------------------------------ #
    def render(self) -> np.ndarray | None:
        """Return an RGB array (H,W,3) of the current state."""
        cell = 30
        head_color = (50, 220, 80)
        body_color = (40, 160, 70)
        food_color = (220, 60, 60)
        bg = (20, 24, 30)
        grid_color = (35, 40, 48)
        size = self.grid_size * cell
        img = np.full((size, size, 3), bg, dtype=np.uint8)

        # Grid lines (clamp last index so the bottom/right edge never overflows)
        last_idx = size - 1
        for i in range(self.grid_size + 1):
            idx = min(i * cell, last_idx)
            img[idx, :] = grid_color
            img[:, idx] = grid_color

        # Snake body + food: clip pixel boxes to image bounds so heads placed
        # out-of-grid (after death) can't wrap around via numpy negative indices.
        size_px = size

        def _clip_box(cx: int, cy: int, pad: int = 1):
            x0 = max(0, cx + pad)
            x1 = min(size_px, cx + cell - pad)
            y0 = max(0, cy + pad)
            y1 = min(size_px, cy + cell - pad)
            return x0, x1, y0, y1

        for i, (x, y) in enumerate(self.snake):
            color = head_color if i == 0 else body_color
            x0, x1, y0, y1 = _clip_box(x * cell, y * cell)
            if x0 < x1 and y0 < y1:
                img[y0:y1, x0:x1] = color

        fx, fy = self.food
        x0, x1, y0, y1 = _clip_box(fx * cell, fy * cell, pad=3)
        if x0 < x1 and y0 < y1:
            img[y0:y1, x0:x1] = food_color

        return img

    def close(self) -> None:
        pass

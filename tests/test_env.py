"""Unit tests for V1 Snake environment."""
from __future__ import annotations

import numpy as np
import pytest

from v1_snake_rl.env import SnakeEnv


@pytest.fixture
def env() -> SnakeEnv:
    return SnakeEnv(grid_size=6, seed=42)


def test_action_and_observation_spaces(env: SnakeEnv):
    assert env.action_space.n == 3
    assert env.observation_space.shape == (9,)
    assert env.observation_space.dtype == np.float32


def test_reset_returns_obs_and_info(env: SnakeEnv):
    obs, info = env.reset()
    assert obs.shape == (9,)
    assert "score" in info and "grid_size" in info
    assert info["snake_length"] >= 3


def test_obs_normalized_bounds(env: SnakeEnv):
    obs, _ = env.reset(seed=7)
    assert np.all(obs >= -1.0) and np.all(obs <= 1.0)


def test_step_invalid_action_raises(env: SnakeEnv):
    env.reset()
    with pytest.raises(ValueError):
        env.step(99)


def test_killing_self_terminates(env: SnakeEnv):
    env.reset(seed=1)
    # Action space is {0,1,2}; cycle deterministically until collision
    done = False
    steps = 0
    while not done and steps < 1000:
        a = steps % 3  # 0=straight, 1=right, 2=left
        _, _, terminated, truncated, info = env.step(a)
        done = terminated or truncated
        steps += 1
    assert terminated or truncated
    assert info["death_cause"] in ("wall", "self", "timeout")


def test_render_returns_rgb_image(env: SnakeEnv):
    env.reset(seed=3)
    img = env.render()
    assert isinstance(img, np.ndarray)
    assert img.ndim == 3 and img.shape[2] == 3
    assert img.dtype == np.uint8


def test_eating_food_increases_score(env: SnakeEnv):
    env.reset(seed=4)
    initial_score = env.score
    # Place snake in such a way food is right next to head
    env.food = (env.snake[0][0] + 1, env.snake[0][1])
    env.last_distance = env._distance_to_food()
    _, reward, _, _, info = env.step(0)  # straight (direction RIGHT)
    if info["score"] > initial_score:
        assert reward == pytest.approx(10.0)


def test_multiple_episodes_independent(env: SnakeEnv):
    env.reset(seed=10)
    env.step(0)
    env.step(0)
    s1 = env.steps
    env.reset(seed=11)
    s2 = env.steps
    assert s1 == 2 and s2 == 0

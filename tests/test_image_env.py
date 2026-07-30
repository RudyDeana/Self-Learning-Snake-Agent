"""Unit tests for SnakeImageEnv and CNN feature extractor."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from v3_smart.cnn_extractor import SnakeCNN, policy_kwargs_for
from v3_smart.image_env import SnakeImageEnv


def test_image_env_obs_shape_and_dtype():
    env = SnakeImageEnv(grid_size=8)
    obs, _ = env.reset(seed=7)
    assert obs.shape == (4, 8, 8), f"unexpected obs shape {obs.shape}"
    assert obs.dtype == np.float32
    assert obs.min() >= 0.0 and obs.max() <= 1.0


def test_image_env_channels_have_a_1_each():
    env = SnakeImageEnv(grid_size=6, include_wall_channel=True)
    obs, _ = env.reset(seed=0)
    # body channel has at least the head=0 (body starts with head only).
    # head channel should have exactly 1 one.
    # food channel should have exactly 1 one.
    # wall channel: 24 cells on boundary ring (4*N - 4) for N=6
    assert obs[1].sum() == 1.0
    assert obs[2].sum() == 1.0
    assert obs[3].sum() == 4 * 6 - 4


def test_image_env_no_wall_channel():
    env = SnakeImageEnv(grid_size=6, include_wall_channel=False)
    obs, _ = env.reset(seed=0)
    assert obs.shape == (3, 6, 6)


def test_step_image_obs_changes():
    env = SnakeImageEnv(grid_size=6)
    obs0, _ = env.reset(seed=0)
    obs1, *_ = env.step(0)
    assert obs0.shape == obs1.shape
    assert not np.array_equal(obs0, obs1)  # snake moved


def test_cnn_extractor_forward_shape():
    import gymnasium as gym
    obs_space = gym.spaces.Box(0.0, 1.0, shape=(4, 6, 6), dtype=np.float32)
    feat = SnakeCNN(obs_space, features_dim=128)
    dummy = torch.zeros(2, 4, 6, 6)
    out = feat(dummy)
    assert out.shape == (2, 128)


def test_policy_kwargs_for_returns_extractor():
    import gymnasium as gym
    obs_space = gym.spaces.Box(0.0, 1.0, shape=(4, 6, 6), dtype=np.float32)
    pk = policy_kwargs_for("ppo", "cnn", features_dim=128)
    assert pk["features_extractor_class"] is SnakeCNN
    feat = pk["features_extractor_class"](obs_space, **pk["features_extractor_kwargs"])
    assert isinstance(feat, SnakeCNN)

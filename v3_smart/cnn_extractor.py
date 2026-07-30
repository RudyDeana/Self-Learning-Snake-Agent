"""Custom SB3 feature extractors for small snake grids.

SnakeCNN: lightweight NatureCNN-inspired (3 conv layers + flatten + MLP) for
6×6 → 14×14 image observations (3-4 channels).

SnakeMLP: vanilla MLP feature extractor (baseline, feature-vector input).

Heuristic for grid size: ``H < 10`` → 2 conv layers, ``H >= 10`` → 3.
(Per the P1 review: ``H = 6`` doesn't need 64 filters.)
"""
from __future__ import annotations

import gymnasium as gym
import torch
import torch.nn as nn
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor


class SnakeCNN(BaseFeaturesExtractor):
    """Lightweight CNN extractor for image observations (C, H, W).

    Auto-trims depth when the spatial dim is small to avoid over-parametrisation.
    """

    def __init__(self, observation_space: gym.spaces.Box, features_dim: int = 256) -> None:
        super().__init__(observation_space, features_dim)
        n_channels = observation_space.shape[0]
        spatial = observation_space.shape[1]

        layers: list[nn.Module] = [
            nn.Conv2d(n_channels, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
        ]
        if spatial >= 10:
            layers += [nn.Conv2d(64, 64, kernel_size=3, padding=1), nn.ReLU()]
        self.cnn = nn.Sequential(*layers, nn.Flatten())

        with torch.no_grad():
            dummy = torch.zeros(1, *observation_space.shape)
            n_flat = self.cnn(dummy).shape[1]
        self.head = nn.Sequential(
            nn.Linear(n_flat, features_dim),
            nn.ReLU(),
        )

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        return self.head(self.cnn(observations))


class SnakeMLP(BaseFeaturesExtractor):
    """Vanilla MLP feature extractor (baseline, feature-vector input)."""

    def __init__(self, observation_space: gym.spaces.Box, features_dim: int = 128) -> None:
        super().__init__(observation_space, features_dim)
        n_in = 1
        for d in observation_space.shape:
            n_in *= d
        self.net = nn.Sequential(
            nn.Linear(n_in, 128), nn.ReLU(),
            nn.Linear(128, 128), nn.ReLU(),
            nn.Linear(128, features_dim), nn.ReLU(),
        )

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        return self.net(observations.flatten(start_dim=1))


def policy_kwargs_for(algo: str, arch: str, features_dim: int = 256) -> dict:
    """Return ``policy_kwargs`` for stable_baselines3 PPO/DQN.

    ``arch`` ∈ {"mlp", "cnn"}.
    """
    if arch == "cnn":
        return dict(
            features_extractor_class=SnakeCNN,
            features_extractor_kwargs=dict(features_dim=features_dim),
        )
    return dict(
        features_extractor_class=SnakeMLP,
        features_extractor_kwargs=dict(
            features_dim=max(128, features_dim // 2)
        ),
    )

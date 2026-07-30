"""Project config: paths, defaults, training hyperparameters."""
from __future__ import annotations

# Training defaults
GRID_SIZE = 10
TOTAL_TIMESTEPS = 200_000
N_ENVS = 8
LEARNING_RATE = 3e-4
N_STEPS = 2048
BATCH_SIZE = 64
N_EPOCHS = 10
GAMMA = 0.99
GAE_LAMBDA = 0.95
CLIP_RANGE = 0.2
ENT_COEF = 0.01

# Curriculum
CURRICULUM_MIN_GRID = 6
CURRICULUM_MAX_GRID = 12
CURRICULUM_BUMP_THRESHOLD = 0.7  # >= 70% success rate over 50 games -> +1 grid
CURRICULUM_WINDOW = 50

# Memory / V2
GAMES_TO_KEEP = 1000  # keep last N episodes in DB
ERROR_REPLAY_BATCH_SIZE = 256
ERROR_REPLAY_WEIGHT = 2.0  # weight death states vs normal states
FINE_TUNE_TIMESTEPS = 50_000

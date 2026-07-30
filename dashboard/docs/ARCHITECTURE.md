# 🏛️ Architecture

```
ailearning/
│
├── shared/                  # cross-module utilities
│   ├── paths.py             # ROOT, MODELS_DIR, games.db paths
│   └── config_loader.py     # YAML/JSON config + dotted overrides
│
├── v1_snake_rl/             # ─── V1: Snake + RL foundation
│   ├── env/snake_env.py     # 9-feature obs Gym env, relative actions
│   ├── train.py             # PPO + curriculum learning (grid auto-bump)
│   ├── play.py              # Play agent + GIF export (best-scoring ep)
│   └── config.py            # Hyperparameters
│
├── v2_memory/               # ─── V2: Memory + self-analysis
│   ├── store.py             # SQLite (WAL mode, 30s busy timeout)
│   ├── error_analyzer.py    # Death-cause classifier → recommendations
│   ├── curriculum.py        # Grid-size auto-bump on success ≥ 70%
│   └── (MemoryEnvWrapper)   # Logs every (obs, action, reward) per step
│
├── v3_smart/                # ─── V3: Smart extensions ─── ────────
│   ├── hamiltonian.py       # Cycle algorithm + cycle-following policy
│   ├── image_env.py         # SnakeEnv with (C,N,N) image observation
│   ├── cnn_extractor.py     # NatureCNN-style for SB3 PPO/DQN
│   ├── body_density.py      # Tail center-of-mass reward penalty
│   ├── train_hamiltonian.py # BC (cycle expert) → lower-LR PPO fine-tune
│   ├── train_cnn.py         # Strada 2 + body-density + curriculum
│   ├── train_multi.py       # Parallel spawn of N training jobs (thread-controlled)
│   ├── compare.py           # Head-to-head eval + Markdown report
│   ├── pipeline.py          # train_multi → compare → publish
│   └── configs/             # YAML configs (one per algo×arch combo)
│       ├── ppo_mlp.yaml     # Strada 1 (baseline)
│       ├── ppo_cnn.yaml     # Strada 2 (+ body-density + curriculum)
│       └── dqn_cnn.yaml     # DQN alternative algorithm
│
├── dashboard/
│   └── app.py               # Streamlit: 4-tab Live/Stats/Analysis/Models/Replays
│
├── data/
│   ├── games/games.db       # SQLite game memory (WAL)
│   └── results/*.csv        # Comparison logs
│
├── models/                  # *.zip RL checkpoint files
│
├── docs/
│   ├── ARCHITECTURE.md      # ← you are here
│   ├── PIPELINE.md          # End-to-end pipeline visualised
│   └── RESULTS.md           # Auto-generated comparison report
│
└── tests/
    ├── test_env.py          # V1 unit tests
    ├── test_hamiltonian.py  # V3 Hamiltonian
    └── test_image_env.py    # V3 image obs + CNN
```

## Layered data flow

```
CLI arg ─┐
          │
   YAML ──┼──▶ config_loader ──▶ v3_smart.train_*
                          │           │
                          │           └─▶ stable_baselines3 PPO/DQN
                          │                  │
YAML overrides              │                  ├─▶ v3_smart.image_env.SnakeImageEnv
                          │                  │     │
                          │                  │     ├─▶ v3_smart.body_density.BodyDensityWrapper
                          │                  │     │
                          │                  │     └─▶ v2_memory.store.MemoryEnvWrapper ──▶ SQLite (WAL)
                          │                  │
                          │                  └─▶ v3_smart.cnn_extractor.SnakeCNN  (NatureCNN-style)
                          │
                          └─▶ v1_snake_rl.env.SnakeEnv  (V1 foundation)

After training:
   .zip checkpoint ──▶ v1_snake_rl.play  ──▶ GIF + SQLite writes
                            │
                            └─▶ dashboard.app  (Streamlit)

Multiple checkpoints ──▶ v3_smart.compare ──▶ docs/RESULTS.md
```

## Why these decisions

- **Hamiltonian path is "the trick"**: every cell is visited once. Tail
  moves out of the path L steps behind the head, so the head always lands
  on an empty cell → no collisions, theoretical score = N² - 3.
- **CNN over MLP for image obs**: convolutions respect spatial locality.
  An MLP over a 9-feature vector forces the policy to learn "where the head
  is, where the body is" from scratch; a CNN sees it directly.
- **Body-density via tail COM** (Theo's feedback): sum(1/d) and min(d)
  are too local — the snake can chase its own tail without ever reducing
  COM distance. Penalty on COM reduction encourages long, smooth paths.
- **YAML configs + CLI overrides**: makes every parameter addressable from
  either side; reproducible runs without code edits.
- **Multi-model parallel via `multiprocessing.Pool`** (Theo's feedback on
  thread thrash): each worker sets OMP/MKL=1 so PyTorch doesn't compete
  with itself.

# 🛤️ Pipeline — end-to-end

The single command that demonstrates everything:

```bash
python -m v3_smart.pipeline \
    --configs ppo_mlp ppo_cnn dqn_cnn \
    --seeds 0 1 \
    --timesteps 50000 \
    --episodes 10
```

Behind the scenes this runs:

```
[1] v3_smart.train_multi.launch_one(config_name, seed)
       │
       ├─ load YAML config
       ├─ write per-job YAML into models/multi_runs/<job>/config.yaml
       ├─ set OMP_NUM_THREADS=1, MKL_NUM_THREADS=1, AIL_DB_OVERRIDE=...
       └─ subprocess.run([python, -m, v3_smart.train_cnn, ...])
              │
              └─ v3_smart.train_cnn.train_from_config
                     │
                     ├─ build_env(grid, body_alpha, n_envs, store)
                     │     └─ SnakeImageEnv (4 channels)
                     │           └─ BodyDensityWrapper (if alpha > 0)
                     │                 └─ MemoryEnvWrapper → SQLite WAL
                     │
                     ├─ PPO(policy=CnnPolicy,
                     │       policy_kwargs=SnakeCNN)
                     │
                     └─ model.learn(total_timesteps=...)
                            └─ model.save(.../model.zip)

[2] After all jobs complete ──▶ v3_smart.compare.evaluate
       │   for each model_path: run 10 episodes, record scores/deaths
       │
       └─▶ writes /data/results/comparison.csv
            writes /docs/RESULTS.md (and /models/multi_runs/<ts>/REPORT.md)

[3] Dashboard
       streamlit run dashboard/app.py
       ╰─ Models tab: lists every model.zip with quick stats
       ╰─ Live Demo: pick a model, run 5 episodes, scrub frames + GIF
```

## Manual recipe (single-model quick win)

```bash
# Train (≈2 min on M-series Mac)
python -m v1_snake_rl.train --fast

# Watch + save GIF
python -m v1_snake_rl.play --episodes 5 --save-gif snake.gif

# Dashboard
streamlit run dashboard/app.py
```

## "The trick" recipe (Hamiltonian path prior)

```bash
# 1. Behavior clone a PPO from the cycle expert (≈10s)
python -m v3_smart.train_hamiltonian --grid 6 --bc-episodes 32

# 2. Play it back to see the perfect cycle walk
python -m v1_snake_rl.play --model models/hamiltonian_ppo.zip --grid 6 --episodes 3
```

## "Strada 2" recipe (CNN + image + body density)

```bash
# Strada 2 with default config (≈1M timesteps, multi-hour):
python -m v3_smart.train_cnn

# Quick smoke (50k timesteps, ~3 min):
python -m v3_smart.train_cnn --timesteps 50000

# Multi-model head-to-head (3 algos × 2 seeds, sequential):
python -m v3_smart.train_multi --configs ppo_mlp ppo_cnn dqn_cnn \
    --seeds 0 1 --timesteps 50000
```

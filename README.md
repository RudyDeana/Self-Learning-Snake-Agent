# 🐍 Self-Learning Snake Agent

A self-learning Snake agent that grows from a vanilla PPO baseline into a
Hamiltonian-prior-filled CNN policy with body-density reward shaping,
SQLite-backed memory, multi-seed parallel training, and an auto-generated
Markdown leaderboard.

```
V1 — Snake + PPO               ✅  (v1_snake_rl/)
V2 — Memory + error analysis   ✅  (v2_memory/)
V3 — Hamiltonian + CNN + multi-model ✅  (v3_smart/)
V4 — Browser automation         ✅  (v4_browser/, Selenium-backed)
V5 — LLM-driven strategy        ✅  (v5_llm/, OpenAI + rule-based fallback)
```

## 🚀 Quickstart (60 seconds)

```bash
# 1. Install
pip install -r requirements.txt

# 2. Quick training (20k timesteps, ~45 seconds)
python -m v1_snake_rl.train --fast

# 3. Watch it play + save best episode as a GIF
python -m v1_snake_rl.play --episodes 5 --save-gif snake.gif

# 4. Open the dashboard
streamlit run dashboard/app.py
# → http://localhost:8501
```

## 🎯 The V3 "trick": Hamiltonian cycle prior

A Hamiltonian path visits every cell of an N×N grid exactly once. A snake
following this path **never self-collides**: the head always lands on the
next path cell while the tail vacates the cell the head occupied L steps ago.

```bash
# Train agent with the trick (BC from cycle expert, then PPO fine-tune at low LR)
python -m v3_smart.train_hamiltonian --grid 6 --bc-episodes 32 --timesteps 100000

# Inspect the cycle algorithm
python -m v3_smart.hamiltonian --grid 10
```

`v3_smart.hamiltonian.HamiltonianPolicy` is a deterministic walker
compatible with stable-baselines3 — plug it into `v1_snake_rl/play.py`:

```python
from v3_smart.hamiltonian import HamiltonianPolicy
policy = HamiltonianPolicy(env)
action, _ = policy.predict()
```

## 🧠 Strada 2 — CNN + image obs + body-density reward

Image observations (C, N, N) with channels `(body, head, food, walls)` go
into a NatureCNN-style feature extractor designed for 6-14 grids. The
body-density wrapper penalises moving the head closer to the tail's
center of mass (per Theo's feedback, this beats local min-distance).

```bash
# Quick smoke
python -m v3_smart.train_cnn --timesteps 50000

# Real run (~1M timesteps, multi-hour)
python -m v3_smart.train_cnn
```

## 🧪 Multi-model parallel training

```bash
# All 3 algos × 2 seeds (sequential, thread-controlled)
python -m v3_smart.train_multi --configs ppo_mlp ppo_cnn dqn_cnn --seeds 0 1

# Head-to-head evaluation + Markdown report
python -m v3_smart.compare models/multi_runs/ppo_cnn_seed0/model.zip \\
    models/multi_runs/ppo_mlp_seed0/model.zip --episodes 20

# Full pipeline: train-multi → compare → publish
python -m v3_smart.pipeline --configs ppo_mlp ppo_cnn --seeds 0 1 \\
    --timesteps 50000 --episodes 10
```

Each job runs in its own subprocess with `OMP_NUM_THREADS=1` and writes to
its own SQLite DB (via the `AIL_DB_OVERRIDE` env var read by
`shared/paths.py`) so concurrent jobs never clobber each other.

## 🏗️ Project structure

```
ailearning/
├── shared/                       # paths.py + config_loader.py
├── v1_snake_rl/                  # V1 — Snake + RL
│   ├── env/snake_env.py         # 9-feature Gym env (relative actions)
│   ├── train.py                 # PPO + curriculum learning
│   ├── play.py                  # Watch + save GIF
│   └── config.py
├── v2_memory/                    # V2 — Memory + self-analysis
│   ├── store.py                 # SQLite WAL + MemoryEnvWrapper
│   ├── error_analyzer.py        # Death-classifier → recommendations
│   └── curriculum.py            # Grid-size auto-bump
├── v3_smart/                     # V3 — Hamiltonian / CNN / multi-model
│   ├── hamiltonian.py           # Cycle algorithm + cycle-following policy
│   ├── image_env.py             # SnakeEnv with (C, N, N) image obs
│   ├── cnn_extractor.py         # NatureCNN-style SB3 feature extractor
│   ├── body_density.py          # Tail-COM reward penalty
│   ├── train_hamiltonian.py     # BC from cycle + PPO fine-tune (low LR)
│   ├── train_cnn.py             # Image + body-density + curriculum
│   ├── train_multi.py           # Parallel subprocess spawner
│   ├── compare.py               # Head-to-head + Markdown report
│   ├── pipeline.py              # End-to-end orchestrator
│   └── configs/                 # YAML per algo×arch
│       ├── ppo_mlp.yaml
│       ├── ppo_cnn.yaml
│       └── dqn_cnn.yaml
├── dashboard/
│   └── app.py                   # Streamlit (Live / Stats / Analysis / Models / Replays)
├── data/
│   ├── games/games.db           # SQLite memory (WAL mode)
│   └── results/                 # *.csv + Markdown comparison reports
├── docs/
│   ├── ARCHITECTURE.md          # Layered data flow + decision rationale
│   ├── PIPELINE.md              # Commands cheat-sheet
│   └── RESULTS.md               # Auto-generated leaderboard
└── tests/                       # 32 tests (env + hamiltonian + image_env)
```

## 🎮 The environment

- **Action space:** 3 discrete (relative — 0=straight, 1=turn right, 2=turn left)
- **Feature observation (9-d):** 3 danger flags + 4 direction one-hot + food dx/dy
- **Image observation (4,N,N):** body / head / food / walls one-hot channels
- **Reward shaping:**
  - `+10` per food, `-10` death, `-5` timeout
  - `+0.01` per-step alive bonus
  - `+/- 0.1` distance-to-food delta per step
  - optional `-α × Δ(head↔tail_COM)` body-density shaping

## ✅ Running tests

```bash
pytest tests/ -v
# → 32 tests covering SnakeEnv + Hamiltonian + image env + CNN extractor
```

## 🛠️ Tuning knobs

Every parameter is addressable from the YAML sidecars in
`v3_smart/configs/`. Override at the CLI:

```bash
python -m v3_smart.train_cnn --timesteps 500000 --grid-min 8 --grid-max 14 \
    --seed 42 --body-density-alpha 0.05 --ent-coef 0.05
```

| Param | Default | What |
|---|---|---|
| `TOTAL_TIMESTEPS` | 200 000 / 1 000 000 (CNN) | PPO/DQN budget |
| `N_ENVS` | 8 / 16 (CNN) | Vec-env parallelism |
| `LEARNING_RATE` | 2.5e-4 | Adam |
| `ENT_COEF` | 0.05 | Exploration |
| `body_density_alpha` | 0.0 (MLP) / 0.05 (CNN) | Tail-COM penalty weight |
| `CURRICULUM_MIN_GRID` / `MAX_GRID` | 6 / 14 | Curriculum range |
| `CURRICULUM_BUMP_THRESHOLD` | 0.70 | 70% success → bump grid |

## 📚 Documentation

- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — layered data flow + decision rationale
- [`docs/PIPELINE.md`](docs/PIPELINE.md) — the single command that demos everything end-to-end
- [`docs/RESULTS.md`](docs/RESULTS.md) — auto-generated leaderboard (run `v3_smart.compare` or `pipeline`)

## 🌐 V4 — Browser agent

A rule-based planner that takes a free-text goal and executes it in
Selenium-driven Chrome / Firefox. Every action + screenshot is logged into
the same SQLite store as V2 (so the dashboard's Stats + Replays tabs see it).

```bash
# Install Playwright-style Firefox fallback (already have Selenium)
pip install selenium

# Demo: visit GitHub and search
python -m v4_browser.cli --goal "go to github.com and search for stable-baselines3"

# Headless vs visible
python -m v4_browser.cli --goal "search for snake rl on wikipedia" --browser headless
python -m v4_browser.cli --goal "go to example.com" --browser visible
```

Result schema:
```json
{
  "goal": "...",
  "plan_lines": "...",
  "successes": 4, "total": 5,
  "results": [{ "success": true, "kind": "navigate", ... }, ...]
}
```

## 🧠 V5 — LLM-driven strategy selector

Picks a named strategy (greedy / explorer / safe / combo) for a base model.
The strategy is translated into `policy_kwargs` overrides (`ent_coef`,
`body_density_alpha`) that modulate any V3-trained agent at runtime.

```bash
# Rule-based (no API key)
python -m v5_llm.cli --task "carefully avoid walls and seek food" --rule-only

# LLM-based (needs OPENAI_API_KEY)
python -m v5_llm.cli --task "balance safe exploration and high score"
```

Then apply the overrides to any model:
```python
from v5_llm.strategy import pick, strategy_to_policy_kwargs
chosen = pick("balance safe exploration and food seeking")
print(chosen["name"], strategy_to_policy_kwargs(chosen))
# → explorer, {'training.ent_coef': 0.10, 'rewards.body_density_alpha': 0.0}
```

You get these for free because the dispatcher builds them into the same
YAML config system V3 already uses — no code changes needed to consume them.


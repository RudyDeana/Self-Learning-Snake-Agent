"""Strada 0: train with Hamiltonian cycle prior.

Steps:
1. Build a Hamiltonian-policy (deterministic cycle walker) expert.
2. Roll out N episodes from the expert, save (obs, action) pairs as a dataset.
3. Behavior-clone a PPO model on this dataset (supervised loss).
4. Fine-tune from the BC weights with PPO using --low-lr.

Per Theo's feedback: do NOT freeze the encoder during fine-tune; just lower LR.
"""
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO

# IMPORTANT: avoid CPU thrashing when -m v3_smart.train_hamiltonian is launched
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from shared.config_loader import load_config, merge_overrides
from shared.paths import MODELS_DIR, games_db_path, LOGS_DIR
from v1_snake_rl import config as v1cfg
from v1_snake_rl.env import SnakeEnv
from v3_smart.hamiltonian import HamiltonianPolicy, hamiltonian_path


def collect_expert_dataset(
    grid_size: int, episodes: int, max_len: int = 2000, seed: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """Roll out the Hamiltonian policy and return (obs, action) arrays."""
    env = SnakeEnv(grid_size=grid_size, seed=seed)
    policy = HamiltonianPolicy(env)
    obs_list: list[np.ndarray] = []
    act_list: list[int] = []
    for ep in range(episodes):
        obs, _ = env.reset(seed=seed + ep)
        done = False
        steps = 0
        while not done and steps < max_len:
            action, _ = policy.predict()
            obs_list.append(obs.copy())
            act_list.append(int(action))
            obs, _r, term, trunc, _info = env.step(int(action))
            done = term or trunc
            steps += 1
    return np.asarray(obs_list, dtype=np.float32), np.asarray(act_list, dtype=np.int64)


def behavior_clone_init(
    model: PPO,
    obs_batch: np.ndarray,
    act_batch: np.ndarray,
    epochs: int = 3,
    batch_size: int = 256,
    lr_floor: float = 3e-5,
) -> PPO:
    """Quick BC pre-training — initializes the policy to imitate the expert.

    Uses Adam + cross-entropy on the policy logits, leaving the value head
    at its initial random values (we'll let PPO figure out V from data).
    """
    # Lower LR for BC (warm-up) — gives nicer convergence before PPO.
    model.policy.optimizer.zero_grad()
    device = model.device
    obs_t = torch.as_tensor(obs_batch, dtype=torch.float32, device=device)
    act_t = torch.as_tensor(act_batch, dtype=torch.long, device=device)
    n = obs_t.shape[0]
    loss_fn = torch.nn.CrossEntropyLoss()
    # Tiny BC step (don't dominate the PPO objective)
    for e in range(epochs):
        idx = np.random.permutation(n)
        for start in range(0, n, batch_size):
            sub = idx[start : start + batch_size]
            logits, _ = model.policy(obs_t[sub])
            loss = loss_fn(logits, act_t[sub])
            loss.backward()
            for g in model.policy.optimizer.param_groups:
                g["lr"] = lr_floor
            model.policy.optimizer.step()
            model.policy.optimizer.zero_grad()
    return model


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train snake with Hamiltonian-cycle pre-training + PPO fine-tune"
    )
    parser.add_argument("--grid", type=int, default=v1cfg.CURRICULUM_MIN_GRID)
    parser.add_argument("--bc-episodes", type=int, default=64,
                        help="Episodes to roll out from Hamiltonian expert for BC")
    parser.add_argument("--bc-epochs", type=int, default=3)
    parser.add_argument("--timesteps", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=str, default=None)
    parser.add_argument("--fine-tune-lr", type=float, default=3e-5,
                        help="Lower LR for PPO fine-tune (per Theo's feedback)")
    args = parser.parse_args()

    out = Path(args.out) if args.out else MODELS_DIR / "hamiltonian_ppo.zip"
    out.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    print(f"📐 Step 1/3: Rolling out Hamiltonian expert on grid {args.grid}…")
    obs_b, act_b = collect_expert_dataset(
        grid_size=args.grid, episodes=args.bc_episodes, seed=args.seed
    )
    print(f"   Expert dataset: {obs_b.shape[0]} (obs, action) pairs")

    print(f"🧠 Step 2/3: Initializing PPO + behavior cloning…")
    env = SnakeEnv(grid_size=args.grid, seed=args.seed)
    model = PPO("MlpPolicy", env, learning_rate=args.fine_tune_lr,
                n_steps=1024, batch_size=128, n_epochs=4,
                ent_coef=0.01, verbose=1, seed=args.seed)
    model = behavior_clone_init(model, obs_b, act_b, epochs=args.bc_epochs)

    print(f"🎓 Step 3/3: PPO fine-tune for {args.timesteps} timesteps (lr={args.fine_tune_lr})…")
    model.learn(total_timesteps=args.timesteps, reset_num_timesteps=True)

    print(f"💾 Saving model to {out}")
    model.save(str(out).replace(".zip", ""))
    print(f"✅ Done in {time.time() - t0:.1f}s")
    print(f"\nNext: python -m v1_snake_rl.play --model {out} --grid {args.grid} --episodes 5")


if __name__ == "__main__":
    main()

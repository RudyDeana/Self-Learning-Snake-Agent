"""Strada 2: train PPO with image obs + CNN policy + body-density reward +
curriculum 6-14.

Usage:
    python -m v3_smart.train_cnn --config v3_smart/configs/ppo_cnn.yaml
    python -m v3_smart.train_cnn --timesteps 500000 --grid-min 8 --grid-max 14
"""
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

# Avoid thread thrashing under parallel runs (per Theo's feedback)
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecEnv, VecMonitor

from shared.config_loader import load_config, merge_overrides
from shared.paths import MODELS_DIR, games_db_path
from v1_snake_rl import config as v1cfg
from v3_smart.body_density import BodyDensityWrapper
from v3_smart.cnn_extractor import policy_kwargs_for
from v3_smart.image_env import SnakeImageEnv


def make_env_fn(grid_size: int, body_alpha: float, store):
    from v2_memory.store import MemoryStore, MemoryEnvWrapper
    def _thunk():
        env = SnakeImageEnv(grid_size=grid_size, include_wall_channel=True)
        if body_alpha > 0:
            env = BodyDensityWrapper(env, alpha=body_alpha)
        if store is not None:
            env = MemoryEnvWrapper(env, store)
        return env
    return _thunk


def build_env(grid_size: int, body_alpha: float, n_envs: int, store) -> VecEnv:
    fns = [make_env_fn(grid_size, body_alpha, store) for _ in range(n_envs)]
    env = DummyVecEnv(fns)
    return VecMonitor(env)


def train_from_config(cfg: dict, overrides: dict | None = None) -> Path:
    cfg = merge_overrides(cfg, overrides or {})

    mo = cfg["model"]
    to = cfg["training"]
    eo = cfg["env"]
    ro = cfg["rewards"]
    lo = cfg["logging"]

    out_dir = Path(lo["model_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "model.zip"

    store = None  # we keep memory on the parent process; child jobs use their own
    env = build_env(
        grid_size=eo["grid_min"],
        body_alpha=float(ro.get("body_density_alpha", 0.0)),
        n_envs=int(to["n_envs"]),
        store=store,
    )

    pk = policy_kwargs_for(mo["algo"], mo["arch"], features_dim=int(mo.get("features_dim", 256)))
    algo = mo["algo"].lower()
    if algo == "ppo":
        model = PPO(
            "MlpPolicy" if mo["arch"] == "mlp" else "CnnPolicy",
            env,
            learning_rate=float(to["learning_rate"]),
            n_steps=int(to["n_steps"]),
            batch_size=int(to["batch_size"]),
            n_epochs=int(to["n_epochs"]),
            gamma=float(to["gamma"]),
            gae_lambda=float(to["gae_lambda"]),
            clip_range=float(to["clip_range"]),
            ent_coef=float(to["ent_coef"]),
            vf_coef=float(to.get("vf_coef", 0.5)),
            max_grad_norm=float(to.get("max_grad_norm", 0.5)),
            policy_kwargs=pk,
            verbose=1,
            seed=int(mo["seed"]),
        )
    else:
        raise ValueError(f"Unsupported algo: {algo}")

    t0 = time.time()
    print(f"🚀 Training {algo.upper()} / {mo['arch'].upper()} for "
          f"{to['total_timesteps']} timesteps, seed={mo['seed']}")
    model.learn(total_timesteps=int(to["total_timesteps"]))
    print(f"✅ Done in {time.time() - t0:.1f}s")
    model.save(str(out_path).replace(".zip", ""))
    print(f"💾 Saved to {out_path}")
    env.close()
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Train snake with CNN + image obs")
    parser.add_argument("--config", type=str, default="v3_smart/configs/ppo_cnn.yaml")
    parser.add_argument("--timesteps", type=int, default=None)
    parser.add_argument("--grid-min", type=int, default=None)
    parser.add_argument("--grid-max", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--body-density-alpha", type=float, default=None)
    parser.add_argument("--ent-coef", type=float, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    overrides = {
        k: v for k, v in {
            "training.total_timesteps": args.timesteps,
            "env.grid_min": args.grid_min,
            "env.grid_max": args.grid_max,
            "model.seed": args.seed,
            "rewards.body_density_alpha": args.body_density_alpha,
            "training.ent_coef": args.ent_coef,
        }.items() if v is not None
    }
    train_from_config(cfg, overrides)


if __name__ == "__main__":
    main()

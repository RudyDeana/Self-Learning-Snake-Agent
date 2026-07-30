"""Train PPO on Snake with curriculum learning + V2 memory storage.

Usage:
    python -m v1_snake_rl.train            # default config, 200k timesteps
    python -m v1_snake_rl.train --fast     # 20k timesteps (quick test)
    python -m v1_snake_rl.train --grid 12  # fixed grid size
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecEnv, VecMonitor

from shared.paths import MODELS_DIR, games_db_path
from v1_snake_rl import config as cfg
from v1_snake_rl.env import SnakeEnv
from v2_memory.store import MemoryStore
from v2_memory.curriculum import Curriculum


def make_env_fn(grid_size: int, store: MemoryStore | None = None):
    def _thunk():
        env = SnakeEnv(grid_size=grid_size)
        if store is not None:
            env = MemoryStore.make_wrapped(env, store)
        return env

    return _thunk


def build_vec_env(grid_size: int, n_envs: int, store: MemoryStore | None) -> VecEnv:
    fns = [make_env_fn(grid_size, store) for _ in range(n_envs)]
    env = DummyVecEnv(fns)
    env = VecMonitor(env)
    return env


def train(
    total_timesteps: int = cfg.TOTAL_TIMESTEPS,
    grid_size: int | None = None,
    model_path: Path | None = None,
    use_curriculum: bool = True,
    store: MemoryStore | None = None,
) -> Path:
    """Train PPO and return the path to the saved model."""
    store = store or MemoryStore(games_db_path())
    curriculum = Curriculum() if use_curriculum else None

    initial_grid = grid_size or (cfg.CURRICULUM_MIN_GRID if use_curriculum else cfg.GRID_SIZE)
    env = build_vec_env(initial_grid, cfg.N_ENVS, store)  # always wrap with store for stats

    model = PPO(
        "MlpPolicy",
        env,
        learning_rate=cfg.LEARNING_RATE,
        n_steps=cfg.N_STEPS,
        batch_size=cfg.BATCH_SIZE,
        n_epochs=cfg.N_EPOCHS,
        gamma=cfg.GAMMA,
        gae_lambda=cfg.GAE_LAMBDA,
        clip_range=cfg.CLIP_RANGE,
        ent_coef=cfg.ENT_COEF,
        verbose=1,
    )

    save_path = model_path or MODELS_DIR / "ppo_snake"
    save_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"🚀 Training PPO for {total_timesteps} timesteps "
          f"(grid={initial_grid}, n_envs={cfg.N_ENVS})")

    if use_curriculum:
        _train_with_curriculum(model, total_timesteps, curriculum, store)
    else:
        t0 = time.time()
        model.learn(total_timesteps=total_timesteps, progress_bar=False)
        print(f"✅ Training done in {time.time() - t0:.1f}s")

    model.save(str(save_path))
    store.close()
    print(f"💾 Model saved to {save_path}.zip")
    return Path(str(save_path) + ".zip")


def _train_with_curriculum(model, total_timesteps: int, curriculum, store):
    """Train while escalating difficulty based on success rate."""
    chunk = max(2_000, total_timesteps // 20)
    trained = 0
    t0 = time.time()
    while trained < total_timesteps:
        remaining = total_timesteps - trained
        steps = min(chunk, remaining)
        model.learn(total_timesteps=steps, reset_num_timesteps=False)
        trained += steps

        # Probe success rate from memory
        rate = store.recent_success_rate(window=cfg.CURRICULUM_WINDOW)
        current = curriculum.current_grid
        if curriculum.should_bump(rate):
            curriculum.bump()
            print(f"📈 Curriculum bumped: grid {current} -> {curriculum.current_grid}")
            # Rebuild env at new difficulty (keep store so success rate remains accurate)
            model.env.close()
            new_env = build_vec_env(
                curriculum.current_grid, cfg.N_ENVS, store
            )
            model.set_env(new_env)
    print(f"✅ Training done in {time.time() - t0:.1f}s "
          f"(final grid size = {curriculum.current_grid})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Snake agent with PPO")
    parser.add_argument("--fast", action="store_true", help="Quick 20k training run")
    parser.add_argument("--grid", type=int, default=None, help="Fixed grid size")
    parser.add_argument("--no-curriculum", action="store_true", help="Disable curriculum")
    parser.add_argument("--timesteps", type=int, default=None, help="Override total timesteps")
    args = parser.parse_args()

    timesteps = args.timesteps or (20_000 if args.fast else cfg.TOTAL_TIMESTEPS)
    train(
        total_timesteps=timesteps,
        grid_size=args.grid,
        use_curriculum=not args.no_curriculum,
    )


if __name__ == "__main__":
    main()

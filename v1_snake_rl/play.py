"""Play a trained PPO agent on Snake (saves games to memory automatically).

Usage:
    python -m v1_snake_rl.play                    # play latest model, 20 games
    python -m v1_snake_rl.play --model X           # play specific model
    python -m v1_snake_rl.play --episodes 5 --grid 10
    python -m v1_snake_rl.play --episodes 5 --save-gif snake.gif  # save best ep as GIF
"""
from __future__ import annotations

import argparse
import io
from pathlib import Path

import numpy as np
from PIL import Image
from stable_baselines3 import PPO

from shared.paths import MODELS_DIR, games_db_path
from v1_snake_rl import config as cfg
from v1_snake_rl.env import SnakeEnv
from v2_memory.store import MemoryStore, MemoryEnvWrapper


def play(
    model_path: Path | None = None,
    episodes: int = 20,
    grid_size: int = cfg.GRID_SIZE,
    deterministic: bool = True,
    store: MemoryStore | None = None,
    save_gif: str | Path | None = None,
    gif_max_size: int = 240,
) -> dict:
    """Run `episodes` episodes with the model and return aggregate stats.

    If `save_gif` is given, also writes the highest-scoring episode as an
    animated GIF (downscaled to `gif_max_size` pixels to keep files small).
    """
    model_path = model_path or MODELS_DIR / "ppo_snake.zip"
    if not Path(model_path).exists():
        raise FileNotFoundError(
            f"No trained model at {model_path}. Run `python -m v1_snake_rl.train` first."
        )

    store = store or MemoryStore(games_db_path())
    base_env = SnakeEnv(grid_size=grid_size)
    env = MemoryEnvWrapper(base_env, store)
    model = PPO.load(str(model_path))

    all_episode_frames: list[list[np.ndarray]] = []
    scores: list[int] = []
    lengths: list[int] = []
    deaths: list[str] = []
    for _ in range(episodes):
        obs, info = env.reset()
        done = False
        ep_frames: list[np.ndarray] = []
        while not done:
            action, _ = model.predict(obs, deterministic=deterministic)
            obs, _reward, terminated, truncated, info = env.step(int(action))
            ep_frames.append(base_env.render())
            done = terminated or truncated
        all_episode_frames.append(ep_frames)
        scores.append(info.get("score", 0))
        lengths.append(info.get("snake_length", 1))
        deaths.append(info.get("death_cause") or "alive")

    gif_path: str | None = None
    if save_gif and any(ep for ep in all_episode_frames):
        # Pick the highest-scoring episode (then longest as tiebreaker)
        best_idx = max(
            range(episodes),
            key=lambda i: (scores[i], len(all_episode_frames[i])),
        )
        frames = all_episode_frames[best_idx]
        pil_frames = [
            Image.fromarray(f).resize((gif_max_size, gif_max_size), Image.NEAREST)
            for f in frames
        ]
        out = Path(save_gif)
        # duration is ms per frame; ~120ms = ~8 fps playback
        pil_frames[0].save(
            out,
            save_all=True,
            append_images=pil_frames[1:],
            duration=120,
            loop=0,
            optimize=False,
        )
        gif_path = str(out)
        print(f"💾 Saved GIF: {gif_path} "
              f"(episode #{best_idx + 1}, score={scores[best_idx]}, "
              f"{len(frames)} frames)")

    stats = {
        "episodes": episodes,
        "avg_score": float(np.mean(scores)),
        "max_score": int(max(scores)),
        "avg_length": float(np.mean(lengths)),
        "death_breakdown": {c: deaths.count(c) for c in set(deaths)},
        "gif_path": gif_path,
    }
    env.close()
    store.close()
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Play Snake with trained agent")
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--grid", type=int, default=cfg.GRID_SIZE)
    parser.add_argument("--stochastic", action="store_true",
                        help="Use stochastic actions instead of deterministic argmax.")
    parser.add_argument("--save-gif", type=str, default=None,
                        help="Path to save the best-scoring episode as a GIF.")
    args = parser.parse_args()
    stats = play(
        model_path=Path(args.model) if args.model else None,
        episodes=args.episodes,
        grid_size=args.grid,
        deterministic=not args.stochastic,
        save_gif=args.save_gif,
    )
    print("\n📊 Stats:")
    for k, v in stats.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()

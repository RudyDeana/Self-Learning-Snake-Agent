"""End-to-end pipeline: train-multi → compare → publish Markdown report.

Usage:
    python -m v3_smart.pipeline --include-strada-1 --include-strada-2 \\
           --timesteps 50000 --episodes 10

This script is what you'd run to demonstrate the whole system end-to-end.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from shared.paths import MODELS_DIR
from v3_smart.compare import evaluate
from v3_smart.train_multi import launch_one


def pipeline(
    configs: list[str],
    seeds: list[int],
    timesteps: int | None = None,
    eval_episodes: int = 10,
    out_root: Path | None = None,
) -> None:
    out_root = out_root or MODELS_DIR / "pipeline_runs" / time.strftime("%Y%m%d_%H%M%S")
    out_root.mkdir(parents=True, exist_ok=True)
    print(f"🛤️  Pipeline → {out_root}")

    # 1) Train every (config, seed) combo — sequential (avoids SQLite / thread thrash)
    trained: list[dict] = []
    for c in configs:
        for s in seeds:
            info = launch_one(c, s, timesteps, out_root)
            if info["returncode"] == 0:
                trained.append(info)
            else:
                print(f"   ⚠️  {info['job']} failed (rc={info['returncode']}); see {info['log']}")

    # 2) Evaluate each surviving model
    results = []
    for t in trained:
        try:
            results.append(evaluate(Path(t["model_path"]), eval_episodes))
        except Exception as e:
            print(f"   ⚠️  eval failed for {t['model_path']}: {e}")

    # 3) Markdown report
    md_path = out_root / "REPORT.md"
    from v3_smart.compare import write_markdown
    write_markdown(results, md_path)
    (out_root / "results.json").write_text(json.dumps(results, indent=2))
    print(f"\n📊 Pipeline complete. Report: {md_path}")
    print(f"   Job summary: {out_root / 'summary.json'}")


def main() -> None:
    parser = argparse.ArgumentParser(description="End-to-end pipeline")
    parser.add_argument("--configs", nargs="+", default=["ppo_mlp", "ppo_cnn", "dqn_cnn"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1])
    parser.add_argument("--timesteps", type=int, default=20000)
    parser.add_argument("--episodes", type=int, default=10)
    args = parser.parse_args()
    pipeline(args.configs, args.seeds, args.timesteps, args.episodes)


if __name__ == "__main__":
    main()

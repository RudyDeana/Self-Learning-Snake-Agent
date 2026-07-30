"""Multi-model parallel training: launch N independent jobs.

Each child runs in its own subprocess with:
  - per-job YAML (so model_dir + log_dir + seed do NOT clobber siblings)
  - per-job SQLite DB file (``AIL_DB_OVERRIDE``)
  - OMP_NUM_THREADS=1, MKL_NUM_THREADS=1, CUDA_VISIBLE_DEVICES=""

Per Theo's feedback: thread starvation otherwise because PyTorch + NumPy
both default to multi-thread BLAS and starve each other in parallel runs.

Usage:
    python -m v3_smart.train_multi --configs ppo_mlp ppo_cnn dqn_cnn --seeds 0 1 2
    python -m v3_smart.train_multi --configs ppo_mlp --seeds 0 --timesteps 20000 --parallel 4
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from shared.config_loader import load_config
from shared.paths import MODELS_DIR


CONFIGS = {
    "ppo_mlp": "v3_smart/configs/ppo_mlp.yaml",
    "ppo_cnn": "v3_smart/configs/ppo_cnn.yaml",
    "dqn_cnn": "v3_smart/configs/dqn_cnn.yaml",
}


def launch_one(
    config_name: str,
    seed: int,
    timesteps_override: int | None,
    out_root: Path,
) -> dict:
    cfg_path = CONFIGS[config_name]
    cfg = load_config(cfg_path)

    # Per-job dirs — ensures NO clobbering when 3 jobs run concurrently.
    job_name = f"{config_name}_seed{seed}"
    cfg.setdefault("logging", {})
    cfg["logging"]["model_dir"] = str(out_root / job_name)
    cfg["logging"]["log_dir"] = str(out_root / job_name / "logs")
    cfg["model"]["seed"] = seed

    out_dir = out_root / job_name
    out_dir.mkdir(parents=True, exist_ok=True)

    job_cfg_path = out_dir / "config.yaml"
    import yaml
    with job_cfg_path.open("w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    # Per-job SQLite (the worker reads the env var to find its own DB file)
    job_db_dir = out_root / "dbs"
    job_db_dir.mkdir(parents=True, exist_ok=True)

    # Thread control + per-job DB
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["CUDA_VISIBLE_DEVICES"] = ""  # CPU-only for parallel multi-seed
    env["AIL_DB_OVERRIDE"] = str(job_db_dir / f"{job_name}.db")

    cmd = [
        sys.executable, "-m", "v3_smart.train_cnn",
        "--config", str(job_cfg_path),
    ]
    if timesteps_override:
        cmd += ["--timesteps", str(timesteps_override)]

    print(f"🚀 {job_name} → {out_dir}")
    log_path = out_dir / "train.log"
    t0 = time.time()
    with log_path.open("w") as f:
        proc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=env)
    duration = time.time() - t0

    return {
        "job": job_name,
        "config": config_name,
        "seed": seed,
        "out_dir": str(out_dir),
        "log": str(log_path),
        "returncode": proc.returncode,
        "duration_s": round(duration, 1),
        "model_path": str(out_dir / "model.zip"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train multiple Snake models")
    parser.add_argument("--configs", nargs="+", default=["ppo_mlp"],
                        choices=list(CONFIGS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--timesteps", type=int, default=None,
                        help="Override timesteps (e.g., 20000 quick demo).")
    parser.add_argument("--parallel", type=int, default=1,
                        help="Number of concurrent jobs (≈NCpus / threads_per_job).")
    parser.add_argument("--out-root", type=str, default=None)
    args = parser.parse_args()

    out_root = Path(args.out_root) if args.out_root else MODELS_DIR / "multi_runs"
    out_root.mkdir(parents=True, exist_ok=True)

    jobs: list[dict] = []
    if args.parallel <= 1:
        for c in args.configs:
            for s in args.seeds:
                jobs.append(launch_one(c, s, args.timesteps, out_root))
    else:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=args.parallel) as ex:
            futs = [
                ex.submit(launch_one, c, s, args.timesteps, out_root)
                for c in args.configs for s in args.seeds
            ]
            for f in futs:
                jobs.append(f.result())

    summary = {
        "started": time.strftime("%Y-%m-%d %H:%M:%S"),
        "out_root": str(out_root),
        "jobs": jobs,
    }
    summary_path = out_root / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    print(f"\n📊 Summary: {summary_path}")
    for j in jobs:
        print(f"  {j['job']:24s}  rc={j['returncode']}  {j['duration_s']}s · {j['model_path']}")


if __name__ == "__main__":
    main()

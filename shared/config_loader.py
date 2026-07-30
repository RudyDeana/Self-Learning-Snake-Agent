"""YAML / JSON config loader for v3_smart training scripts.

Usage in a train script:
    >>> cfg = load_config("v3_smart/configs/ppo_cnn.yaml")
    >>> cfg = merge_overrides(cfg, {"training.total_timesteps": 500_000})
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml


def load_config(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    with p.open() as f:
        if p.suffix in {".yaml", ".yml"}:
            return yaml.safe_load(f)
        if p.suffix == ".json":
            return json.load(f)
        raise ValueError(f"Unsupported config format: {p.suffix}")


def merge_overrides(base: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    """Deep-merge dotted-key overrides into a nested dict."""
    out: dict[str, Any] = json.loads(json.dumps(base))  # deep copy
    for k, v in (overrides or {}).items():
        _set_dotted(out, k, v)
    return out


def _set_dotted(d: dict[str, Any], key: str, value: Any) -> None:
    parts = key.split(".")
    cur = d
    for p in parts[:-1]:
        cur = cur.setdefault(p, {})
    cur[parts[-1]] = value


def save_config(cfg: dict[str, Any], path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

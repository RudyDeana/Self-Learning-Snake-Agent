"""Centralized project paths."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
LOGS_DIR = ROOT / "logs"
GAMES_DB_DIR = DATA_DIR / "games"

DATA_DIR.mkdir(parents=True, exist_ok=True)
GAMES_DB_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)
LOGS_DIR.mkdir(parents=True, exist_ok=True)


def games_db_path() -> Path:
    """Path of the SQLite game DB.

    Honours ``AIL_DB_OVERRIDE`` so parallel training jobs (e.g. launched by
    ``v3_smart.train_multi``) can each point at their own DB file instead
    of contending for a single shared one.
    """
    override = os.environ.get("AIL_DB_OVERRIDE")
    if override:
        p = Path(override)
        p.parent.mkdir(parents=True, exist_ok=True)
        return p
    return GAMES_DB_DIR / "games.db"


def all_models() -> list[Path]:
    """Convenience: every ``.zip`` checkpoint under ``models/`` recursively."""
    if not MODELS_DIR.exists():
        return []
    return sorted(MODELS_DIR.rglob("*.zip"))

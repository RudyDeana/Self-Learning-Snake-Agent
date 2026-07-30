"""SQLite-backed memory store for Snake episodes + gym env wrapper."""
from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import pandas as pd


SCHEMA = """
CREATE TABLE IF NOT EXISTS episodes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    started_at REAL NOT NULL,
    grid_size INTEGER NOT NULL,
    score INTEGER,
    snake_length INTEGER,
    steps INTEGER,
    death_cause TEXT,
    success INTEGER DEFAULT 0
);

CREATE TABLE IF NOT EXISTS steps (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    episode_id INTEGER NOT NULL,
    step_idx INTEGER NOT NULL,
    obs_json TEXT NOT NULL,
    action INTEGER NOT NULL,
    reward REAL,
    done INTEGER NOT NULL DEFAULT 0,
    FOREIGN KEY (episode_id) REFERENCES episodes(id)
);

CREATE INDEX IF NOT EXISTS idx_episodes_death ON episodes(death_cause);
CREATE INDEX IF NOT EXISTS idx_episodes_started ON episodes(started_at);
"""


class MemoryStore:
    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        # check_same_thread=False + WAL + busy_timeout avoid lock storms
        # when N_ENVS parallel vec envs all hit the store every step.
        self._conn = sqlite3.connect(
            str(self.db_path), check_same_thread=False, timeout=30.0,
        )
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.execute("PRAGMA busy_timeout=30000")
        self._init_schema()

    def _init_schema(self) -> None:
        self._conn.executescript(SCHEMA)
        self._conn.commit()

    # ------------------------------------------------------------------ #
    # Episode lifecycle
    # ------------------------------------------------------------------ #
    def start_episode(self, grid_size: int) -> int:
        cur = self._conn.execute(
            "INSERT INTO episodes (started_at, grid_size) VALUES (?, ?)",
            (time.time(), grid_size),
        )
        self._conn.commit()
        return int(cur.lastrowid)

    def end_episode(
        self,
        ep_id: int,
        score: int,
        death: str,
        steps: int | None = None,
        snake_length: int | None = None,
    ) -> None:
        success = int(death == "ok")
        self._conn.execute(
            """UPDATE episodes
                  SET score = ?, death_cause = ?, success = ?,
                      steps = COALESCE(?, steps),
                      snake_length = COALESCE(?, snake_length)
                WHERE id = ?""",
            (score, death, success, steps, snake_length, ep_id),
        )
        self._conn.commit()

    def log_step(
        self,
        ep_id: int,
        obs: np.ndarray,
        action: int,
        reward: float | None = None,
        done: bool = False,
        step_idx: int | None = None,
    ) -> None:
        if step_idx is None:
            row = self._conn.execute(
                "SELECT COALESCE(MAX(step_idx), -1) + 1 AS next FROM steps WHERE episode_id = ?",
                (ep_id,),
            ).fetchone()
            step_idx = int(row["next"])
        self._conn.execute(
            "INSERT INTO steps (episode_id, step_idx, obs_json, action, reward, done) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (
                ep_id,
                int(step_idx),
                json.dumps(np.asarray(obs, dtype=np.float32).round(4).tolist()),
                int(action),
                None if reward is None else float(reward),
                int(bool(done)),
            ),
        )
        self._conn.commit()

    # ------------------------------------------------------------------ #
    # Queries
    # ------------------------------------------------------------------ #
    def recent_episodes(self, limit: int = 100) -> pd.DataFrame:
        return pd.read_sql_query(
            "SELECT * FROM episodes ORDER BY started_at DESC LIMIT ?",
            self._conn,
            params=(limit,),
        )

    def recent_success_rate(self, window: int = 50) -> float:
        row = self._conn.execute(
            "SELECT AVG(success) AS rate FROM "
            "(SELECT success FROM episodes WHERE death_cause IS NOT NULL "
            "ORDER BY started_at DESC LIMIT ?)",
            (window,),
        ).fetchone()
        return float(row["rate"] or 0.0)

    def death_breakdown(self, window: int = 200) -> dict[str, int]:
        df = pd.read_sql_query(
            "SELECT death_cause, COUNT(*) AS c FROM episodes "
            "WHERE death_cause IS NOT NULL ORDER BY started_at DESC LIMIT ?",
            self._conn,
            params=(window,),
        )
        if df.empty:
            return {}
        return dict(zip(df["death_cause"].tolist(), df["c"].astype(int).tolist()))

    def get_steps(self, ep_id: int) -> pd.DataFrame:
        return pd.read_sql_query(
            "SELECT * FROM steps WHERE episode_id = ? ORDER BY step_idx",
            self._conn,
            params=(ep_id,),
        )

    def last_n_episodes(self, n: int = 1) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT * FROM episodes WHERE death_cause IS NOT NULL "
            "ORDER BY started_at DESC LIMIT ?",
            (n,),
        ).fetchall()
        return [dict(r) for r in rows]

    # ------------------------------------------------------------------ #
    # Housekeeping
    # ------------------------------------------------------------------ #
    def prune(self, keep: int = 1000) -> None:
        self._conn.execute(
            "DELETE FROM steps WHERE episode_id NOT IN "
            "(SELECT id FROM episodes ORDER BY started_at DESC LIMIT ?)",
            (keep,),
        )
        self._conn.execute(
            "DELETE FROM episodes WHERE id NOT IN "
            "(SELECT id FROM episodes ORDER BY started_at DESC LIMIT ?)",
            (keep,),
        )
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    # ------------------------------------------------------------------ #
    # Env wrapper factory
    # ------------------------------------------------------------------ #
    @staticmethod
    def make_wrapped(env, store: "MemoryStore"):
        return MemoryEnvWrapper(env, store)


class MemoryEnvWrapper(gym.Wrapper):
    """Gym wrapper that logs each episode to a MemoryStore."""

    def __init__(self, env, store: MemoryStore) -> None:
        super().__init__(env)
        self.store = store
        self.ep_id: int | None = None
        self._step_idx = 0

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        grid_size = getattr(self.env, "grid_size", info.get("grid_size", 10))
        self.ep_id = self.store.start_episode(grid_size=grid_size)
        self._step_idx = 0
        self.store.log_step(
            self.ep_id, obs, action=0, reward=0.0, done=False, step_idx=self._step_idx
        )
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self._step_idx += 1
        done = bool(terminated or truncated)
        self.store.log_step(
            self.ep_id, obs, int(action), reward=float(reward), done=done,
            step_idx=self._step_idx,
        )
        if done:
            death = info.get("death_cause") or "ok"
            score = info.get("score", 0)
            self.store.end_episode(
                self.ep_id,
                score=score,
                death=death,
                steps=self._step_idx,
                snake_length=info.get("snake_length", 1),
            )
        return obs, reward, terminated, truncated, info

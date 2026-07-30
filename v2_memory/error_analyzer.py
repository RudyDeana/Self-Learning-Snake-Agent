"""Analyze past game episodes to find patterns of failure."""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from .store import MemoryStore


@dataclass
class ErrorReport:
    total_games: int
    success_rate: float
    death_breakdown: dict[str, int]
    avg_score: float
    worst_death: str
    recommendations: list[str]

    def to_dict(self) -> dict:
        return {
            "total_games": self.total_games,
            "success_rate": round(self.success_rate, 3),
            "death_breakdown": self.death_breakdown,
            "avg_score": round(self.avg_score, 2),
            "worst_death": self.worst_death,
            "recommendations": self.recommendations,
        }


class ErrorAnalyzer:
    DEATH_RECOMMENDATIONS = {
        "wall": "Many wall deaths: increase danger-detection weight in obs "
                "or add more wall-avoidance examples to replay buffer.",
        "self": "Many self-collisions: reward shaping for survival may be too "
                "weak; consider longer-tail reward or look-ahead CR=2 in training.",
        "timeout": "Agent gets stuck in loops: increase ent_coef or penalize "
                   "repeated states via count-based exploration.",
    }

    def __init__(self, store: MemoryStore, window: int = 200) -> None:
        self.store = store
        self.window = window

    def analyze(self) -> ErrorReport:
        df = self.store.recent_episodes(limit=self.window)
        if df.empty:
            return ErrorReport(
                total_games=0,
                success_rate=0.0,
                death_breakdown={},
                avg_score=0.0,
                worst_death="-",
                recommendations=[],
            )

        deaths = self.store.death_breakdown(window=self.window)
        total = int(df.shape[0])
        successes = int(df["success"].sum())
        avg_score = float(df["score"].mean() or 0.0)
        success_rate = successes / max(1, total)
        worst = (
            max(deaths, key=deaths.get) if deaths else "-"
        )

        recos: list[str] = []
        emitted_keys: set[str] = set()
        # Flag dominant causes (> 50% of non-OK deaths)
        non_ok = {k: v for k, v in deaths.items() if k != "ok"}
        for cause, count in non_ok.items():
            share = count / max(1, sum(non_ok.values()))
            if share >= 0.5 and cause in self.DEATH_RECOMMENDATIONS:
                recos.append(f"[{cause}] {self.DEATH_RECOMMENDATIONS[cause]}")
                emitted_keys.add(cause)
        if successes < 0.2 * total and "curiosity" not in emitted_keys:
            recos.append("Increase curiosity/exploration (raise ent_coef).")
            emitted_keys.add("curiosity")

        return ErrorReport(
            total_games=total,
            success_rate=success_rate,
            death_breakdown=deaths,
            avg_score=avg_score,
            worst_death=worst,
            recommendations=recos,
        )

    def death_patterns_by_grid(self) -> pd.DataFrame:
        df = self.store.recent_episodes(limit=self.window)
        if df.empty:
            return df
        return (
            df.groupby(["grid_size", "death_cause"])
            .size()
            .unstack(fill_value=0)
            .reset_index()
        )

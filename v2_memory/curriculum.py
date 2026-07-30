"""Adaptive curriculum: increase difficulty as the agent improves."""
from __future__ import annotations

from v1_snake_rl import config as cfg


class Curriculum:
    """Track current grid size; bump it when agent is winning consistently."""

    def __init__(
        self,
        min_grid: int = cfg.CURRICULUM_MIN_GRID,
        max_grid: int = cfg.CURRICULUM_MAX_GRID,
        bump_threshold: float = cfg.CURRICULUM_BUMP_THRESHOLD,
        name: str = "default",
    ) -> None:
        self.min_grid = min_grid
        self.max_grid = max_grid
        self.bump_threshold = bump_threshold
        self.current_grid = min_grid
        self._name = name

    def should_bump(self, success_rate: float) -> bool:
        return (
            self.current_grid < self.max_grid
            and success_rate >= self.bump_threshold
        )

    def bump(self) -> int:
        if self.current_grid < self.max_grid:
            self.current_grid += 1
        return self.current_grid

    def reset(self) -> None:
        self.current_grid = self.min_grid

    @property
    def name(self) -> str:
        return self._name

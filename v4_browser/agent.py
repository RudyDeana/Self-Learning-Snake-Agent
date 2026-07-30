"""High-level BrowserAgent.

Composes planner + atomic actions + V2 MemoryStore so every click is logged
alongside its screenshot.

Usage (programmatic):
    from v4_browser import BrowserAgent
    agent = BrowserAgent(headless=True)
    agent.run("go to github.com and search for stable-baselines3")

Usage (CLI):
    python -m v4_browser.cli --goal "search for snake rl on github" \\
        --screenshots data/screenshots
"""
from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path

from .actions import (
    ActionResult, build_driver, click, fill, navigate, screenshot, submit, wait_for,
)
from .planner import ActionSpec, explain_plan, parse_goal
from v2_memory.store import MemoryStore


SCREENSHOTS_DIR = Path("data/screenshots")


class BrowserAgent:
    def __init__(
        self,
        headless: bool = True,
        store: MemoryStore | None = None,
        screenshots_dir: Path | None = None,
    ) -> None:
        self.driver = build_driver(headless=headless)
        self.store = store or MemoryStore()
        self.shots = screenshots_dir or SCREENSHOTS_DIR
        self.shots.mkdir(parents=True, exist_ok=True)
        self.episode_id: int | None = None

    @property
    def driver_obj(self):
        return self.driver

    # ------------------------------------------------------------------ #
    # Memory / episode lifecycle
    # ------------------------------------------------------------------ #
    def _start_episode(self, goal: str, plan: list[ActionSpec]) -> int:
        self.episode_id = self.store.start_episode_grid_legacy(
            grid_size=0) if hasattr(self.store, "start_episode_grid_legacy") else None
        if self.episode_id is None:
            # Fallback: write a goal row directly through public API
            self.episode_id = self.store.start_episode(grid_size=0)
        # annotate via the obs column with the goal + plan packed as JSON
        payload = json.dumps({"goal": goal, "plan": [
            {"kind": s.kind, "target": s.target, "args": s.args}
            for s in plan
        ]})
        self.store._conn.execute(
            "UPDATE episodes SET death_cause = ? WHERE id = ?",
            (f"GOAL:{payload[:200]}", self.episode_id),
        )
        self.store._conn.commit()
        return self.episode_id

    def _end_episode(self, success_count: int, total: int) -> None:
        if self.episode_id is None:
            return
        score = int(success_count)
        death = "ok" if success_count == total else f"failed_at_{total - success_count}"
        self.store.end_episode(
            self.episode_id, score=score, death=death, steps=total,
            snake_length=0,
        )

    def _log(self, kind: str, target: str, args: dict,
             reward: float, done: bool, screenshot: str | None) -> None:
        obs = json.dumps({
            "kind": kind, "target": target, "args": args,
            "shot": screenshot, "ts": datetime.now().isoformat(timespec="seconds"),
        })
        self.store.log_step(
            self.episode_id, obs, 0, reward=reward, done=done,
        )

    # ------------------------------------------------------------------ #
    # Run a plan
    # ------------------------------------------------------------------ #
    def run(self, goal: str) -> dict:
        plan = parse_goal(goal)
        plan_summary = explain_plan(plan)
        (self.shots / "plan.txt").write_text(plan_summary)

        self._start_episode(goal, plan)

        results: list[ActionResult] = []
        for spec in plan:
            res = self._dispatch(spec)
            results.append(res)
            reward = 1.0 if res.success else -0.5
            self._log(spec.kind, spec.target, spec.args,
                      reward=reward, done=False, screenshot=res.screenshot_path)

        success_count = sum(1 for r in results if r.success)
        self._log("end", "", {"successes": success_count,
                              "total": len(results)},
                  reward=0.0, done=True, screenshot=None)
        self._end_episode(success_count, len(results))
        return {"goal": goal, "plan_lines": plan_summary,
                "successes": success_count, "total": len(results),
                "results": [r.to_dict() for r in results]}

    def _dispatch(self, spec: ActionSpec) -> ActionResult:
        if spec.kind == "navigate":
            return navigate(self.driver, spec.args.get("url", spec.target),
                            out_dir=self.shots)
        if spec.kind == "click":
            return click(self.driver, spec.target,
                         by=spec.args.get("by", "css"), out_dir=self.shots)
        if spec.kind == "fill":
            return fill(self.driver, spec.target, spec.args.get("text", ""),
                        by=spec.args.get("by", "css"), out_dir=self.shots)
        if spec.kind == "submit":
            return submit(self.driver, spec.target,
                          by=spec.args.get("by", "css"), out_dir=self.shots)
        if spec.kind == "wait_for":
            return wait_for(self.driver, spec.target,
                            by=spec.args.get("by", "css"),
                            timeout=float(spec.args.get("timeout", 5.0)))
        if spec.kind == "screenshot":
            return screenshot(self.driver, self.shots)
        return ActionResult(False, spec.kind, spec.target, spec.args,
                            error=f"unknown kind {spec.kind}")

    def close(self) -> None:
        try:
            self.driver.quit()
        except Exception:
            pass
        try:
            self.store.close()
        except Exception:
            pass

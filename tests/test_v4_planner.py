"""Unit tests for V4 planner."""
from __future__ import annotations

import pytest

from v4_browser.planner import explain_plan, parse_goal


@pytest.mark.parametrize("goal,min_kind", [
    ("go to github.com", "navigate"),
    ("visit https://example.com", "navigate"),
    ("search for snake rl on github", "navigate"),
    ("fill username with alice", "fill"),
])
def test_plan_has_expected_kind(goal: str, min_kind: str):
    plan = parse_goal(goal)
    kinds = [s.kind for s in plan]
    assert min_kind in kinds


def test_plan_ends_with_screenshot():
    plan = parse_goal("go to github.com")
    assert plan[-1].kind == "screenshot"


def test_explain_plan_is_text():
    txt = explain_plan(parse_goal("go to github.com"))
    assert isinstance(txt, str)
    assert "navigate" in txt

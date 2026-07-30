"""Unit tests for the V5 strategy selector."""
from __future__ import annotations

import os

import pytest

from v5_llm.strategy import (
    Strategies,
    choose_strategy,
    pick,
    strategy_to_policy_kwargs,
)


@pytest.mark.parametrize("task,expected", [
    ("explore the snake game", "explorer"),
    ("carefully avoid walls", "safe"),
    ("safe and cautious play", "safe"),
    ("balanced approach", "combo"),
    ("score as high as possible", "greedy"),
])
def test_rule_based_strategy(task: str, expected: str):
    s = choose_strategy(task)
    assert s["name"] == expected


def test_no_llm_falls_back_to_rule(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    s = pick("score points", prefer_llm=True)
    assert s["source"] == "rule_based"
    assert s["name"] in Strategies().__dataclass_fields__


def test_strategy_overrides_are_floats():
    s = choose_strategy("explore")
    out = strategy_to_policy_kwargs(s)
    assert out["training.ent_coef"] == pytest.approx(0.10)
    assert out["rewards.body_density_alpha"] == pytest.approx(0.0)


def test_strategies_have_unique_ent_coefs():
    s = Strategies()
    ents = [getattr(s, n)["ent_coef"] for n in s.names()]
    assert len(set(ents)) == len(ents), "duplicate ent_coefs across strategies"

"""Strategy selector for V5.

A "strategy" is a high-level description of how the agent should behave:

    greedy      → eat food whenever within 2 steps, ignore risk
    explorer    → high ent_coef, deviation-from-cycle allowed
    safe        → conservative: avoid self-densification, hug walls
    combo       → greedy until near danger, then safe

For the Snake environment (this repo), the strategy is translated into
``policy_kwargs`` overrides that modulate the trained base model:

    greedy    → ent_coef decrease, reward bias toward food
    explorer  → ent_coef increase
    safe      → body-density penalty increase
    combo     → dynamic alpha based on internal "danger" signal

If ``OPENAI_API_KEY`` is set, V5 also includes a prompt template that asks
GPT-4 / a local transformer to choose a strategy from a free-text task.
With LLM disabled (no key, or ``--strategy-rule-only``), the rule-based
fallback is used.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Optional

import numpy as np


@dataclass
class Strategies:
    """Container for the four named strategies."""

    greedy: dict = field(default_factory=lambda: {
        "name": "greedy", "ent_coef": 0.01, "body_density_alpha": 0.0,
        "food_priority": "high",
    })
    explorer: dict = field(default_factory=lambda: {
        "name": "explorer", "ent_coef": 0.10, "body_density_alpha": 0.0,
        "food_priority": "low",
    })
    safe: dict = field(default_factory=lambda: {
        "name": "safe", "ent_coef": 0.005, "body_density_alpha": 0.10,
        "food_priority": "low",
    })
    combo: dict = field(default_factory=lambda: {
        "name": "combo", "ent_coef": 0.02, "body_density_alpha": 0.05,
        "food_priority": "high",
    })

    def names(self) -> list[str]:
        return list(self.__dataclass_fields__.keys())


_STRATEGIES = Strategies()


def choose_strategy(task: str) -> dict:
    """Rule-based strategy selector from free-text task.

    Heuristic (no LLM):
        - "explore" or "discover" → explorer
        - "safe" or "careful"      → safe
        - "combo" or "balanced"    → combo
        - default (greedy)         → greedy
    """
    t = task.lower()
    if any(k in t for k in ("explore", "discover", "experiment", "creative")):
        return _STRATEGIES.explorer
    if any(k in t for k in ("safe", "careful", "cautious", "careful")):
        return _STRATEGIES.safe
    if any(k in t for k in ("combo", "balanced", "mixed", "adaptive")):
        return _STRATEGIES.combo
    return _STRATEGIES.greedy


def strategy_to_policy_kwargs(strategy: dict) -> dict:
    """Translate a strategy dict into a policy_kwargs-style override.

    Returns a flat dict with ent_coef, body_density_alpha. Apply these
    when running v3_smart.train_cnn by passing them as CLI overrides.
    """
    return {
        "training.ent_coef": float(strategy["ent_coef"]),
        "rewards.body_density_alpha": float(strategy["body_density_alpha"]),
    }


# ----------------------------------------------------------------------- #
# LLM-driven path (optional)
# ----------------------------------------------------------------------- #
_PROMPT_TEMPLATE = """You are an RL meta-strategist. The user has the following task
and wants you to pick ONE of these strategies:

{strategies}

Task: "{task}"

Reply with a single JSON object exactly like:
{{"strategy": "<one of {names}>", "reason": "<one sentence>"}}
"""


def _try_llm(task: str, model: str = "gpt-4o-mini") -> Optional[dict]:
    """If OPENAI_API_KEY is set, ask an LLM to choose a strategy."""
    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        return None
    try:
        import openai
    except ImportError as e:
        print(f"[v5] openai package missing: {e}; falling back to rule-based")
        return None

    # openai SDK v1.x renamed the base class to APIError; older code may
    # still expose OpenAIError. Use getattr to accept both.
    _api_err = getattr(openai, "APIError", None)
    _legacy_err = getattr(openai, "OpenAIError", None)
    _openai_errs: tuple = tuple(t for t in (_api_err, _legacy_err) if t is not None)
    if not _openai_errs:
        _openai_errs = (Exception,)  # last-resort broadest catch

    try:
        client = openai.OpenAI(api_key=key)
        prompt = _PROMPT_TEMPLATE.format(
            strategies="- " + "\n- ".join(
                f"{n}: {getattr(_STRATEGIES, n)['food_priority']}-priority "
                f"food, ent_coef={getattr(_STRATEGIES, n)['ent_coef']}"
                for n in _STRATEGIES.names()
            ),
            names=_STRATEGIES.names(),
            task=task,
        )
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
        )
        content = resp.choices[0].message.content.strip()
        parsed = json.loads(content)
        chosen = parsed.get("strategy", "greedy").lower()
        if chosen not in _STRATEGIES.names():
            print(f"[v5] LLM returned invalid strategy '{chosen}'; falling back")
            return None
        return {"name": chosen,
                "reasoning": parsed.get("reason", ""),
                "source": "llm",
                **{k: v for k, v in getattr(_STRATEGIES, chosen).items()
                   if k != "name"}}
    except (*_openai_errs, json.JSONDecodeError, KeyError) as e:
        print(f"[v5] LLM call failed: {type(e).__name__}: {e}; falling back")
        return None
    except Exception as e:
        # Genuinely unexpected — preserve the original cause in the traceback
        raise RuntimeError(f"[v5] unexpected LLM error: {e}") from e


def pick(task: str, prefer_llm: bool = True) -> dict:
    """High-level pick: try LLM first if available, else fall back to rule."""
    if prefer_llm:
        llm = _try_llm(task)
        if llm is not None:
            return llm
    return {"name": choose_strategy(task)["name"],
            "source": "rule_based",
            **{k: v for k, v in choose_strategy(task).items() if k != "name"}}

"""V5 — LLM-Driven Strategy + RL Execution.

Idea: decompose a task into a high-level STRATEGY (chosen by an LLM, or by a
rule-based fallback when no API key is available) and a low-level EXECUTOR
(any existing model — V1/V2/V3 model already trained).

V5 ships:
- Prompt templates for strategy selection
- Rule-based strategy fallback (greedy / explorer / safe / combo)
- Strategy→action-parameter mapping compatible with v1_snake_rl/play.py

To get real LLM-driven strategies set ``OPENAI_API_KEY`` or use a local
transformers model — both paths are stubbed.
"""
from .strategy import Strategies, choose_strategy, strategy_to_policy_kwargs

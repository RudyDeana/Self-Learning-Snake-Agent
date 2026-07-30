"""V4 — Browser agent.

A rule-based planner that takes a natural-language goal and executes it in a
Selenium-driven Chrome session: navigate, click, fill, submit, screenshot.
Memory of every action is persisted to SQLite (same store as V2).

No LLM is required for V4; for LLM-driven planning, see V5.
"""
from .agent import BrowserAgent
from .actions import (
    click,
    fill,
    navigate,
    screenshot,
    submit,
    wait_for,
)
from .planner import parse_goal

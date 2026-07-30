"""Rule-based goal parser: maps NL goal string → list of action specs.

Why rule-based instead of LLM? The user's V4 spec says
"open Chrome, search info, click buttons, fill forms" — these map to a small
finite set of patterns we can recognise deterministically:

    "go to URL"               → navigate(URL)
    "search for X on SITE"    → navigate(SITE), fill(input[type=search], X), submit
    "click <text>"            → click(<text>)
    "fill <field> with X"     → fill(<field>, X)
    "submit" / "press enter"  → submit on last filled element

The parser returns a list of ``ActionSpec`` namedtuples that the executor runs.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional


@dataclass
class ActionSpec:
    kind: str
    target: str
    args: dict


_URL_RE = re.compile(r"(https?://[^\s]+|[a-z0-9-]+\.[a-z]{2,}(/\S*)?)", re.I)
_GO_TO_RE = re.compile(r"(?:go to|visit|open)\s+(\S+)", re.I)
_SEARCH_RE = re.compile(
    r"search(?:\s+for)?\s+(.+?)(?:\s+on\s+(\S+))?$", re.I
)
_CLICK_RE = re.compile(r"click\s+(?:on\s+)?(.+)", re.I)
_FILL_RE = re.compile(
    r"(?:fill|type\s+into)\s+(?:the\s+)?(.+?)\s+(?:with|as)\s+(.+)", re.I
)


def _make_url(s: str) -> str:
    if s.startswith("http"):
        return s
    if "google" in s.lower():
        return "https://www.google.com"
    if "github" in s.lower():
        return f"https://github.com/{s.split('/')[-1]}"
    if "." in s:
        return f"https://{s}"
    return f"https://www.google.com/search?q={s}"


def parse_goal(goal: str) -> list[ActionSpec]:
    """Convert a free-text goal into ordered action specs.

    Returns *at least* a navigate step; downstream executor may extend further.
    """
    g = goal.strip()
    out: list[ActionSpec] = []

    # URL spec = "go to URL" or "visit URL"
    m = _GO_TO_RE.search(g)
    if m:
        out.append(ActionSpec("navigate", m.group(1),
                              {"url": _make_url(m.group(1))}))

    # Search spec
    m = _SEARCH_RE.search(g)
    if m:
        query, site = m.group(1).strip(), m.group(2)
        if site is None and out == []:
            # No site given, default to google
            out.append(ActionSpec("navigate", "google",
                                  {"url": "https://www.google.com"}))
            site = "google"
        elif site is not None:
            out.append(ActionSpec("navigate", site,
                                  {"url": _make_url(site)}))
        out.append(ActionSpec("wait_for", "input[name=q], input[type=search]",
                              {"timeout": 5.0}))
        out.append(ActionSpec("fill", "input[name=q], input[type=search]",
                              {"text": query}))
        out.append(ActionSpec("submit", "input[name=q], input[type=search]", {}))

    # Click spec
    m = _CLICK_RE.search(g)
    if m and "click" not in goal.lower().split()[0:1]:
        # Only treat "click X" as a click action
        out.append(ActionSpec("click", m.group(1).strip(), {"by": "css"}))

    # Fill spec
    m = _FILL_RE.search(g)
    if m:
        out.append(ActionSpec("fill", m.group(1).strip(),
                              {"text": m.group(2).strip()}))

    # Default: if nothing matched, treat whole goal as URL or query
    if not out:
        if " " not in g:
            out.append(ActionSpec("navigate", g, {"url": _make_url(g)}))
        else:
            out.append(ActionSpec("navigate", "google",
                                  {"url": "https://www.google.com"}))
            out.append(ActionSpec("wait_for",
                                  "input[name=q], input[type=search]",
                                  {"timeout": 5.0}))
            out.append(ActionSpec("fill", "input[name=q], input[type=search]",
                                  {"text": g}))
            out.append(ActionSpec("submit",
                                  "input[name=q], input[type=search]", {}))

    # Append a screenshot at the end for visual proof
    out.append(ActionSpec("screenshot", "", {}))
    return out


def explain_plan(specs: list[ActionSpec]) -> str:
    """Human-readable plan summary for the dashboard."""
    return "\n".join(
        f"  {i + 1}. {s.kind:<11s} {s.target}  args={s.args}"
        for i, s in enumerate(specs)
    )

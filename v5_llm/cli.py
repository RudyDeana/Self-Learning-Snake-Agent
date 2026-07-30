"""V5 CLI demo.

Usage:
    python -m v5_llm.cli --task "balance safe exploration and food seeking"
    python -m v5_llm.cli --task "carefully avoid walls" --rule-only
"""
from __future__ import annotations

import argparse
import json

from .strategy import pick, strategy_to_policy_kwargs


def main() -> None:
    parser = argparse.ArgumentParser(
        description="V5 LLM-driven strategy selector"
    )
    parser.add_argument("--task", type=str, required=True,
                        help="Free-text task/intent for the agent")
    parser.add_argument("--rule-only", action="store_true",
                        help="Skip the LLM path; use rule-based strategy only.")
    args = parser.parse_args()

    chosen = pick(args.task, prefer_llm=not args.rule_only)
    overrides = strategy_to_policy_kwargs(chosen)
    print(json.dumps({
        "task": args.task,
        "strategy": chosen,
        "policy_kwargs_overrides": overrides,
    }, indent=2))


if __name__ == "__main__":
    main()

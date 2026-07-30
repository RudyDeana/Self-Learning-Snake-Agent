"""V4 Browser Agent — CLI demo.

Examples:
    # Search and screenshot
    python -m v4_browser.cli --goal "search for snake reinforcement learning on github"

    # Visit a page
    python -m v4_browser.cli --goal "go to github.com/ailearning"

    # Visible (non-headless) Chrome
    python -m v4_browser.cli --goal "go to wikipedia.org" --browser visible
"""
from __future__ import annotations

import argparse
import json

from .agent import BrowserAgent
from .planner import explain_plan, parse_goal


def main() -> None:
    parser = argparse.ArgumentParser(
        description="V4 Browser agent (Selenium-backed Chrome driver)"
    )
    parser.add_argument("--goal", type=str, required=True,
                        help="Natural-language goal (e.g. 'search for X on github.com')")
    parser.add_argument("--browser", choices=["headless", "visible"],
                        default="headless")
    parser.add_argument("--screenshots", type=str, default="data/screenshots")
    args = parser.parse_args()

    # Show what the agent *plans* to do before it touches the browser
    print("🎯 Goal:", args.goal)
    print(explain_plan(parse_goal(args.goal)))
    print()

    if not args.goal:
        print("Error: --goal is required")
        raise SystemExit(2)

    agent = BrowserAgent(
        headless=(args.browser == "headless"),
        screenshots_dir=args.screenshots,
    )
    try:
        runtime_summary = agent.run(args.goal)
        print(json.dumps(runtime_summary, indent=2, default=str))
    finally:
        agent.close()


if __name__ == "__main__":
    main()

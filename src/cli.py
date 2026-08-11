"""
CLI entrypoint.

Usage:
    python -m src.cli "How does Company X's pricing compare to its two closest competitors?"
    python -m src.cli "..." --auto-approve --max-iterations 2
"""

from __future__ import annotations

import argparse
import datetime
import pathlib

from src.agent.graph import build_graph
from src.agent.state import new_state

REPORTS_DIR = pathlib.Path(__file__).parent.parent / "reports"


def main() -> None:
    parser = argparse.ArgumentParser(description="Autonomous research agent")
    parser.add_argument("query", help="The research question to investigate")
    parser.add_argument("--auto-approve", action="store_true", help="Skip the human approval gate")
    parser.add_argument("--max-iterations", type=int, default=3, help="Max critic->executor loop rounds")
    args = parser.parse_args()

    graph = build_graph(auto_approve=args.auto_approve)
    state = new_state(args.query, max_iterations=args.max_iterations)

    print(f"Query: {args.query}\n")
    final_state = graph.invoke(state)

    if final_state["status"] == "rejected":
        print("Plan was not approved. Exiting without making any tool calls.")
        return

    print("\n--- Findings ---")
    for f in final_state["findings"]:
        print(f"[{f['tool']}] {f['query']}\n  -> {f['result'][:200]}\n")

    if final_state.get("critique"):
        print(f"--- Critic verdict: sufficient={final_state['critique']['sufficient']} ---")
        for gap in final_state["critique"]["gaps"]:
            print(f"  gap noted: {gap}")

    print("\n--- Final Report ---\n")
    print(final_state["final_report"])

    REPORTS_DIR.mkdir(exist_ok=True)
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = REPORTS_DIR / f"report_{timestamp}.md"
    out_path.write_text(final_state["final_report"])
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()

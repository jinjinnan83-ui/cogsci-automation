"""Resume plan_and_audit from a saved draft. Does not execute experiments."""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from primitives import atomic_json, read_json
from reproduce_agent import Reproduction


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paper", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume-plan", type=Path, required=True,
                        help="Draft JSON to load into planning.state.json when the run is new")
    parser.add_argument("--runtime", required=True)
    parser.add_argument("--backend", choices=("auto", "bwrap", "docker"), default="auto")
    parser.add_argument("--allow-root", type=Path, action="append", required=True)
    parser.add_argument("--asset", action="append", default=[])
    parser.add_argument("--figure", type=Path, action="append", default=[])
    parser.add_argument("--seconds", type=int, required=True)
    parser.add_argument("--tokens", type=int, required=True)
    parser.add_argument("--turns", type=int, default=24)
    parser.add_argument("--context-bytes", type=int, default=96_000)
    parser.add_argument("--legacy-identifiers", action="store_true",
                        help="Reload a locked plan whose metric and check names predate the short-identifier rule")
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("--resume-attempt", type=int, default=4,
                        help="planning.state.json attempt counter before the next loop increment")
    args = parser.parse_args()
    if min(args.seconds, args.tokens, args.turns, args.context_bytes, args.resume_attempt) <= 0:
        parser.error("Budgets, turn count, and resume attempt must be positive")
    required = ("KIMI_BASE_URL", "KIMI_API_KEY", "KIMI_MODEL",
                "DEEPSEEK_BASE_URL", "DEEPSEEK_API_KEY", "DEEPSEEK_MODEL")
    missing = [name for name in required if not os.environ.get(name, "").strip()]
    if missing:
        parser.error("Missing environment variables: " + ", ".join(missing))

    run = Reproduction(args)
    locked = run.root / "plan.locked.json"
    state_path = run.root / "planning.state.json"
    if not locked.exists() and not state_path.exists():
        atomic_json(state_path, {
            "plan": read_json(args.resume_plan),
            "feedback": None,
            "attempt": args.resume_attempt,
        })
        print(f"Seeded {state_path} from {args.resume_plan}", flush=True)
    plan, preflight = run.plan_and_audit()
    print(
        f"LOCKED {locked} claims={len(plan.get('claims', []))} "
        f"blocking_preflight={preflight.get('blocking_issues')}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

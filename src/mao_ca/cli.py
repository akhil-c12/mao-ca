"""CLI entry point for mao-ca."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import anthropic

from mao_ca.memory import MistakeMemory
from mao_ca.orchestrator import DEFAULT_MAX_RETRIES, solve
from mao_ca.runtime import DEFAULT_BUDGET_USD, Runtime
from mao_ca.sandbox import Sandbox


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Sandboxed multi-agent coding system")
    parser.add_argument("task")
    parser.add_argument("--workspace", type=Path, default=Path("workspace"))
    parser.add_argument("--yes", action="store_true", help="unattended: approve everything, answer no questions")
    parser.add_argument(
        "--mode",
        choices=["pipeline", "free"],
        default="pipeline",
        help="pipeline: enforced worker->verifier->judge loop (default); free: original LLM orchestrator",
    )
    parser.add_argument("--max-retries", type=int, default=DEFAULT_MAX_RETRIES)
    parser.add_argument("--budget-usd", type=float, default=DEFAULT_BUDGET_USD)
    parser.add_argument("--test-cmd", default=None, help="optional explicit test command for verifier")
    parser.add_argument("--memory-path", type=Path, default=Path("runs/memory.jsonl"))
    parser.add_argument("--no-memory", action="store_true", help="disable mistake memory retrieval and persistence")
    parser.add_argument("--no-judge", action="store_true", help="skip the read-only judge stage")
    options = parser.parse_args()

    trace = Path("runs") / f"{time.strftime('%Y%m%d-%H%M%S')}.jsonl"
    memory = None if options.no_memory else MistakeMemory(options.memory_path)
    with Sandbox(options.workspace) as sandbox:
        runtime = Runtime(
            anthropic.Anthropic(),
            sandbox,
            human=None if options.yes else input,
            trace=trace,
            budget_usd=options.budget_usd,
        )
        if options.mode == "pipeline":
            report = solve(
                runtime,
                options.task,
                max_retries=options.max_retries,
                test_command=options.test_cmd,
                memory=memory,
                use_judge=not options.no_judge,
            ).final_report
        else:
            report = runtime.run("orchestrator", options.task)
        calls = runtime.gateway.calls
        runtime.log(
            "run",
            "usage",
            calls=len(calls),
            usd=round(runtime.gateway.spent, 4),
            **{kind: sum(call[kind] for call in calls) for kind in ("input_tokens", "output_tokens")},
        )
    print(f"\n{report}\n\nworkspace: {sandbox.workspace}\ntrace: {trace}")


if __name__ == "__main__":
    main()

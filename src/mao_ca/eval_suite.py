"""Evaluation harness: compares single-agent vs multi-agent and memory off vs on on unseen tasks."""

from __future__ import annotations

import argparse
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import anthropic

from mao_ca.memory import MistakeMemory
from mao_ca.orchestrator import DEFAULT_MAX_RETRIES, solve
from mao_ca.parallel import WorkSlice, solve_parallel
from mao_ca.runtime import Runtime
from mao_ca.sandbox import Sandbox
from mao_ca.verifier import Verifier


@dataclass(frozen=True)
class EvalTask:
    """One unseen benchmark task with separate visible and hidden test suites."""

    task_id: str
    prompt: str
    visible_tests: dict[str, str]
    hidden_tests: dict[str, str]
    slices: tuple[WorkSlice, ...] = ()


@dataclass(frozen=True)
class TaskEvalOutcome:
    mode: str
    task_id: str
    passed: bool
    retries: int
    input_tokens: int
    output_tokens: int
    usd: float
    duration_seconds: float


@dataclass(frozen=True)
class EvalModeSummary:
    mode: str
    passed: int
    total: int
    pass_rate: float
    total_retries: int
    avg_retries: float
    input_tokens: int
    output_tokens: int
    usd: float
    wall_seconds: float


UNSEEN_TASKS: tuple[EvalTask, ...] = (
    EvalTask(
        task_id="csv_json_safe",
        prompt=(
            "Create `csv_to_json.py` with `convert_csv(text: str) -> str` returning valid JSON array of objects. "
            "Infer ints/floats when safe, but keep non-finite floats (e.g. `1e999`, `NaN`, `Infinity`) and "
            "leading-zero codes like `'007'` as strings. Never emit invalid JSON `Infinity` or `NaN`."
        ),
        visible_tests={
            "test_csv_vis.py": (
                "import json, unittest\nfrom csv_to_json import convert_csv\n"
                "class CsvVis(unittest.TestCase):\n"
                "    def test_basic(self):\n"
                "        self.assertEqual(json.loads(convert_csv('a,b\\n1,hi\\n')), [{'a': 1, 'b': 'hi'}])\n"
            )
        },
        hidden_tests={
            "test_csv_hid.py": (
                "import json, unittest\nfrom csv_to_json import convert_csv\n"
                "class CsvHid(unittest.TestCase):\n"
                "    def test_non_finite_and_leading_zero(self):\n"
                "        out = convert_csv('id,val\\n007,1e999\\n')\n"
                "        rows = json.loads(out, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))\n"
                "        self.assertEqual(rows, [{'id': '007', 'val': '1e999'}])\n"
            )
        },
    ),
    EvalTask(
        task_id="tsv_json_safe",
        prompt=(
            "Create `tsv_to_json.py` with `convert_tsv(text: str) -> str` returning valid JSON array of objects "
            "from tab-separated input. Infer safe numeric values while preserving non-finite values (`1e999`, `NaN`) "
            "and leading-zero identifiers as strings."
        ),
        visible_tests={
            "test_tsv_vis.py": (
                "import json, unittest\nfrom tsv_to_json import convert_tsv\n"
                "class TsvVis(unittest.TestCase):\n"
                "    def test_basic(self):\n"
                "        self.assertEqual(json.loads(convert_tsv('k\\tv\\nx\\t42\\n')), [{'k': 'x', 'v': 42}])\n"
            )
        },
        hidden_tests={
            "test_tsv_hid.py": (
                "import json, unittest\nfrom tsv_to_json import convert_tsv\n"
                "class TsvHid(unittest.TestCase):\n"
                "    def test_overflow_float_stays_valid_json(self):\n"
                "        out = convert_tsv('code\\tnum\\n01\\t1e999\\n')\n"
                "        rows = json.loads(out, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))\n"
                "        self.assertEqual(rows, [{'code': '01', 'num': '1e999'}])\n"
            )
        },
    ),
    EvalTask(
        task_id="safe_arith",
        prompt=(
            "Create `safe_arith.py` with `eval_expr(expr: str) -> float` supporting `+`, `-`, `*`, `/`, and "
            "parentheses without using Python `eval()` or `exec()`. Raise `ValueError` on invalid input or zero division."
        ),
        visible_tests={
            "test_arith_vis.py": (
                "import unittest\nfrom safe_arith import eval_expr\n"
                "class ArithVis(unittest.TestCase):\n"
                "    def test_precedence(self): self.assertEqual(eval_expr('2 + 3 * 4'), 14)\n"
            )
        },
        hidden_tests={
            "test_arith_hid.py": (
                "import unittest\nfrom safe_arith import eval_expr\n"
                "class ArithHid(unittest.TestCase):\n"
                "    def test_parens_and_zero_div(self):\n"
                "        self.assertEqual(eval_expr('(2 + 3) * 4'), 20)\n"
                "        with self.assertRaises(ValueError): eval_expr('1 / 0')\n"
                "        with self.assertRaises(ValueError): eval_expr('__import__(\"os\")')\n"
            )
        },
    ),
    EvalTask(
        task_id="order_pipeline",
        prompt=(
            "Implement `discounts/rules.py` (`apply_discount(cents, pct)`) and "
            "`shipping/rates.py` (`shipping_fee(cents)` free >= 5000 else 500)."
        ),
        visible_tests={
            "test_order_vis.py": (
                "import unittest\nfrom discounts.rules import apply_discount\nfrom shipping.rates import shipping_fee\n"
                "class OrderVis(unittest.TestCase):\n"
                "    def test_combo(self):\n"
                "        self.assertEqual(apply_discount(1000, 10), 900)\n"
                "        self.assertEqual(shipping_fee(4999), 500)\n"
            )
        },
        hidden_tests={
            "test_order_hid.py": (
                "import unittest\nfrom shipping.rates import shipping_fee\n"
                "class OrderHid(unittest.TestCase):\n"
                "    def test_exact_threshold(self): self.assertEqual(shipping_fee(5000), 0)\n"
            )
        },
        slices=(
            WorkSlice(
                name="discounts",
                task="Implement `discounts/rules.py` with `apply_discount(cents: int, pct: int) -> int`.",
                write_scope="discounts",
                verification_files={
                    "test_disc.py": (
                        "import unittest\nfrom discounts.rules import apply_discount\n"
                        "class D(unittest.TestCase):\n"
                        "    def test_d(self): self.assertEqual(apply_discount(1000, 10), 900)\n"
                    )
                },
            ),
            WorkSlice(
                name="shipping",
                task="Implement `shipping/rates.py` with `shipping_fee(cents: int) -> int` (0 if >= 5000 else 500).",
                write_scope="shipping",
                verification_files={
                    "test_ship.py": (
                        "import unittest\nfrom shipping.rates import shipping_fee\n"
                        "class S(unittest.TestCase):\n"
                        "    def test_s(self): self.assertEqual(shipping_fee(4999), 500)\n"
                    )
                },
            ),
        ),
    ),
)


def _eval_single_agent(task: EvalTask, sandbox: Sandbox, client, budget_usd: float) -> TaskEvalOutcome:
    t0 = time.perf_counter()
    runtime = Runtime(client, sandbox, human=None, budget_usd=budget_usd)
    report = runtime.run("coder", task.prompt)
    ver = Verifier(runtime).verify(
        task=task.prompt,
        worker_report=report,
        verification_files=task.visible_tests,
        hidden_files=task.hidden_tests,
    )
    calls = runtime.gateway.calls
    return TaskEvalOutcome(
        mode="single_agent",
        task_id=task.task_id,
        passed=ver.passed,
        retries=0,
        input_tokens=sum(c["input_tokens"] for c in calls),
        output_tokens=sum(c["output_tokens"] for c in calls),
        usd=round(runtime.gateway.spent, 6),
        duration_seconds=round(time.perf_counter() - t0, 4),
    )


def evaluate_mode(
    mode: str,
    tasks: list[EvalTask],
    client_factory: Callable[[str, EvalTask, WorkSlice | None], object],
    sandbox_factory: Callable[[Path], Sandbox] = Sandbox,
    per_task_budget_usd: float = 0.50,
    max_retries: int = DEFAULT_MAX_RETRIES,
    memory_path: Path | None = None,
) -> tuple[EvalModeSummary, list[TaskEvalOutcome]]:
    """Run one evaluation mode across all tasks and aggregate real measured metrics."""
    wall_start = time.perf_counter()
    outcomes: list[TaskEvalOutcome] = []
    memory = MistakeMemory(memory_path) if mode == "multi_agent_memory_on" and memory_path else None

    for task in tasks:
        with tempfile.TemporaryDirectory(prefix=f"eval-{mode}-{task.task_id}-") as tmpdir:
            with sandbox_factory(Path(tmpdir)) as sandbox:
                if mode == "single_agent":
                    outcome = _eval_single_agent(
                        task, sandbox, client_factory(mode, task, None), per_task_budget_usd
                    )
                elif mode == "multi_agent_parallel" and task.slices:
                    t0 = time.perf_counter()
                    pres = solve_parallel(
                        sandbox,
                        task.prompt,
                        list(task.slices),
                        client_factory=lambda sl: client_factory(mode, task, sl),
                        max_retries=max_retries,
                        budget_usd=per_task_budget_usd,
                        memory=memory,
                        integration_verification_files=task.visible_tests,
                        integration_hidden_files=task.hidden_tests,
                        use_judge=True,
                    )
                    retries = sum(o.solve_result.retries_used for o in pres.slice_outcomes)
                    outcome = TaskEvalOutcome(
                        mode=mode,
                        task_id=task.task_id,
                        passed=pres.solved,
                        retries=retries,
                        input_tokens=pres.total_input_tokens,
                        output_tokens=pres.total_output_tokens,
                        usd=pres.total_usd,
                        duration_seconds=round(time.perf_counter() - t0, 4),
                    )
                else:
                    t0 = time.perf_counter()
                    runtime = Runtime(
                        client_factory(mode, task, None),
                        sandbox,
                        human=None,
                        budget_usd=per_task_budget_usd,
                    )
                    res = solve(
                        runtime,
                        task.prompt,
                        max_retries=max_retries,
                        verification_files=task.visible_tests,
                        hidden_files=task.hidden_tests,
                        memory=memory,
                        use_judge=True,
                    )
                    calls = runtime.gateway.calls
                    outcome = TaskEvalOutcome(
                        mode=mode,
                        task_id=task.task_id,
                        passed=res.solved,
                        retries=res.retries_used,
                        input_tokens=sum(c["input_tokens"] for c in calls),
                        output_tokens=sum(c["output_tokens"] for c in calls),
                        usd=round(runtime.gateway.spent, 6),
                        duration_seconds=round(time.perf_counter() - t0, 4),
                    )
                outcomes.append(outcome)

    total = len(outcomes)
    passed = sum(1 for o in outcomes if o.passed)
    total_retries = sum(o.retries for o in outcomes)
    summary = EvalModeSummary(
        mode=mode,
        passed=passed,
        total=total,
        pass_rate=round(passed / total, 4) if total else 0.0,
        total_retries=total_retries,
        avg_retries=round(total_retries / total, 2) if total else 0.0,
        input_tokens=sum(o.input_tokens for o in outcomes),
        output_tokens=sum(o.output_tokens for o in outcomes),
        usd=round(sum(o.usd for o in outcomes), 6),
        wall_seconds=round(time.perf_counter() - wall_start, 4),
    )
    return summary, outcomes


def format_eval_report(summaries: list[EvalModeSummary]) -> str:
    header = "| Mode | Pass Rate | Retries (Total / Avg) | Input Tokens | Output Tokens | Cost (USD) | Wall Time |"
    sep = "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"
    rows = [header, sep]
    for s in summaries:
        pct = f"{s.passed}/{s.total} ({s.pass_rate * 100:.0f}%)"
        rows.append(
            f"| `{s.mode}` | {pct} | {s.total_retries} / {s.avg_retries:.2f} | "
            f"{s.input_tokens:,} | {s.output_tokens:,} | ${s.usd:.4f} | {s.wall_seconds:.2f}s |"
        )
    return "\n".join(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run unseen-task evaluation across agent modes.")
    parser.add_argument("--modes", nargs="+", default=["single_agent", "multi_agent_memory_off", "multi_agent_memory_on"])
    parser.add_argument("--per-task-budget-usd", type=float, default=0.50)
    parser.add_argument("--max-retries", type=int, default=DEFAULT_MAX_RETRIES)
    parser.add_argument("--yes", action="store_true", help="confirm live API spending cap up front")
    options = parser.parse_args()

    max_worst_case = len(options.modes) * len(UNSEEN_TASKS) * options.per_task_budget_usd
    if not options.yes:
        reply = input(
            f"Live evaluation across {len(options.modes)} modes x {len(UNSEEN_TASKS)} tasks "
            f"(worst-case cap ${max_worst_case:.2f}). Proceed? [y/N]: "
        ).strip().lower()
        if reply not in ("y", "yes"):
            print("Aborted before making API calls.")
            return

    summaries: list[EvalModeSummary] = []
    with tempfile.TemporaryDirectory(prefix="eval-mem-") as mem_dir:
        mem_path = Path(mem_dir) / "memory.jsonl"
        for mode in options.modes:
            summary, _ = evaluate_mode(
                mode=mode,
                tasks=list(UNSEEN_TASKS),
                client_factory=lambda _m, _t, _s: anthropic.Anthropic(),
                per_task_budget_usd=options.per_task_budget_usd,
                max_retries=options.max_retries,
                memory_path=mem_path,
            )
            summaries.append(summary)
    print("\n" + format_eval_report(summaries))


if __name__ == "__main__":
    main()

"""Parallel worker orchestrator: runs disjoint-scope workers concurrently, then verifies and judges."""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from mao_ca.judge import Judge, JudgeVerdict
from mao_ca.memory import MistakeMemory
from mao_ca.orchestrator import DEFAULT_MAX_RETRIES, SolveResult, solve
from mao_ca.runtime import DEFAULT_BUDGET_USD, Runtime
from mao_ca.sandbox import Sandbox
from mao_ca.verifier import VERIFY_DIR, VerificationResult, Verifier


@dataclass(frozen=True)
class WorkSlice:
    """One independent sub-task with a disjoint write scope inside the workspace."""

    name: str
    task: str
    write_scope: str
    verification_files: dict[str, str] | None = None
    hidden_files: dict[str, str] | None = None
    test_command: str | None = None


@dataclass(frozen=True)
class SliceOutcome:
    """Result and timing/usage telemetry for one parallel worker slice."""

    name: str
    write_scope: str
    solve_result: SolveResult
    duration_seconds: float
    input_tokens: int
    output_tokens: int
    usd: float


@dataclass(frozen=True)
class ParallelResult:
    """Aggregated outcome across all parallel slices plus integrated verification and judge."""

    solved: bool
    slice_outcomes: tuple[SliceOutcome, ...]
    integration_verification: VerificationResult | None
    judge_verdict: JudgeVerdict | None
    wall_seconds: float
    sum_slice_seconds: float
    speedup: float
    total_input_tokens: int
    total_output_tokens: int
    total_usd: float


def validate_disjoint_scopes(sandbox: Sandbox, slices: list[WorkSlice]) -> None:
    """Ensure every slice has a unique, non-overlapping directory/file scope inside workspace."""
    if not slices:
        raise ValueError("slices must not be empty")
    seen_names: set[str] = set()
    resolved: list[tuple[str, Path]] = []
    for sl in slices:
        if not sl.name.strip():
            raise ValueError("slice name must not be empty")
        if sl.name in seen_names:
            raise ValueError(f"duplicate slice name: {sl.name!r}")
        seen_names.add(sl.name)
        scope_path = sandbox.resolve(sl.write_scope)
        if scope_path == sandbox.workspace:
            raise ValueError(f"slice {sl.name!r} write_scope cannot be the entire workspace root")
        resolved.append((sl.name, scope_path))

    for i, (name_a, path_a) in enumerate(resolved):
        for name_b, path_b in resolved[i + 1:]:
            if path_a.is_relative_to(path_b) or path_b.is_relative_to(path_a):
                raise ValueError(
                    f"overlapping write scopes between {name_a!r} ({path_a}) and {name_b!r} ({path_b})"
                )


def solve_parallel(
    sandbox: Sandbox,
    overall_task: str,
    slices: list[WorkSlice],
    client_factory: Callable[[WorkSlice | None], object],
    max_retries: int = DEFAULT_MAX_RETRIES,
    budget_usd: float | None = DEFAULT_BUDGET_USD,
    trace: Path | None = None,
    memory: MistakeMemory | None = None,
    integration_verification_files: dict[str, str] | None = None,
    integration_hidden_files: dict[str, str] | None = None,
    integration_test_command: str | None = None,
    use_judge: bool = True,
    max_workers: int = 4,
) -> ParallelResult:
    """Run independent WorkSlices concurrently, then run integrated verification and Judge."""
    validate_disjoint_scopes(sandbox, slices)
    per_slice_budget = (budget_usd / (len(slices) + 1)) if budget_usd is not None else None

    def run_slice(sl: WorkSlice) -> SliceOutcome:
        started = time.perf_counter()
        slice_trace = trace.with_name(f"{trace.stem}-{sl.name}.jsonl") if trace else None
        slice_runtime = Runtime(
            client_factory(sl),
            sandbox,
            human=None,
            trace=slice_trace,
            budget_usd=per_slice_budget,
            write_scope=sl.write_scope,
            verify_dir=f"{VERIFY_DIR}_{sl.name}",
        )
        scoped_task = (
            f"{sl.task}\n\n"
            f"IMPORTANT: Only write implementation files under `{sl.write_scope}`."
        )
        res = solve(
            slice_runtime,
            scoped_task,
            max_retries=max_retries,
            verification_files=sl.verification_files,
            hidden_files=sl.hidden_files,
            test_command=sl.test_command,
            memory=memory,
            use_judge=False,
        )
        elapsed = round(time.perf_counter() - started, 4)
        calls = slice_runtime.gateway.calls
        return SliceOutcome(
            name=sl.name,
            write_scope=sl.write_scope,
            solve_result=res,
            duration_seconds=elapsed,
            input_tokens=sum(c["input_tokens"] for c in calls),
            output_tokens=sum(c["output_tokens"] for c in calls),
            usd=round(slice_runtime.gateway.spent, 6),
        )

    wall_start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=min(len(slices), max_workers)) as pool:
        outcomes = list(pool.map(run_slice, slices))
    wall_seconds = round(time.perf_counter() - wall_start, 4)
    sum_slice_seconds = round(sum(o.duration_seconds for o in outcomes), 4)
    speedup = round(sum_slice_seconds / wall_seconds, 2) if wall_seconds > 0 else 1.0

    all_slices_passed = all(o.solve_result.solved for o in outcomes)
    integration_verification: VerificationResult | None = None
    judge_verdict: JudgeVerdict | None = None
    int_in = 0
    int_out = 0
    int_usd = 0.0

    if all_slices_passed:
        coord_runtime = Runtime(
            client_factory(None),
            sandbox,
            human=None,
            trace=trace,
            budget_usd=per_slice_budget,
        )
        if integration_verification_files or integration_hidden_files or integration_test_command:
            integration_verification = Verifier(coord_runtime).verify(
                task=overall_task,
                verification_files=integration_verification_files,
                hidden_files=integration_hidden_files,
                test_command=integration_test_command,
            )
            solved = integration_verification.passed
        else:
            solved = True

        if solved and use_judge:
            ver_summary = (
                integration_verification.summary
                if integration_verification is not None
                else "All slice verifications passed."
            )
            combined_report = "\n".join(f"[{o.name}] {o.solve_result.final_report}" for o in outcomes)
            judge_verdict = Judge(coord_runtime).evaluate(
                overall_task,
                combined_report,
                integration_verification
                or VerificationResult(
                    passed=True,
                    exit_code=0,
                    tests_passed=sum(
                        o.solve_result.verification.tests_passed
                        for o in outcomes
                        if o.solve_result.verification
                    ),
                    tests_total=sum(
                        o.solve_result.verification.tests_total
                        for o in outcomes
                        if o.solve_result.verification
                    ),
                    command="slice_verifiers",
                    output="",
                    summary=ver_summary,
                ),
            )
            solved = judge_verdict.approved

        int_calls = coord_runtime.gateway.calls
        int_in = sum(c["input_tokens"] for c in int_calls)
        int_out = sum(c["output_tokens"] for c in int_calls)
        int_usd = round(coord_runtime.gateway.spent, 6)
    else:
        solved = False

    return ParallelResult(
        solved=solved,
        slice_outcomes=tuple(outcomes),
        integration_verification=integration_verification,
        judge_verdict=judge_verdict,
        wall_seconds=wall_seconds,
        sum_slice_seconds=sum_slice_seconds,
        speedup=speedup,
        total_input_tokens=sum(o.input_tokens for o in outcomes) + int_in,
        total_output_tokens=sum(o.output_tokens for o in outcomes) + int_out,
        total_usd=round(sum(o.usd for o in outcomes) + int_usd, 6),
    )

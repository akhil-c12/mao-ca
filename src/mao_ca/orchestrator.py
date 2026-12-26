"""Code-enforced orchestrator: worker -> verifier -> judge with max 3 retries and mistake memory."""

from __future__ import annotations

from dataclasses import dataclass

from mao_ca.judge import Judge, JudgeVerdict
from mao_ca.memory import Lesson, MistakeMemory, snapshot_workspace_files
from mao_ca.runtime import Runtime
from mao_ca.verifier import VerificationResult, Verifier

DEFAULT_MAX_RETRIES = 3


@dataclass(frozen=True)
class AttemptRecord:
    """One worker -> verifier -> (optional judge) cycle."""

    attempt: int
    worker_report: str
    verification: VerificationResult
    judge_verdict: JudgeVerdict | None = None


@dataclass(frozen=True)
class SolveResult:
    """Outcome of the code-enforced worker -> verifier -> judge retry loop."""

    solved: bool
    retries_used: int
    attempts: tuple[AttemptRecord, ...]
    final_report: str
    verification: VerificationResult | None = None
    judge_verdict: JudgeVerdict | None = None
    retrieved_lessons: tuple[Lesson, ...] = ()
    saved_lesson: Lesson | None = None


def solve(
    runtime: Runtime,
    task: str,
    max_retries: int = DEFAULT_MAX_RETRIES,
    verification_files: dict[str, str] | None = None,
    hidden_files: dict[str, str] | None = None,
    test_command: str | None = None,
    memory: MistakeMemory | None = None,
    use_judge: bool = True,
) -> SolveResult:
    """Run worker -> sandboxed verifier -> judge, looping on failure up to max_retries."""
    if max_retries < 0:
        raise ValueError("max_retries must be >= 0")

    verifier = Verifier(runtime, verify_dir=runtime.verify_dir)
    judge = Judge(runtime) if use_judge else None
    retrieved = tuple(memory.retrieve(task)) if memory is not None else ()
    lesson_block = MistakeMemory.format_lessons(list(retrieved))
    if retrieved:
        runtime.log("memory", "retrieved", count=len(retrieved), ids=[l.lesson_id for l in retrieved])

    attempts: list[AttemptRecord] = []
    failure_notes: list[str] = []
    first_failure_files: dict[str, str] | None = None
    last_verification: VerificationResult | None = None
    last_judge: JudgeVerdict | None = None
    last_feedback = ""

    def budget_exhausted() -> str | None:
        if runtime.calls_left <= 0:
            return "[stopped: the run's LLM call budget is spent]"
        if runtime.gateway.budget_usd is not None and runtime.gateway.spent >= runtime.gateway.budget_usd:
            return "[stopped: budget exceeded]"
        return None

    for attempt in range(max_retries + 1):
        runtime.log("orchestrator", "attempt_start", attempt=attempt, max_retries=max_retries)
        if attempt == 0:
            parts = [
                task,
                "Write clean code and self-tests, run them in the sandbox, and ensure correctness, "
                "edge cases, and end-to-end behavior.",
            ]
            if lesson_block:
                parts.append(lesson_block)
            worker_prompt = "\n\n".join(parts)
        else:
            worker_prompt = (
                f"Original task:\n{task}\n\n"
                f"Retry {attempt}/{max_retries}. Previous check failed:\n{last_feedback}\n\n"
                "Fix the root cause in the implementation without breaking passing behavior, "
                "re-run tests, and report what changed."
            )

        worker_report = runtime.run("coder", worker_prompt)
        if worker_report.startswith("[stopped: budget exceeded]") or worker_report.startswith(
            "[stopped: the run's LLM call budget is spent]"
        ):
            runtime.log("orchestrator", "solve_stopped", reason=worker_report, attempt=attempt)
            return SolveResult(
                solved=False,
                retries_used=attempt,
                attempts=tuple(attempts),
                final_report=worker_report,
                verification=last_verification,
                judge_verdict=last_judge,
                retrieved_lessons=retrieved,
            )

        verification = verifier.verify(
            task=task,
            worker_report=worker_report,
            verification_files=verification_files,
            hidden_files=hidden_files,
            test_command=test_command,
        )
        last_verification = verification

        judge_verdict: JudgeVerdict | None = None
        passed_all = verification.passed
        if passed_all and judge is not None:
            judge_verdict = judge.evaluate(task, worker_report, verification)
            last_judge = judge_verdict
            passed_all = judge_verdict.approved
            if not passed_all:
                last_feedback = judge_verdict.summary
        elif not verification.passed:
            last_feedback = verification.summary

        attempts.append(
            AttemptRecord(
                attempt=attempt,
                worker_report=worker_report,
                verification=verification,
                judge_verdict=judge_verdict,
            )
        )

        if passed_all:
            saved_lesson: Lesson | None = None
            if memory is not None and failure_notes:
                passing_files = snapshot_workspace_files(runtime.sandbox.workspace)
                saved_lesson = memory.record_verified_fix(
                    task=task,
                    failures=failure_notes,
                    passing_report=worker_report,
                    before_files=first_failure_files,
                    after_files=passing_files,
                )
                if saved_lesson:
                    runtime.log(
                        "memory",
                        "saved",
                        lesson_id=saved_lesson.lesson_id,
                        error_type=saved_lesson.error_type,
                    )
            runtime.log("orchestrator", "solve_done", solved=True, retries_used=attempt)
            judge_note = f"\nJudge: {judge_verdict.summary}" if judge_verdict else ""
            return SolveResult(
                solved=True,
                retries_used=attempt,
                attempts=tuple(attempts),
                final_report=f"{worker_report}\n\nVerification: {verification.summary}{judge_note}",
                verification=verification,
                judge_verdict=judge_verdict,
                retrieved_lessons=retrieved,
                saved_lesson=saved_lesson,
            )

        failure_notes.append(last_feedback)
        if first_failure_files is None:
            first_failure_files = snapshot_workspace_files(runtime.sandbox.workspace)

        if attempt < max_retries:
            stop_reason = budget_exhausted()
            if stop_reason:
                runtime.log("orchestrator", "solve_stopped", reason=stop_reason, attempt=attempt)
                return SolveResult(
                    solved=False,
                    retries_used=attempt,
                    attempts=tuple(attempts),
                    final_report=f"{stop_reason}\n\nLast check: {last_feedback}",
                    verification=verification,
                    judge_verdict=judge_verdict,
                    retrieved_lessons=retrieved,
                )

    runtime.log("orchestrator", "solve_done", solved=False, retries_used=max_retries)
    return SolveResult(
        solved=False,
        retries_used=max_retries,
        attempts=tuple(attempts),
        final_report=f"Failed after {max_retries} retries.\n\nLast check: {last_feedback}",
        verification=last_verification,
        judge_verdict=last_judge,
        retrieved_lessons=retrieved,
    )

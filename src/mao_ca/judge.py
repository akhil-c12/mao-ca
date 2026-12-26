"""Judge agent: reviews verified solutions for properties tests cannot easily check."""

from __future__ import annotations

import re
from dataclasses import dataclass

from mao_ca.verifier import VerificationResult

_VERDICT_RE = re.compile(r"^\s*VERDICT\s*:\s*(APPROVE|REJECT)\b", re.IGNORECASE | re.MULTILINE)


@dataclass(frozen=True)
class JudgeVerdict:
    """Structured outcome from the read-only Judge agent."""

    approved: bool
    reasons: tuple[str, ...]
    raw_report: str
    summary: str


def parse_judge_verdict(raw: str) -> JudgeVerdict:
    """Parse explicit VERDICT: APPROVE / REJECT from the Judge response (fail-closed)."""
    text = raw.strip()
    match = _VERDICT_RE.search(text)
    if not match:
        return JudgeVerdict(
            approved=False,
            reasons=("Judge response missing explicit VERDICT: APPROVE or VERDICT: REJECT.",),
            raw_report=text,
            summary="JUDGE REJECTED: missing explicit VERDICT.",
        )

    approved = match.group(1).upper() == "APPROVE"
    if approved:
        return JudgeVerdict(
            approved=True,
            reasons=(),
            raw_report=text,
            summary="JUDGE APPROVED.",
        )

    after = text[match.end():].strip()
    reasons: list[str] = []
    for line in after.splitlines():
        cleaned = re.sub(r"^(?:REASONS?\s*:|[-*•]|\d+[.)])\s*", "", line, flags=re.IGNORECASE).strip()
        if cleaned:
            reasons.append(cleaned)
    if not reasons:
        reasons = ["Judge rejected the implementation without detailed reasons."]

    summary = "JUDGE REJECTED:\n" + "\n".join(f"- {r}" for r in reasons)
    return JudgeVerdict(
        approved=False,
        reasons=tuple(reasons),
        raw_report=text,
        summary=summary,
    )


class Judge:
    """Read-only reviewer for hardcoding, requirement fidelity, security, and code quality."""

    def __init__(self, runtime):
        self.runtime = runtime

    def evaluate(
        self,
        task: str,
        worker_report: str,
        verification: VerificationResult,
    ) -> JudgeVerdict:
        prompt = (
            f"Original task:\n{task}\n\n"
            f"Worker report:\n{worker_report or '(none)'}\n\n"
            f"Verification status:\n{verification.summary}\n\n"
            "Inspect the implementation files in the workspace using `list_files` and `read_file` "
            "(do not read or rely on test files). Check for what tests cannot verify:\n"
            "1. Hardcoding, lookup-table shortcuts, or test-specific overfitting\n"
            "2. Missing task requirements, constraints, or generality\n"
            "3. Security flaws (eval/exec, shell injection, swallowed errors, path issues)\n\n"
            "Respond starting with `VERDICT: APPROVE` or `VERDICT: REJECT` followed by `REASONS:` bullet points."
        )
        raw = self.runtime.run("judge", prompt)
        if raw.startswith("[stopped:"):
            verdict = JudgeVerdict(
                approved=False,
                reasons=(raw,),
                raw_report=raw,
                summary=f"JUDGE STOPPED: {raw}",
            )
        else:
            verdict = parse_judge_verdict(raw)

        self.runtime.log(
            "judge",
            "verdict",
            approved=verdict.approved,
            reasons=list(verdict.reasons),
        )
        return verdict

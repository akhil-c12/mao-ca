"""mao-ca: Sandboxed multi-agent coding system."""

from mao_ca.eval_suite import UNSEEN_TASKS, evaluate_mode, format_eval_report
from mao_ca.judge import Judge, JudgeVerdict, parse_judge_verdict
from mao_ca.memory import Lesson, MistakeMemory
from mao_ca.orchestrator import AttemptRecord, SolveResult, solve
from mao_ca.parallel import ParallelResult, SliceOutcome, WorkSlice, solve_parallel, validate_disjoint_scopes
from mao_ca.runtime import AGENTS, TOOLS, Agent, Denied, Runtime, needs_approval
from mao_ca.sandbox import Sandbox
from mao_ca.verifier import VERIFY_DIR, VerificationResult, Verifier

__all__ = [
    "AGENTS",
    "Agent",
    "AttemptRecord",
    "Denied",
    "Judge",
    "JudgeVerdict",
    "Lesson",
    "MistakeMemory",
    "ParallelResult",
    "Runtime",
    "Sandbox",
    "SliceOutcome",
    "SolveResult",
    "TOOLS",
    "UNSEEN_TASKS",
    "VERIFY_DIR",
    "VerificationResult",
    "Verifier",
    "WorkSlice",
    "evaluate_mode",
    "format_eval_report",
    "needs_approval",
    "parse_judge_verdict",
    "solve",
    "solve_parallel",
    "validate_disjoint_scopes",
]

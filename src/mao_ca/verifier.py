"""Sandboxed verifier: runs visible and ephemeral hidden tests in isolation."""

from __future__ import annotations

import re
import shutil
import uuid
from dataclasses import dataclass
from pathlib import Path

VERIFY_DIR = "_verify_tests"
_EXIT_CODE_RE = re.compile(r"^exit code (-?\d+)(?:\s*\([^)]*\))?(?:\n|$)")


@dataclass(frozen=True)
class VerificationResult:
    """Structured outcome from running tests inside the sandbox."""

    passed: bool
    exit_code: int
    tests_passed: int
    tests_total: int
    command: str
    output: str
    summary: str


def parse_sandbox_output(raw: str) -> tuple[int, str]:
    """Extract (exit_code, output) from Sandbox.run's formatted string."""
    match = _EXIT_CODE_RE.match(raw)
    if not match:
        return 1, raw
    return int(match.group(1)), raw[match.end():]


def parse_test_counts(output: str) -> tuple[int, int]:
    """Parse unittest or pytest output into (passed, total)."""
    m_passed = re.search(r"(\d+)\s+passed", output)
    m_failed = re.search(r"(\d+)\s+failed", output)
    m_errors = re.search(r"(\d+)\s+errors?", output)
    if m_passed or m_failed:
        passed = int(m_passed.group(1)) if m_passed else 0
        failed = int(m_failed.group(1)) if m_failed else 0
        errors = int(m_errors.group(1)) if m_errors else 0
        return passed, passed + failed + errors

    m_ran = re.search(r"Ran\s+(\d+)\s+tests?", output)
    if m_ran:
        total = int(m_ran.group(1))
        if re.search(r"^OK\b", output, re.MULTILINE):
            return total, total
        m_fail = re.search(r"failures=(\d+)", output)
        m_err = re.search(r"errors=(\d+)", output)
        fails = int(m_fail.group(1)) if m_fail else 0
        errs = int(m_err.group(1)) if m_err else 0
        return max(0, total - fails - errs), total

    return 0, 0


def sanitize_hidden_failure(output: str, tests_passed: int, tests_total: int, exit_code: int) -> str:
    """Summarize hidden test failures without revealing hidden test paths, names, or expected values."""
    error_classes = re.findall(r"\b([A-Z][A-Za-z]+(?:Error|Exception))\b", output)
    err_note = ", ".join(dict.fromkeys(error_classes[-3:])) or "TestFailure"
    return (
        f"FAIL (hidden tests: {tests_passed}/{tests_total} passed, exit_code={exit_code}, "
        f"signals={err_note}). Hidden test details are withheld; generalize handling of edge cases "
        "and specification requirements."
    )


class Verifier:
    """Owns verification tests and executes visible and hidden suites inside Sandbox."""

    def __init__(self, runtime, verify_dir: str = VERIFY_DIR):
        self.runtime = runtime
        self.verify_dir = verify_dir
        self._snapshot: dict[str, str] = {}

    @property
    def verify_root(self) -> Path:
        return self.runtime.sandbox.resolve(self.verify_dir)

    def _ensure_package(self) -> None:
        root = self.verify_root
        root.mkdir(parents=True, exist_ok=True)
        init = root / "__init__.py"
        if not init.exists() or init.read_text(encoding="utf-8") != "":
            init.write_text("", encoding="utf-8")

    def _write_verify_files(self, files: dict[str, str]) -> None:
        self._ensure_package()
        root = self.verify_root
        expected = set(files) | {"__init__.py"}
        for existing in list(root.rglob("*.py")):
            if existing.is_file() and existing.resolve().is_relative_to(root):
                if existing.relative_to(root).as_posix() not in expected:
                    existing.unlink()
        for rel_path, content in files.items():
            target = (root / rel_path).resolve()
            if not target.is_relative_to(root) or not target.is_relative_to(self.runtime.sandbox.workspace):
                raise PermissionError(f"{rel_path!r} escapes {self.verify_dir}")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8", newline="\n")

    def _capture_snapshot(self) -> dict[str, str]:
        root = self.verify_root
        if not root.exists():
            return {}
        return {
            p.relative_to(root).as_posix(): p.read_text(encoding="utf-8")
            for p in sorted(root.rglob("*.py"))
            if p.is_file() and p.resolve().is_relative_to(root)
        }

    def _run_suite(self, cmd: str) -> tuple[bool, int, int, int, str]:
        raw = self.runtime.sandbox.run(cmd)
        exit_code, output = parse_sandbox_output(raw)
        tests_passed, tests_total = parse_test_counts(output)
        is_test_runner = ("unittest" in cmd) or ("pytest" in cmd)
        if is_test_runner:
            passed = exit_code == 0 and tests_total > 0 and tests_passed == tests_total
        else:
            passed = exit_code == 0 and (tests_total == 0 or tests_passed == tests_total)
        return passed, exit_code, tests_passed, tests_total, output

    def _run_hidden(self, hidden_files: dict[str, str]) -> tuple[bool, int, int, int, str]:
        hidden_dir = f"_hidden_verify_{uuid.uuid4().hex[:8]}"
        hidden_root = self.runtime.sandbox.resolve(hidden_dir)
        try:
            hidden_root.mkdir(parents=True, exist_ok=True)
            (hidden_root / "__init__.py").write_text("", encoding="utf-8")
            for rel_path, content in hidden_files.items():
                target = (hidden_root / rel_path).resolve()
                if not target.is_relative_to(hidden_root) or not target.is_relative_to(self.runtime.sandbox.workspace):
                    raise PermissionError(f"{rel_path!r} escapes {hidden_dir}")
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(content, encoding="utf-8", newline="\n")
            return self._run_suite(f"python -m unittest discover -s {hidden_dir} -t . -v")
        finally:
            shutil.rmtree(hidden_root, ignore_errors=True)

    def verify(
        self,
        task: str,
        worker_report: str = "",
        verification_files: dict[str, str] | None = None,
        hidden_files: dict[str, str] | None = None,
        test_command: str | None = None,
    ) -> VerificationResult:
        """Run visible and optional hidden test suites in Sandbox and return a structured verdict."""
        run_visible = (verification_files is not None) or (test_command is not None) or (hidden_files is None)
        passed = True
        exit_code = 0
        tests_passed = 0
        tests_total = 0
        cmd = test_command or f"python -m unittest discover -s {self.verify_dir} -t . -v"
        output = ""
        summary = ""

        if run_visible:
            if verification_files is not None:
                self._write_verify_files(verification_files)
            elif test_command is None:
                if not self._snapshot:
                    verifier_task = (
                        f"Task being solved:\n{task}\n\n"
                        f"Worker's latest report:\n{worker_report or '(none)'}\n\n"
                        f"Inspect the workspace, write comprehensive unittest tests using `write_test` "
                        f"(e.g. `test_verify.py`) covering correctness, edge cases, and end-to-end "
                        f"behavior, and run `python -m unittest discover -s {self.verify_dir} -t . -v`."
                    )
                    self.runtime.run("verifier", verifier_task)
                    self._ensure_package()
                    self._snapshot = self._capture_snapshot()
                else:
                    self._write_verify_files(self._snapshot)

            passed, exit_code, tests_passed, tests_total, output = self._run_suite(cmd)
            is_test_runner = ("unittest" in cmd) or ("pytest" in cmd)
            if not passed:
                if is_test_runner and tests_total == 0:
                    summary = f"FAIL: 0 tests were discovered/executed by `{cmd}` (exit_code={exit_code})."
                else:
                    tail = output[-1500:] if len(output) > 1500 else output
                    summary = (
                        f"FAIL (exit_code={exit_code}, {tests_passed}/{tests_total} tests passed) via `{cmd}`:\n"
                        f"{tail or '(no output)'}"
                    )

        if passed and hidden_files:
            h_passed, h_exit, h_ok, h_total, h_out = self._run_hidden(hidden_files)
            tests_passed += h_ok
            tests_total += h_total
            exit_code = h_exit
            if not h_passed:
                passed = False
                summary = sanitize_hidden_failure(h_out, h_ok, h_total, h_exit)
            elif not run_visible:
                cmd = "hidden_unittest"

        if passed:
            count_note = f"{tests_passed}/{tests_total} tests passed" if tests_total else "exit code 0"
            summary = f"PASS: {count_note} via `{cmd}`."

        result = VerificationResult(
            passed=passed,
            exit_code=exit_code,
            tests_passed=tests_passed,
            tests_total=tests_total,
            command=cmd,
            output=output,
            summary=summary,
        )
        self.runtime.log(
            "verifier",
            "result",
            passed=passed,
            exit_code=exit_code,
            tests_passed=tests_passed,
            tests_total=tests_total,
            command=cmd,
        )
        return result

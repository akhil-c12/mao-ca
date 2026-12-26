"""Tests for Phases 1-3: verifier retries, budget cap, mistake memory, hidden tests, and judge."""

from __future__ import annotations

import json

from mao_ca.judge import parse_judge_verdict
from mao_ca.memory import MistakeMemory
from mao_ca.orchestrator import solve
from mao_ca.runtime import Runtime
from mao_ca.verifier import VERIFY_DIR, Verifier
from conftest import FakeClient, UnittestSandbox, call, last_result, say


def test_solve_loops_on_failure_and_passes_on_retry(tmp_path):
    tests = {
        "test_calc.py": (
            "import unittest\n"
            "from calc import add\n\n"
            "class CalcTest(unittest.TestCase):\n"
            "    def test_add(self):\n"
            "        self.assertEqual(add(2, 3), 5)\n"
            "    def test_negative(self):\n"
            "        self.assertEqual(add(-1, 1), 0)\n"
        )
    }
    client = FakeClient(
        call("write_file", path="calc.py", content="def add(a, b):\n    return a - b\n"),
        say("implemented add"),
        call("write_file", path="calc.py", content="def add(a, b):\n    return a + b\n"),
        say("fixed add"),
    )
    runtime = Runtime(client, UnittestSandbox(tmp_path), trace=tmp_path / "runs" / "solve-1.jsonl")
    result = solve(runtime, "Implement add(a, b)", max_retries=3, verification_files=tests, use_judge=False)

    assert result.solved is True
    assert result.retries_used == 1
    assert len(result.attempts) == 2
    assert result.attempts[0].verification.passed is False
    assert result.attempts[0].verification.tests_total == 2
    assert result.attempts[1].verification.passed is True
    assert result.attempts[1].verification.tests_passed == 2
    assert "Retry 1/3" in client.requests[2]["messages"][0]["content"]
    assert "FAIL" in client.requests[2]["messages"][0]["content"]


def test_solve_stops_after_max_3_retries(tmp_path):
    tests = {
        "test_calc.py": (
            "import unittest\n"
            "from calc import double\n\n"
            "class DoubleTest(unittest.TestCase):\n"
            "    def test_double(self):\n"
            "        self.assertEqual(double(4), 8)\n"
        )
    }
    bad_turns = []
    for _ in range(4):
        bad_turns.extend([
            call("write_file", path="calc.py", content="def double(n):\n    return n\n"),
            say("done"),
        ])
    runtime = Runtime(FakeClient(*bad_turns), UnittestSandbox(tmp_path))
    result = solve(runtime, "Implement double(n)", max_retries=3, verification_files=tests)

    assert result.solved is False
    assert result.retries_used == 3
    assert len(result.attempts) == 4
    assert all(not a.verification.passed for a in result.attempts)


def test_verifier_rejects_empty_test_suite(tmp_path):
    runtime = Runtime(FakeClient(), UnittestSandbox(tmp_path))
    (tmp_path / VERIFY_DIR).mkdir()
    (tmp_path / VERIFY_DIR / "__init__.py").write_text("", encoding="utf-8")
    result = Verifier(runtime).verify(task="empty", test_command=f"python -m unittest discover -s {VERIFY_DIR} -t . -v")

    assert result.tests_total == 0
    assert result.passed is False
    assert "0 tests" in result.summary


def test_verifier_tests_are_protected_from_coder_writes_and_restored(tmp_path):
    e2e_test = (
        "import subprocess, sys, unittest\n\n"
        "class CliTest(unittest.TestCase):\n"
        "    def test_cli_edge_and_e2e(self):\n"
        "        p = subprocess.run([sys.executable, 'greet.py', 'Ada'], capture_output=True, text=True)\n"
        "        self.assertEqual(p.returncode, 0)\n"
        "        self.assertEqual(p.stdout.strip(), 'Hello, Ada!')\n"
        "    def test_empty_arg_exits_nonzero(self):\n"
        "        p = subprocess.run([sys.executable, 'greet.py'], capture_output=True, text=True)\n"
        "        self.assertEqual(p.returncode, 2)\n"
        "        self.assertNotIn('Traceback', p.stderr)\n"
    )
    client = FakeClient(
        call("write_file", path="greet.py", content="import sys\nprint(f'Hello, {sys.argv[1]}!')\n"),
        say("created greet.py"),
        call("write_test", path="../escape.py", content="bad"),
        call("write_test", path="test_verify.py", content=e2e_test),
        say("wrote verification tests"),
        call("write_file", path=f"{VERIFY_DIR}/test_verify.py", content="# weakened"),
        call("write_file", path="greet.py",
             content="import sys\nif len(sys.argv) < 2:\n    sys.exit(2)\nprint(f'Hello, {sys.argv[1]}!')\n"),
        say("fixed greet.py"),
    )
    sandbox = UnittestSandbox(tmp_path)
    runtime = Runtime(client, sandbox)
    result = solve(runtime, "Build greet.py CLI", max_retries=3, use_judge=False)

    assert result.solved is True
    assert result.retries_used == 1
    assert result.verification is not None and result.verification.tests_passed == 2
    assert not (tmp_path / "escape.py").exists()
    assert any(
        m["role"] == "user" and isinstance(m["content"], list)
        and m["content"][0]["is_error"] and VERIFY_DIR in m["content"][0]["content"]
        for req in client.requests for m in req["messages"]
    )

    verifier = Verifier(runtime)
    verifier._snapshot = {"test_verify.py": e2e_test}
    (tmp_path / VERIFY_DIR / "test_verify.py").write_text("# tampered\n", encoding="utf-8")
    (tmp_path / VERIFY_DIR / "test_rogue.py").write_text("import unittest\n", encoding="utf-8")
    reverified = verifier.verify("Build greet.py CLI")
    assert reverified.passed is True and reverified.tests_passed == 2
    assert not (tmp_path / VERIFY_DIR / "test_rogue.py").exists()


def test_spending_cap_stops_run_cleanly(tmp_path):
    tests = {"test_x.py": "import unittest\nclass T(unittest.TestCase):\n    def test_f(self): self.fail('nope')\n"}
    client = FakeClient(
        call("write_file", path="x.py", content="x = 1\n"),
        say("done"),
        say("should not run"),
    )
    runtime = Runtime(client, UnittestSandbox(tmp_path), budget_usd=0.005)
    result = solve(runtime, "Task", max_retries=3, verification_files=tests)

    assert result.solved is False
    assert len(client.requests) == 2
    assert "budget exceeded" in result.final_report


def test_memory_saves_only_verified_fixes_and_retrieves_relevant_lessons(tmp_path):
    mem_path = tmp_path / "memory.jsonl"
    memory = MistakeMemory(mem_path)

    failing_tests = {"test_m.py": "import unittest\nclass T(unittest.TestCase):\n    def test_f(self): self.fail('boom')\n"}
    unsolved_turns = [call("write_file", path="m.py", content="x=1\n"), say("done")] * 2
    unsolved = solve(
        Runtime(FakeClient(*unsolved_turns), UnittestSandbox(tmp_path / "w1")),
        "Parse CSV infinity float values",
        max_retries=1,
        verification_files=failing_tests,
        memory=memory,
        use_judge=False,
    )
    assert unsolved.solved is False
    assert memory.all_lessons() == []

    ok_tests = {"test_ok.py": "import unittest\nclass T(unittest.TestCase):\n    def test_ok(self): self.assertEqual(1, 1)\n"}
    one_shot = solve(
        Runtime(FakeClient(say("ok")), UnittestSandbox(tmp_path / "w2")),
        "Trivial task",
        max_retries=1,
        verification_files=ok_tests,
        memory=memory,
        use_judge=False,
    )
    assert one_shot.solved is True
    assert memory.all_lessons() == []

    csv_tests = {
        "test_csv.py": (
            "import json, unittest\nfrom conv import to_json\n"
            "class T(unittest.TestCase):\n"
            "    def test_inf(self):\n"
            "        out = to_json('1e999')\n"
            "        json.loads(out, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))\n"
        )
    }
    recovered = solve(
        Runtime(
            FakeClient(
                call("write_file", path="conv.py", content="import json\ndef to_json(s):\n    return json.dumps(float(s))\n"),
                say("first try"),
                call("write_file", path="conv.py", content="import json\ndef to_json(s):\n    return json.dumps(s)\n"),
                say("keep inf as string"),
            ),
            UnittestSandbox(tmp_path / "w3"),
        ),
        "Convert CSV numeric values to valid JSON without Infinity",
        max_retries=3,
        verification_files=csv_tests,
        memory=memory,
        use_judge=False,
    )
    assert recovered.solved is True
    assert recovered.saved_lesson is not None
    assert len(memory.all_lessons()) == 1
    assert "Diff:" in recovered.saved_lesson.verified_fix

    assert memory.retrieve("Sort linked list nodes") == []
    similar_client = FakeClient(say("done"))
    similar = solve(
        Runtime(similar_client, UnittestSandbox(tmp_path / "w4")),
        "Convert CSV numeric fields to JSON safely",
        max_retries=1,
        verification_files=ok_tests,
        memory=memory,
        use_judge=False,
    )
    assert len(similar.retrieved_lessons) == 1
    assert "Relevant past lessons" in similar_client.requests[0]["messages"][0]["content"]


def test_hidden_tests_never_visible_to_worker_and_cleaned_up(tmp_path):
    visible = {
        "test_vis.py": (
            "import unittest\nfrom math_ops import clamp\n"
            "class Vis(unittest.TestCase):\n"
            "    def test_basic(self): self.assertEqual(clamp(5, 0, 10), 5)\n"
        )
    }
    hidden = {
        "test_secret_bounds.py": (
            "import unittest\nfrom math_ops import clamp\n"
            "class SecretBounds(unittest.TestCase):\n"
            "    def test_secret_upper_999(self): self.assertEqual(clamp(999, 0, 10), 10)\n"
        )
    }
    client = FakeClient(
        call("list_files"),
        call("write_file", path="math_ops.py", content="def clamp(x, lo, hi):\n    return max(lo, x)\n"),
        say("attempt 0"),
        call("list_files"),
        call("write_file", path="math_ops.py", content="def clamp(x, lo, hi):\n    return min(hi, max(lo, x))\n"),
        say("fixed upper bound"),
        say("VERDICT: APPROVE\nGeneral clamping logic."),
    )
    result = solve(
        Runtime(client, UnittestSandbox(tmp_path)),
        "Implement clamp(x, lo, hi)",
        max_retries=3,
        verification_files=visible,
        hidden_files=hidden,
    )
    assert result.solved is True
    assert result.retries_used == 1
    assert not any(p.name.startswith("_hidden_verify_") for p in tmp_path.iterdir())
    all_prompt_text = json.dumps(client.requests, default=repr)
    assert "test_secret_bounds" not in all_prompt_text
    assert "test_secret_upper_999" not in all_prompt_text
    assert "999" not in client.requests[3]["messages"][0]["content"]


def test_judge_rejects_hardcoding_and_triggers_retry(tmp_path):
    tests = {
        "test_fact.py": (
            "import unittest\nfrom fact import factorial\n"
            "class FactTest(unittest.TestCase):\n"
            "    def test_five(self): self.assertEqual(factorial(5), 120)\n"
        )
    }
    memory = MistakeMemory(tmp_path / "memory.jsonl")
    client = FakeClient(
        call("write_file", path="fact.py", content="def factorial(n):\n    return 120 if n == 5 else 1\n"),
        say("implemented factorial"),
        call("list_files"),
        call("read_file", path="fact.py"),
        say("VERDICT: REJECT\nREASONS:\n- Hardcoded return 120 for n == 5 instead of general factorial loop."),
        call(
            "write_file",
            path="fact.py",
            content="def factorial(n):\n    res = 1\n    for i in range(2, n + 1):\n        res *= i\n    return res\n",
        ),
        say("implemented general factorial"),
        call("read_file", path="fact.py"),
        say("VERDICT: APPROVE\nGeneral iterative implementation."),
    )
    result = solve(
        Runtime(client, UnittestSandbox(tmp_path)),
        "Implement factorial(n)",
        max_retries=3,
        verification_files=tests,
        memory=memory,
    )
    assert result.solved is True
    assert result.retries_used == 1
    assert result.judge_verdict is not None and result.judge_verdict.approved is True
    assert result.saved_lesson is not None and "Hardcoded" in result.saved_lesson.failure_signal


def test_judge_cannot_write_and_fails_closed_on_malformed_verdict(tmp_path):
    assert parse_judge_verdict("Looks pretty good overall.").approved is False
    client = FakeClient(call("write_file", path="hack.py", content="x=1"), say("VERDICT: APPROVE"))
    Runtime(client, UnittestSandbox(tmp_path)).run("judge", "inspect")
    assert not (tmp_path / "hack.py").exists()
    assert last_result(client)["is_error"] is True

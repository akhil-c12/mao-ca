"""Tests for Phases 4-5: parallel disjoint-scope workers and unseen-task evaluation."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from mao_ca.eval_suite import UNSEEN_TASKS, evaluate_mode, format_eval_report
from mao_ca.parallel import WorkSlice, solve_parallel, validate_disjoint_scopes
from conftest import FakeClient, UnittestSandbox, call, say


def test_parallel_workers_reject_overlapping_scopes(tmp_path):
    sandbox = UnittestSandbox(tmp_path)
    with pytest.raises(ValueError, match="overlapping"):
        validate_disjoint_scopes(
            sandbox,
            [WorkSlice("a", "task a", "pkg"), WorkSlice("b", "task b", "pkg/sub")],
        )
    with pytest.raises(ValueError, match="workspace root"):
        validate_disjoint_scopes(sandbox, [WorkSlice("a", "task a", ".")])


def test_parallel_workers_enforce_scope_and_integrate_with_judge(tmp_path):
    slices = [
        WorkSlice(
            name="pricing",
            task="Implement pricing/calc.py apply_discount(total, pct)",
            write_scope="pricing",
            verification_files={
                "test_pricing.py": (
                    "import unittest\nfrom pricing.calc import apply_discount\n"
                    "class T(unittest.TestCase):\n"
                    "    def test_disc(self): self.assertEqual(apply_discount(100, 10), 90)\n"
                )
            },
        ),
        WorkSlice(
            name="inventory",
            task="Implement inventory/stock.py can_ship(qty, active)",
            write_scope="inventory",
            verification_files={
                "test_inv.py": (
                    "import unittest\nfrom inventory.stock import can_ship\n"
                    "class T(unittest.TestCase):\n"
                    "    def test_ship(self):\n"
                    "        self.assertTrue(can_ship(3, True))\n"
                    "        self.assertFalse(can_ship(3, False))\n"
                )
            },
        ),
    ]
    integration_tests = {
        "test_e2e.py": (
            "import unittest\nfrom pricing.calc import apply_discount\nfrom inventory.stock import can_ship\n"
            "class E2E(unittest.TestCase):\n"
            "    def test_order(self):\n"
            "        self.assertTrue(can_ship(2, True))\n"
            "        self.assertEqual(apply_discount(200, 25), 150)\n"
        )
    }

    clients = {
        "pricing": FakeClient(
            call("write_file", path="inventory/evil.py", content="bad"),
            call("write_file", path="pricing/calc.py", content="def apply_discount(t, p): return t\n"),
            say("initial pricing"),
            call("write_file", path="pricing/calc.py", content="def apply_discount(t, p): return t * (100 - p) // 100\n"),
            say("fixed pricing"),
        ),
        "inventory": FakeClient(
            call("write_file", path="inventory/stock.py", content="def can_ship(q, active): return q > 0 and active\n"),
            say("implemented inventory"),
        ),
        None: FakeClient(
            call("list_files"),
            say("VERDICT: APPROVE\nBoth independent modules and integration tests pass cleanly."),
        ),
    }

    res = solve_parallel(
        UnittestSandbox(tmp_path),
        "Build pricing and inventory modules",
        slices,
        client_factory=lambda sl: clients[sl.name if sl else None],
        integration_verification_files=integration_tests,
    )

    assert res.solved is True
    assert not (tmp_path / "inventory" / "evil.py").exists()
    assert res.integration_verification is not None and res.integration_verification.passed is True
    assert res.judge_verdict is not None and res.judge_verdict.approved is True
    assert res.total_input_tokens == 9000
    assert len(res.slice_outcomes) == 2
    assert {o.name: o.solve_result.retries_used for o in res.slice_outcomes} == {"pricing": 1, "inventory": 0}


def test_eval_suite_compares_modes_and_reports_metrics(tmp_path):
    csv_good = (
        "import csv, io, json\n"
        "def convert_csv(text):\n"
        "    rows = []\n"
        "    for r in csv.DictReader(io.StringIO(text)):\n"
        "        obj = {}\n"
        "        for k, v in r.items():\n"
        "            obj[k] = int(v) if (v.isdigit() and not (len(v) > 1 and v.startswith('0'))) else v\n"
        "        rows.append(obj)\n"
        "    return json.dumps(rows)\n"
    )
    csv_bad = (
        "import csv, io, json\n"
        "def convert_csv(text):\n"
        "    rows = []\n"
        "    for r in csv.DictReader(io.StringIO(text)):\n"
        "        obj = {}\n"
        "        for k, v in r.items():\n"
        "            try: obj[k] = int(v)\n"
        "            except ValueError:\n"
        "                try: obj[k] = float(v)\n"
        "                except ValueError: obj[k] = v\n"
        "        rows.append(obj)\n"
        "    return json.dumps(rows)\n"
    )
    tsv_good = (
        "import json\n"
        "def convert_tsv(text):\n"
        "    lines = [l.split('\\t') for l in text.strip().splitlines()]\n"
        "    hdr = lines[0]\n"
        "    rows = []\n"
        "    for row in lines[1:]:\n"
        "        obj = {}\n"
        "        for k, v in zip(hdr, row):\n"
        "            obj[k] = int(v) if (v.isdigit() and not (len(v) > 1 and v.startswith('0'))) else v\n"
        "        rows.append(obj)\n"
        "    return json.dumps(rows)\n"
    )
    tsv_bad = tsv_good.replace(
        "obj[k] = int(v) if (v.isdigit() and not (len(v) > 1 and v.startswith('0'))) else v",
        "try:\n                obj[k] = float(v) if '.' in v or 'e' in v.lower() else int(v)\n            except ValueError:\n                obj[k] = v",
    )
    arith_good = (
        "import ast, operator\n"
        "OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}\n"
        "def _ev(n):\n"
        "    if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)): return n.value\n"
        "    if isinstance(n, ast.BinOp) and type(n.op) in OPS:\n"
        "        r = _ev(n.right)\n"
        "        if isinstance(n.op, ast.Div) and r == 0: raise ValueError('zero div')\n"
        "        return OPS[type(n.op)](_ev(n.left), r)\n"
        "    raise ValueError('invalid')\n"
        "def eval_expr(expr):\n"
        "    try: return _ev(ast.parse(expr, mode='eval').body)\n"
        "    except SyntaxError as e: raise ValueError('bad') from e\n"
    )
    disc_good = "def apply_discount(cents, pct): return cents * (100 - pct) // 100\n"
    ship_good = "def shipping_fee(cents): return 0 if cents >= 5000 else 500\n"

    class LessonAwareClient:
        def __init__(self, mode: str, task_id: str, slice_name: str | None):
            self.mode = mode
            self.task_id = task_id
            self.slice_name = slice_name
            self.step = 0
            self.beta = SimpleNamespace(messages=self)

        def create(self, **request):
            system = request["system"]
            user0 = request["messages"][0]["content"]
            if "read-only code judge" in system:
                return say("VERDICT: APPROVE\nVerified general solution.")

            self.step += 1
            if self.task_id == "csv_json_safe":
                code = csv_bad if (self.step == 1 and "Retry" not in user0) else csv_good
                fname = "csv_to_json.py"
            elif self.task_id == "tsv_json_safe":
                has_lesson = "Relevant past lessons" in user0
                code = tsv_good if (has_lesson or "Retry" in user0) else tsv_bad
                fname = "tsv_to_json.py"
            elif self.task_id == "safe_arith":
                code, fname = arith_good, "safe_arith.py"
            else:
                if self.slice_name == "discounts":
                    code, fname = disc_good, "discounts/rules.py"
                elif self.slice_name == "shipping":
                    code, fname = ship_good, "shipping/rates.py"
                else:
                    if self.step == 1:
                        return call("write_file", path="discounts/rules.py", content=disc_good)
                    if self.step == 2:
                        return call("write_file", path="shipping/rates.py", content=ship_good)
                    return say("done order_pipeline")

            if self.step % 2 == 1:
                return call("write_file", path=fname, content=code)
            return say("implemented")

    mem_path = tmp_path / "eval_memory.jsonl"
    summaries = []
    for mode in ("single_agent", "multi_agent_memory_off", "multi_agent_memory_on", "multi_agent_parallel"):
        summary, _ = evaluate_mode(
            mode=mode,
            tasks=list(UNSEEN_TASKS),
            client_factory=lambda m, t, sl: LessonAwareClient(m, t.task_id, sl.name if sl else None),
            sandbox_factory=UnittestSandbox,
            memory_path=mem_path,
        )
        summaries.append(summary)

    by_mode = {s.mode: s for s in summaries}
    assert by_mode["single_agent"].passed == 2
    assert by_mode["multi_agent_memory_off"].passed == 4
    assert by_mode["multi_agent_memory_off"].total_retries == 2
    assert by_mode["multi_agent_memory_on"].passed == 4
    assert by_mode["multi_agent_memory_on"].total_retries == 1
    assert by_mode["multi_agent_memory_on"].usd < by_mode["multi_agent_memory_off"].usd
    assert by_mode["multi_agent_parallel"].passed == 4

    report = format_eval_report(summaries)
    assert "Pass Rate" in report and "multi_agent_memory_on" in report

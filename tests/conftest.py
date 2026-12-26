"""Shared deterministic test doubles for mao-ca."""

from __future__ import annotations

import itertools
import os
import subprocess
import sys
from types import SimpleNamespace

from mao_ca.sandbox import Sandbox

_IDS = itertools.count()
USAGE = SimpleNamespace(input_tokens=1000, output_tokens=100)


def say(text: str) -> SimpleNamespace:
    return SimpleNamespace(
        stop_reason="end_turn",
        usage=USAGE,
        model="claude-sonnet-5-5",
        content=[SimpleNamespace(type="text", text=text)],
    )


def call(name: str, **args) -> SimpleNamespace:
    block = SimpleNamespace(type="tool_use", id=f"toolu_{next(_IDS)}", name=name, input=args)
    return SimpleNamespace(
        stop_reason="tool_use",
        usage=USAGE,
        model="claude-sonnet-5-5",
        content=[block],
    )


class FakeClient:
    """Plays back scripted model turns and records every request."""

    def __init__(self, *turns):
        self.turns = iter(turns)
        self.requests = []
        self.beta = SimpleNamespace(messages=self)

    def create(self, **request):
        self.requests.append(request)
        return next(self.turns)


class FakeSandbox(Sandbox):
    """Stub sandbox that records commands without invoking Docker."""

    def __init__(self, workspace):
        super().__init__(workspace)
        self.commands = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return None

    def run(self, command: str, timeout: int = 60) -> str:
        self.commands.append(command)
        return "exit code 0\nok"


class UnittestSandbox(Sandbox):
    """Test-only Sandbox running python unittest commands locally without Docker."""

    def __init__(self, workspace):
        super().__init__(workspace)
        self.commands = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return None

    def run(self, command: str, timeout: int = 60) -> str:
        self.commands.append(command)
        parts = command.split()
        if parts and parts[0] in ("python", "python3"):
            parts[0] = sys.executable
        done = subprocess.run(
            parts,
            cwd=self.workspace,
            env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        output = (done.stdout + done.stderr).strip()
        return f"exit code {done.returncode}\n{output}"


def last_result(client: FakeClient) -> dict:
    """Return the newest tool_result in the last recorded request."""
    results = [
        m["content"]
        for m in client.requests[-1]["messages"]
        if m["role"] == "user" and isinstance(m["content"], list)
    ]
    return results[-1][0]

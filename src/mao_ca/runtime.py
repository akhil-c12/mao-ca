"""Bounded agent loop, tool registry, privilege checks, human gate, and spending cap."""

from __future__ import annotations

import json
import re
import shlex
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from model_gateway import BudgetExceeded, Gateway

from mao_ca.sandbox import Sandbox
from mao_ca.verifier import VERIFY_DIR

MAX_TURNS = 15
MAX_LLM_CALLS = 60
DEFAULT_BUDGET_USD = 0.50
AUTO_APPROVED = {"python", "python3", "ls", "cat", "head", "tail", "wc", "grep", "pwd"}
SHELL_SYNTAX = set(";&|<>`$(){}\n\\")
_TRACE_LOCK = threading.Lock()


def _tool(name: str, description: str, **properties: dict) -> dict:
    return {
        "name": name,
        "description": description,
        "strict": True,
        "input_schema": {
            "type": "object",
            "properties": properties,
            "required": list(properties),
            "additionalProperties": False,
        },
    }


def _text(description: str) -> dict:
    return {"type": "string", "description": description}


TOOLS = {
    "list_files": _tool("list_files", "List every file in the workspace. Call this to see what already exists."),
    "read_file": _tool("read_file", "Read a text file from the workspace.",
                       path=_text("Path relative to the workspace root")),
    "write_file": _tool("write_file", "Create or overwrite a text file in the workspace.",
                        path=_text("Path relative to the workspace root"), content=_text("Full file contents")),
    "write_test": _tool(
        "write_test",
        f"Create or overwrite a verification test file inside {VERIFY_DIR}/.",
        path=_text(f"Path relative to {VERIFY_DIR}/ (e.g. 'test_verify.py')"),
        content=_text("Full test file contents"),
    ),
    "run_command": _tool(
        "run_command",
        "Run a shell command in the sandbox, with the workspace as the working directory. Returns the exit "
        "code and combined output. Commands other than plain python/ls/cat/grep calls wait for human approval.",
        command=_text("The command line to run"),
    ),
    "delegate": _tool(
        "delegate",
        "Hand a task to a specialist agent and get its final report back. The agent starts with no knowledge "
        "of this conversation, so the task must be self-contained. The human approves each delegation.",
        agent={"type": "string", "enum": ["coder", "reviewer"]},
        task=_text("What to do, which files are involved, and what counts as done"),
    ),
    "ask_human": _tool(
        "ask_human",
        "Ask the human a question. Use this only when the request is ambiguous in a way that changes what "
        "gets built; otherwise make a reasonable choice and say which one you made.",
        question=_text("The question, with the options you are choosing between"),
    ),
}

SANDBOX_FACTS = (
    "The workspace is a sandbox with Python 3.12, no network access and no package installs: "
    "use the standard library only, and unittest for tests."
)


@dataclass(frozen=True)
class Agent:
    name: str
    tools: tuple[str, ...]
    system: str


AGENTS = {
    agent.name: agent
    for agent in [
        Agent(
            "orchestrator",
            ("delegate", "ask_human", "list_files", "read_file"),
            f"""\
You lead a small software team working in a shared workspace. {SANDBOX_FACTS}

Break the user's request into steps and delegate them: `coder` writes and runs code, `reviewer` \
independently verifies it. Each delegated agent starts from a blank context, so write tasks that stand \
on their own. Have the reviewer check the coder's work before you finish, and if the reviewer reports \
defects, send the coder back with those specific findings. If the human rejects a delegation, their \
reason is the new requirement: revise the plan to fit it.

Finish with a short report: what was built, where it is, and how it was verified.""",
        ),
        Agent(
            "coder",
            ("list_files", "read_file", "write_file", "run_command"),
            f"""\
You are a software engineer. {SANDBOX_FACTS}

Write files, run them, and iterate until they work. Some commands wait for human approval; if one is \
denied, the reason tells you what to do differently, so adapt instead of retrying it.

Finish with a short report: the files you created, how you ran them, and the output showing they work.""",
        ),
        Agent(
            "reviewer",
            ("list_files", "read_file", "run_command"),
            f"""\
You are a code reviewer. You can read files and run commands, but you do not change the code. {SANDBOX_FACTS}

Verify the work described in your task: read the code, run it and its tests yourself, and try the edge \
cases the author may have missed. Report either APPROVED, or a list of specific defects, each with the \
command you ran and what it printed.""",
        ),
        Agent(
            "verifier",
            ("list_files", "read_file", "write_test", "run_command"),
            f"""\
You are an independent test verifier. You never modify implementation files; you only write and run \
authoritative verification tests inside {VERIFY_DIR}/. {SANDBOX_FACTS}

Inspect the implementation, write thorough unittest tests using `write_test` covering:
1. Core correctness against the specification
2. Boundary and malformed-input edge cases
3. End-to-end execution (CLI/subprocess or full workflow)

Run `python -m unittest discover -s {VERIFY_DIR} -t . -v` inside the sandbox and summarize the findings.""",
        ),
        Agent(
            "judge",
            ("list_files", "read_file"),
            """\
You are an independent read-only code judge. You check what automated tests cannot easily catch:
1. Hardcoding, lookup-table shortcuts, or overfitting to example inputs
2. Missing task requirements, constraints, or generality
3. Security flaws (eval/exec on untrusted data, shell=True, swallowed errors, path escapes)

Inspect the implementation files in the workspace. Start your response with either `VERDICT: APPROVE` \
or `VERDICT: REJECT` followed by `REASONS:` bullet points.""",
        ),
    ]
}


def needs_approval(tool: str, args: dict) -> bool:
    """Delegations are plan checkpoints; commands are checked unless obviously routine."""
    if tool == "delegate":
        return True
    if tool != "run_command":
        return False
    command = args["command"]
    if SHELL_SYNTAX & set(command):
        return True
    try:
        return shlex.split(command)[0] not in AUTO_APPROVED
    except (ValueError, IndexError):
        return True


class Denied(Exception):
    """Raised when a tool call violates agent privileges, write scope, or human approval."""


class Runtime:
    """Shared execution state for an agent run: sandbox, approval gate, budgets, and trace."""

    def __init__(
        self,
        client,
        sandbox: Sandbox,
        human: Callable[[str], str] | None = None,
        trace: Path | None = None,
        budget_usd: float | None = DEFAULT_BUDGET_USD,
        write_scope: str | None = None,
        verify_dir: str = VERIFY_DIR,
    ):
        self.sandbox, self.human, self.trace = sandbox, human, trace
        self.write_scope = write_scope
        self.verify_dir = verify_dir
        self.gateway = Gateway(
            client,
            key=trace.stem if trace else "default",
            budget_usd=budget_usd,
            ledger=trace.with_name("ledger.jsonl") if trace else None,
        )
        self.calls_left = MAX_LLM_CALLS

    def log(self, agent: str, event: str, **data) -> None:
        line = f"[{agent}] {event}: {json.dumps(data, ensure_ascii=False)[:300]}"
        with _TRACE_LOCK:
            print(line)
            if self.trace:
                self.trace.parent.mkdir(parents=True, exist_ok=True)
                with self.trace.open("a", encoding="utf-8") as f:
                    f.write(json.dumps({"t": round(time.time(), 3), "agent": agent, "event": event, **data}) + "\n")

    def run(self, agent_name: str, task: str) -> str:
        agent = AGENTS[agent_name]
        messages = [{"role": "user", "content": task}]
        for _ in range(MAX_TURNS):
            if self.calls_left <= 0:
                return "[stopped: the run's LLM call budget is spent]"
            self.calls_left -= 1
            try:
                response = self.gateway.create(
                    task=agent.name,
                    output_config={"effort": "medium"},
                    system=agent.system,
                    tools=[TOOLS[name] for name in agent.tools],
                    messages=messages,
                )
            except BudgetExceeded as error:
                self.log(
                    agent.name,
                    "budget_exceeded",
                    spent=round(self.gateway.spent, 6),
                    budget_usd=self.gateway.budget_usd,
                )
                return f"[stopped: budget exceeded] {error}"

            messages.append({"role": "assistant", "content": response.content})
            text = "".join(block.text for block in response.content if block.type == "text").strip()
            if response.stop_reason in ("refusal", "max_tokens"):
                return f"[stopped: {response.stop_reason}] {text}"
            calls = [block for block in response.content if block.type == "tool_use"]
            if not calls:
                self.log(agent.name, "done", report=text)
                return text
            messages.append({"role": "user", "content": [self.execute(agent, call) for call in calls]})
        return "[stopped: turn limit reached before the task was finished]"

    def execute(self, agent: Agent, call) -> dict:
        args = dict(call.input)
        self.log(agent.name, call.name, args=args)
        try:
            if call.name not in agent.tools:
                raise Denied(f"{agent.name} is not allowed to use {call.name}")
            if agent.name == "coder" and call.name == "write_file":
                target_path = self.sandbox.resolve(args["path"])
                rel_parts = target_path.relative_to(self.sandbox.workspace).parts
                if rel_parts and rel_parts[0].startswith(VERIFY_DIR):
                    raise Denied(f"{agent.name} cannot modify verification tests in {rel_parts[0]}")
                if self.write_scope is not None:
                    scope_root = self.sandbox.resolve(self.write_scope)
                    if not target_path.is_relative_to(scope_root):
                        raise Denied(f"{agent.name} write scope is restricted to {self.write_scope}")
            note = self.gate(agent, call.name, args)
            result, failed = note + self.dispatch(call.name, args), False
        except Denied as denied:
            result, failed = str(denied), True
        except Exception as error:
            result, failed = f"{type(error).__name__}: {error}", True
        self.log(agent.name, "result", tool=call.name, failed=failed, output=result[:500])
        return {"type": "tool_result", "tool_use_id": call.id, "content": result, "is_error": failed}

    def gate(self, agent: Agent, tool: str, args: dict) -> str:
        """Human-in-the-loop checkpoint: approve, reject with a reason, or rewrite a command."""
        if self.human is None or not needs_approval(tool, args):
            return ""
        reply = self.human(
            f"\n>>> WAITING FOR YOU: [{agent.name}] wants to {tool}: "
            f"{json.dumps(args, ensure_ascii=False)}\n"
            ">>> approve? [y]es / n <reason> / e <replacement command>: "
        ).strip()
        self.log(agent.name, "human", tool=tool, reply=reply)
        if reply.lower() in ("", "y", "yes"):
            return ""
        if reply.lower().startswith("e ") and tool == "run_command":
            args["command"] = reply[2:].strip()
            return f"(The human replaced your command with: {args['command']})\n"
        reason = re.sub(r"^no?\b\s*", "", reply, flags=re.IGNORECASE)
        raise Denied(f"The human rejected this action. Reason: {reason or 'none given'}")

    def dispatch(self, tool: str, args: dict) -> str:
        match tool:
            case "list_files":
                return self.sandbox.list_files()
            case "read_file":
                return self.sandbox.read_file(args["path"])
            case "write_file":
                return self.sandbox.write_file(args["path"], args["content"])
            case "write_test":
                verify_root = self.sandbox.resolve(self.verify_dir)
                target = (verify_root / args["path"]).resolve()
                if not target.is_relative_to(verify_root):
                    raise PermissionError(f"{args['path']!r} escapes {self.verify_dir}")
                rel = target.relative_to(self.sandbox.workspace).as_posix()
                return self.sandbox.write_file(rel, args["content"])
            case "run_command":
                return self.sandbox.run(args["command"])
            case "delegate":
                return self.run(args["agent"], args["task"])
            case "ask_human":
                if self.human is None:
                    return "No human is available in this run. Make a reasonable choice and state it."
                return self.human(f"\n>>> WAITING FOR YOU, a question: {args['question']}\n> ")
        raise ValueError(f"unknown tool {tool}")

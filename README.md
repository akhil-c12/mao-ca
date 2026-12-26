# `mao-ca` — Sandboxed Multi-Agent Coding System

A cleanly structured multi-agent coding system built around a bounded orchestrator, Docker sandbox isolation, authoritative visible + hidden test verification, verified-fix mistake memory, a read-only LLM judge, disjoint-scope parallel workers, and an unseen-task evaluation harness.

---

## System Architecture

```mermaid
flowchart TD
    U["User Task + Optional Visible/Hidden Tests"] --> O["Orchestrator (orchestrator.py / parallel.py)"]
    M[("MistakeMemory (memory.py)\nTF-IDF retrieval + verified-fix store")] <-->|"retrieve relevant lessons (score >= 0.22)"| O

    O -->|"Attempt 0..3\n(bounded max_retries=3)"| W["Worker Agent (runtime.py: coder)\nlist_files, read_file, write_file, run_command"]
    W -->|"Writes code in workspace\n(blocked from _verify_tests*)"| WS[("Workspace")]

    WS --> V["Verifier (verifier.py)\nRuns visible + ephemeral hidden tests"]
    V -->|"docker exec\n--network none, read-only root,\n512m RAM, 1 CPU, timeout KILL"| SB["Docker Sandbox (sandbox.py)"]
    SB -->|"exit_code + parsed test counts"| V

    V -->|"FAIL (redacts hidden tests)\nretries < 3"| O
    V -->|"PASS (tests_total > 0)"| J["Judge Agent (judge.py)\nRead-only: list_files, read_file\nChecks hardcoding, constraints, security"]

    J -->|"VERDICT: REJECT\nretries < 3"| O
    J -->|"VERDICT: APPROVE"| OUT["Verified Output + Trace + Ledger"]
    O -->|"If any prior attempt failed:\nsave (error_type, failure_signal, diff)"| M

    GW["model-gateway (Gateway)\nbudget_usd cap + ledger.jsonl"] -.->|"Guards every LLM call"| W
    GW -.->|"Guards every LLM call"| V
    GW -.->|"Guards every LLM call"| J
```

---

## End-to-End Task Lifecycle

```mermaid
sequenceDiagram
    autonumber
    participant Orch as Orchestrator (solve)
    participant Mem as MistakeMemory
    participant Coder as Worker (coder)
    participant Ver as Verifier + Sandbox
    participant Judge as Judge (read-only)

    Orch->>Mem: retrieve(task, top_k=3, min_score=0.22)
    Mem-->>Orch: relevant verified lessons (if any)
    Orch->>Coder: Attempt 0 (task + lessons)
    Coder->>Ver: Code written to workspace
    Ver->>Ver: Materialize _hidden_verify_<uuid> inside finally-cleaned dir
    Ver-->>Orch: FAIL (sanitized hidden failure summary; hidden dir deleted)
    Orch->>Orch: Buffer failure + workspace snapshot
    Orch->>Coder: Retry 1/3 (task + failure summary)
    Coder->>Ver: Fixed implementation
    Ver-->>Orch: PASS (visible + hidden tests green, tests_total > 0)
    Orch->>Judge: Inspect workspace for hardcoding / security / spec gaps
    Judge-->>Orch: VERDICT: APPROVE
    Orch->>Mem: record_verified_fix(task, failures, diff)
    Orch-->>Orch: Return SolveResult(solved=True, retries_used=1)
```

---

## Parallel Workers & Scope Containment

Parallelism is safe only when subtasks do not collide on shared files. `solve_parallel` validates disjoint `WorkSlice` scopes before launching concurrent workers:

```mermaid
flowchart LR
    P["solve_parallel()\nvalidate_disjoint_scopes()"] --> S1["Slice 1: pricing/\nwrite_scope='pricing'\n_verify_tests_pricing/"]
    P --> S2["Slice 2: inventory/\nwrite_scope='inventory'\n_verify_tests_inventory/"]

    S1 -->|"Retries <= 3\nvia ThreadPoolExecutor"| IV["Integrated Verifier\n(visible + hidden tests)"]
    S2 -->|"Retries <= 3\nvia ThreadPoolExecutor"| IV

    IV -->|"PASS"| J2["Read-only Judge\nacross full workspace"]
    J2 -->|"APPROVE"| RES["ParallelResult\nwall_seconds, speedup, tokens, USD"]
```

---

## Project Layout

```text
mao-ca/
├── pyproject.toml                       # Package config, scripts (mao-ca, mao-ca-eval), pytest config
├── README.md                            # System design, Mermaid diagrams, and usage
├── NOTES.md                             # Engineering log of bugs caught and fixed
├── src/mao_ca/
│   ├── __init__.py                      # Public package exports
│   ├── __main__.py                      # `python -m mao_ca` entry point
│   ├── cli.py                           # CLI flags (--mode, --max-retries, --budget-usd, --no-memory, --no-judge)
│   ├── runtime.py                       # Bounded loop, tool registry, human gate, scope/test guards, Gateway cap
│   ├── sandbox.py                       # Locked-down Docker container runner + symlink-safe path resolution
│   ├── orchestrator.py                  # Code-enforced worker -> verifier -> judge loop (max 3 retries)
│   ├── verifier.py                      # Visible + ephemeral hidden test execution, snapshot restore, 0-test guard
│   ├── memory.py                        # Save-on-verified-fix JSONL store + smoothed TF-IDF retrieval
│   ├── judge.py                         # Read-only LLM judge + fail-closed verdict parser
│   ├── parallel.py                      # Disjoint-scope parallel worker orchestrator + speedup telemetry
│   └── eval_suite.py                    # Unseen-task evaluation across single, memory-off/on, and parallel modes
└── tests/
    ├── conftest.py                      # Scripted FakeClient + local UnittestSandbox test doubles
    ├── test_runtime_and_sandbox.py      # Loop bounds, approval gate, path escape, privilege separation, Docker isolation
    ├── test_pipeline.py                 # Verifier retries, budget cap, mistake memory, hidden tests, judge
    └── test_parallel_and_eval.py        # Disjoint scope guards, concurrent workers, 4-mode eval suite
```

---

## Key Design Decisions & Trade-Offs

1. **Code-enforced state machine (`orchestrator.py`) vs. prompt-only orchestration:**
   Encoding `worker -> verifier -> judge` in Python guarantees that a run cannot exit green without passing tests and Judge approval, and caps retries strictly at `3` without spending extra orchestrator LLM turns. Free-form LLM delegation remains available via `--mode free`.
2. **Save-on-verified-fix Mistake Memory (`memory.py`):**
   Failures are buffered per run and persisted **only** if a later retry passes both `Verifier` and `Judge`. Retrieval uses smoothed TF-IDF cosine similarity (`log((N+1)/(df+1)) + 1`) with stopword removal and a `min_score=0.22` + shared-token gate so unrelated tasks inject zero lessons and add zero extra LLM calls.
3. **Hidden test isolation (`verifier.py`):**
   Hidden tests stay in memory while `coder` and `judge` run, materialize inside `_hidden_verify_<uuid>/` only during `Verifier._run_hidden()`, are deleted in `finally:`, and are redacted (`sanitize_hidden_failure()`) before feeding failure signals back to `coder`.
4. **Disjoint-scope parallelism (`parallel.py`):**
   `solve_parallel()` enforces `write_scope` on `write_file` and isolates `_verify_tests_<slice>/` directories. Because `run_command` executes in the shared container user context, `write_scope` prevents tool-level file collisions rather than arbitrary shell cross-writes.

---

## Setup & Running

Requires Python `>=3.11`, [uv](https://docs.astral.sh/uv/), Docker (for live container execution), and `ANTHROPIC_API_KEY` (only for live runs).

```bash
uv sync

# Run deterministic unit & integration tests (29 tests offline; Docker test runs when daemon is active)
.venv/bin/pytest -v

# Run the pipeline CLI (default: max 3 retries, $0.50 USD budget cap)
.venv/bin/mao-ca --yes --budget-usd 0.50 "Build a CSV to JSON CLI with edge-case handling"

# Run the unseen-task evaluation harness (prompts for confirmation before live API spend)
.venv/bin/mao-ca-eval --per-task-budget-usd 0.50
```

### Latest Observed Verification

Ran `.venv/bin/pytest -v`:
- **29 passed** across runtime guards, approval gates, 3-retry bound, empty-suite rejection, tamper restoration, spending cap, verified-only mistake memory, hidden test redaction/cleanup, read-only judge, parallel workers, and evaluation harness metrics.
- **1 skipped** (`test_real_sandbox_is_isolated`, skipped when the Docker daemon is not running).

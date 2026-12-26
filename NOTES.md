# Engineering Notes & Bug Log

## Architecture & Environment Observations
- **Python packaging & clean layout:** Organized the system into an installable `src/mao_ca/` package with modular tests under `tests/` (`test_runtime_and_sandbox.py`, `test_pipeline.py`, `test_parallel_and_eval.py`) and entry points `mao-ca` and `mao-ca-eval`.
- **Docker daemon requirement:** `Sandbox` runs generated code inside `docker run --network none --read-only --memory 512m --cpus 1 --pids-limit 128`. When `/var/run/docker.sock` is absent, `test_real_sandbox_is_isolated` skips while all 29 deterministic loop, security, memory, judge, parallel, and eval tests execute cleanly.

## Bugs Caught & Fixed
1. **Empty `unittest` discovery exiting `0`:** `python -m unittest discover ...` can exit `0` (`Ran 0 tests ... OK`) when no tests are discovered. `Verifier` requires `tests_total > 0` for `unittest`/`pytest` runs so missing tests cannot pass verification.
2. **Dot-prefixed `unittest` directory import error:** `.verify_tests` with `unittest discover -s .verify_tests -t .` raises `ImportError: Start directory is not importable` because leading-dot directories are not valid Python package identifiers, and `-t .` requires `__init__.py`. Renamed `VERIFY_DIR` to `_verify_tests` and added `_ensure_package()`.
3. **Worker tampering with verification tests:** Even with `coder` blocked from writing inside `_verify_tests*` via `write_file`, shell commands could alter test files. `Verifier._write_verify_files()` unlinks unauthorized `.py` files, resets `__init__.py`, and restores authoritative/snapshotted tests before every execution.
4. **Same-second equal-size `.pyc` cache bug:** Consecutive sub-second edits with identical byte lengths (`a - b` vs `a + b`) caused Python to reuse stale `__pycache__/*.pyc` unless `PYTHONDONTWRITEBYTECODE=1` was set. Real `Sandbox` already sets this env var; `UnittestSandbox` in `tests/conftest.py` sets it as well.
5. **Missing USD spending cap:** `Gateway` already supported `budget_usd`, but `Runtime` did not pass it. Added `DEFAULT_BUDGET_USD = 0.50` (`--budget-usd`) and graceful `BudgetExceeded` handling in `Runtime.run` and `solve()`.
6. **Single-document IDF collapse in `MistakeMemory`:** Standard `log(N / df)` evaluates to `0` when `N == 1`. Switched to smoothed IDF `log((N + 1) / (df + 1)) + 1.0` with a minimum shared-token gate (`>= 2` tokens for multi-word queries).
7. **Hidden test leakage & cleanup:** Materialized `hidden_files` only in an ephemeral `_hidden_verify_<uuid>/` directory during `Verifier._run_hidden()`, deleted unconditionally in `finally:`, and redacted paths/expected literals via `sanitize_hidden_failure()`.
8. **Parallel slice verification directory collision & trace interleaving:** Isolated per-slice test directories (`_verify_tests_<slice>`) and added `_TRACE_LOCK` around `Runtime.log`.

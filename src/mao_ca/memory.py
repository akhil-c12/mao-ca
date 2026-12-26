"""Mistake memory: records failures ONLY when a subsequent fix passes verification, and retrieves relevant lessons."""

from __future__ import annotations

import difflib
import json
import math
import re
import time
import uuid
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from threading import Lock

_STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "build", "by", "code", "create", "do",
    "each", "file", "files", "fix", "for", "from", "function", "implement", "in", "into",
    "is", "it", "module", "of", "on", "or", "output", "program", "python", "return",
    "run", "script", "should", "test", "tests", "that", "the", "this", "to", "use",
    "using", "with", "write",
})

_ERROR_RE = re.compile(r"\b([A-Z][A-Za-z]+(?:Error|Exception)|JudgeReject|TIMEOUT)\b")


def tokenize(text: str) -> list[str]:
    """Split text into normalized domain/code tokens (splitting snake_case and camelCase)."""
    expanded = re.sub(r"([a-z])([A-Z])", r"\1 \2", text)
    raw = re.findall(r"[a-zA-Z0-9]+", expanded.lower())
    return [tok for tok in raw if len(tok) >= 2 and tok not in _STOPWORDS]


def extract_error_type(failure_text: str) -> str:
    matches = _ERROR_RE.findall(failure_text)
    return matches[-1] if matches else "VerificationFailure"


def extract_failure_signal(failure_text: str, max_chars: int = 320) -> str:
    lines = [ln.strip() for ln in failure_text.splitlines() if ln.strip()]
    interesting = [
        ln for ln in lines
        if any(k in ln for k in ("Error", "Exception", "FAIL", "Assertion", "assert", "Judge", "0 tests"))
    ]
    chosen = " | ".join(interesting[-3:]) if interesting else " | ".join(lines[-3:])
    return chosen[:max_chars]


def summarize_diff(before: dict[str, str], after: dict[str, str], max_chars: int = 500) -> str:
    chunks: list[str] = []
    for path in sorted(set(before) | set(after)):
        old_lines = before.get(path, "").splitlines()
        new_lines = after.get(path, "").splitlines()
        if old_lines == new_lines:
            continue
        diff = list(difflib.unified_diff(old_lines, new_lines, fromfile=f"a/{path}", tofile=f"b/{path}", n=1, lineterm=""))
        if diff:
            chunks.append("\n".join(diff[2:]))
    joined = "\n".join(chunks)
    if len(joined) > max_chars:
        return joined[:max_chars] + "..."
    return joined


def snapshot_workspace_files(
    workspace: Path,
    ignored_prefixes: tuple[str, ...] = ("_verify_tests", "_hidden_verify", "__pycache__", ".git"),
) -> dict[str, str]:
    """Capture text source files in workspace for failure-to-fix diffing."""
    root = workspace.resolve()
    if not root.exists():
        return {}
    files: dict[str, str] = {}
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        resolved = path.resolve()
        if not resolved.is_relative_to(root):
            continue
        rel = path.relative_to(root).as_posix()
        if any(rel == p or rel.startswith(p + "/") or rel.startswith(p) for p in ignored_prefixes):
            continue
        if path.suffix not in (".py", ".txt", ".json", ".csv", ".md", ".sh", ""):
            continue
        if path.stat().st_size > 32_768:
            continue
        try:
            files[rel] = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
    return files


@dataclass(frozen=True)
class Lesson:
    """One verified mistake-to-fix lesson stored in persistent JSONL memory."""

    lesson_id: str
    created_at: str
    task_summary: str
    error_type: str
    failure_signal: str
    verified_fix: str
    keywords: tuple[str, ...]


class MistakeMemory:
    """Thread-safe JSONL store that persists ONLY verified fixes and retrieves by TF-IDF relevance."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self._lock = Lock()
        self._lessons: list[Lesson] = []
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            self._lessons = []
            return
        loaded: list[Lesson] = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            data = json.loads(line)
            data["keywords"] = tuple(data.get("keywords", ()))
            loaded.append(Lesson(**data))
        self._lessons = loaded

    def all_lessons(self) -> list[Lesson]:
        with self._lock:
            return list(self._lessons)

    def record_verified_fix(
        self,
        task: str,
        failures: list[str],
        passing_report: str,
        before_files: dict[str, str] | None = None,
        after_files: dict[str, str] | None = None,
    ) -> Lesson | None:
        """Persist a lesson ONLY when there was at least one failure that was subsequently fixed."""
        if not failures:
            return None
        combined_failures = "\n".join(failures)
        error_type = extract_error_type(combined_failures)
        failure_signal = extract_failure_signal(combined_failures)
        diff_text = summarize_diff(before_files or {}, after_files or {})
        fix_parts = [passing_report.strip()[:280]]
        if diff_text:
            fix_parts.append(f"Diff:\n{diff_text}")
        verified_fix = "\n".join(p for p in fix_parts if p)

        kw_tokens = list(dict.fromkeys(tokenize(f"{task} {error_type} {failure_signal}")))[:20]
        lesson = Lesson(
            lesson_id=uuid.uuid4().hex[:8],
            created_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            task_summary=task.strip()[:240],
            error_type=error_type,
            failure_signal=failure_signal,
            verified_fix=verified_fix,
            keywords=tuple(kw_tokens),
        )
        with self._lock:
            self._lessons.append(lesson)
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(asdict(lesson), ensure_ascii=False) + "\n")
        return lesson

    def retrieve(self, task: str, top_k: int = 3, min_score: float = 0.22) -> list[Lesson]:
        """Return up to top_k relevant lessons whose TF-IDF cosine similarity meets min_score."""
        query_tokens = tokenize(task)
        if not query_tokens:
            return []
        with self._lock:
            lessons = list(self._lessons)
        if not lessons:
            return []

        docs = [tokenize(f"{l.task_summary} {l.error_type} {' '.join(l.keywords)}") for l in lessons]
        n_docs = len(docs)
        df: Counter[str] = Counter()
        for doc in docs:
            df.update(set(doc))

        def tfidf(tokens: list[str]) -> dict[str, float]:
            tf = Counter(tokens)
            total = max(len(tokens), 1)
            return {
                tok: (count / total) * (math.log((n_docs + 1) / (df[tok] + 1)) + 1.0)
                for tok, count in tf.items()
            }

        q_vec = tfidf(query_tokens)
        q_norm = math.sqrt(sum(v * v for v in q_vec.values()))
        if q_norm == 0:
            return []

        q_set = set(query_tokens)
        min_shared = 1 if len(q_set) == 1 else 2
        scored: list[tuple[float, Lesson]] = []
        for lesson, doc_tokens in zip(lessons, docs):
            if len(q_set & set(doc_tokens)) < min_shared:
                continue
            d_vec = tfidf(doc_tokens)
            d_norm = math.sqrt(sum(v * v for v in d_vec.values()))
            if d_norm == 0:
                continue
            dot = sum(q_vec[t] * d_vec.get(t, 0.0) for t in q_vec)
            score = dot / (q_norm * d_norm)
            if score >= min_score:
                scored.append((score, lesson))

        scored.sort(key=lambda item: item[0], reverse=True)
        return [lesson for _, lesson in scored[:top_k]]

    @staticmethod
    def format_lessons(lessons: list[Lesson]) -> str:
        if not lessons:
            return ""
        lines = ["Relevant past lessons (verified fixes from prior tasks; apply only where relevant):"]
        for i, lesson in enumerate(lessons, 1):
            lines.append(
                f"{i}. [{lesson.error_type}] Task: {lesson.task_summary}\n"
                f"   Pitfall: {lesson.failure_signal}\n"
                f"   Verified fix: {lesson.verified_fix}"
            )
        return "\n".join(lines)

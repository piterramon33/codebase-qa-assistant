"""Measure the assistant on a set of questions with known answers.

Gold answers name files and symbols. Their line ranges are read from the checkout at
evaluation time, never stored, so the gold set cannot drift from the code.
"""

from __future__ import annotations

import json
import statistics
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from .chunking import chunk_file
from .models import Answer
from .pipeline import Assistant


@dataclass
class Question:
    id: str
    question: str
    type: str = "where"  # where | how | usage | changes
    gold_files: list[str] = field(default_factory=list)
    gold_symbols: list[str] = field(default_factory=list)
    must_include: list[str] = field(default_factory=list)


def load_questions(path: Path | str) -> list[Question]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return [Question(**item) for item in raw["questions"]]


def gold_spans(repo: Path, question: Question) -> tuple[list[tuple[str, int, int]], str]:
    """``(path, start, end)`` of every gold symbol, read from the files as they are now.

    Returns the spans and a problem description ("" when the gold answer is usable).
    """
    spans: list[tuple[str, int, int]] = []
    for path in question.gold_files:
        file_path = repo / path
        if not file_path.is_file():
            return [], f"gold file {path} does not exist"
    for symbol in question.gold_symbols:
        matches = []
        for path in question.gold_files:
            chunks = chunk_file(path, (repo / path).read_bytes(), "function")
            own = [c for c in chunks if c.symbol == symbol or c.symbol.endswith("." + symbol)]
            if own:
                matches.append((path, min(c.start_line for c in own), max(c.end_line for c in own)))
        if not matches:
            return [], f"gold symbol {symbol} not found in {', '.join(question.gold_files)}"
        spans += matches
    return spans, ""


def _score(question: Question, answer: Answer, spans, k: int) -> dict:
    direct = [hit for hit in answer.hits if not hit.relation][:k]
    gold_files = set(question.gold_files)
    row: dict = {
        "id": question.id,
        "type": question.type,
        "question": question.question,
        "routed": answer.kind,
        "answerer": answer.answerer,
        "route_ok": (answer.kind == "changes") == (question.type == "changes"),
        "retrieve_ms": round(answer.timings_ms["retrieve"], 1),
        "total_ms": round(answer.timings_ms["total"], 1),
    }
    if answer.kind == "changes":
        found = [path for path in answer.changed_files if path in gold_files]
        row["file_rank"] = 1 if found else 0
        row["top"] = answer.changed_files[:3]
    else:
        ranks = [i for i, hit in enumerate(direct, start=1) if hit.chunk.path in gold_files]
        row["file_rank"] = ranks[0] if ranks else 0
        row["top"] = [hit.chunk.ref for hit in direct[:3]]
        if spans:
            # Does a retrieved chunk hold the line where the gold definition starts, and all of it?
            row["def_hit"] = any(
                hit.chunk.path == path and hit.chunk.start_line <= start <= hit.chunk.end_line
                for hit in direct for path, start, _ in spans
            )  # fmt: skip
            row["whole_def"] = any(
                hit.chunk.path == path and hit.chunk.start_line <= start and end <= hit.chunk.end_line
                for hit in direct for path, start, end in spans
            )  # fmt: skip
    row["citations"] = len(answer.citations)
    row["valid"] = sum(c.valid for c in answer.citations)
    row["grounded"] = sum(c.grounded for c in answer.citations)
    row["gold_cited"] = any(c.path in gold_files for c in answer.citations)
    # Kept so that whoever judges correctness can read exactly what was answered.
    row["answer"] = answer.text
    row["unverified"] = [f"{c.ref} ({c.problem})" for c in answer.citations if not c.grounded]
    if question.must_include:
        lowered = answer.text.lower()
        row["keywords_ok"] = all(term.lower() in lowered for term in question.must_include)
    row["context_chars"] = sum(len(hit.chunk.text) for hit in answer.hits)
    return row


def _rate(rows: list[dict], key: str) -> float | None:
    values = [row[key] for row in rows if key in row]
    return round(sum(bool(v) for v in values) / len(values), 3) if values else None


def _percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    return round(ordered[min(len(ordered) - 1, int(fraction * len(ordered)))], 1) if ordered else 0.0


def run_eval(
    assistant: Assistant,
    questions: list[Question],
    k: int = 5,
    pause: float = 0.0,
    on_row: Callable[[dict], None] | None = None,
) -> dict:
    repo = assistant.index.repo
    rows: list[dict] = []
    invalid: dict[str, str] = {}
    for question in questions:
        spans, problem = gold_spans(repo, question)
        if problem:
            invalid[question.id] = problem
            continue
        if pause and rows:
            time.sleep(pause)
        answer = assistant.ask(question.question, k=max(k, 8))
        rows.append(_score(question, answer, spans, k))
        if on_row:
            on_row(rows[-1])

    code_rows = [row for row in rows if row["routed"] == "code"]
    citations = sum(row["citations"] for row in rows)
    summary = {
        "questions": len(questions),
        "scored": len(rows),
        "invalid_gold": invalid,
        "k": k,
        # What actually answered: an unreachable model falls back to the extractive answerer.
        "answerer": ", ".join(sorted({row["answerer"] for row in rows})),
        "embedder": assistant.index.embedder_name,
        "strategy": assistant.index.strategy,
        "file_hit_at_1": _rate([{"v": row["file_rank"] == 1} for row in rows], "v"),
        "file_hit_at_k": _rate([{"v": row["file_rank"] > 0} for row in rows], "v"),
        "file_mrr": round(statistics.fmean(1 / r["file_rank"] if r["file_rank"] else 0 for r in rows), 3)
        if rows else None,
        "definition_hit_at_k": _rate(code_rows, "def_hit"),
        "whole_definition_at_k": _rate(code_rows, "whole_def"),
        "routing_accuracy": _rate(rows, "route_ok"),
        "citations": citations,
        "reference_valid": round(sum(r["valid"] for r in rows) / citations, 3) if citations else None,
        "reference_grounded": round(sum(r["grounded"] for r in rows) / citations, 3) if citations else None,
        "answers_citing_gold_file": _rate(rows, "gold_cited"),
        "keyword_proxy": _rate(rows, "keywords_ok"),
        "retrieve_ms_p50": _percentile([row["retrieve_ms"] for row in rows], 0.5),
        "retrieve_ms_p95": _percentile([row["retrieve_ms"] for row in rows], 0.95),
        "total_ms_p50": _percentile([row["total_ms"] for row in rows], 0.5),
        "total_ms_p95": _percentile([row["total_ms"] for row in rows], 0.95),
        "mean_context_chars": round(statistics.fmean(row["context_chars"] for row in code_rows))
        if code_rows else None,
    }  # fmt: skip
    by_type: dict[str, dict] = {}
    for kind in sorted({row["type"] for row in rows}):
        subset = [row for row in rows if row["type"] == kind]
        by_type[kind] = {
            "n": len(subset),
            "file_hit_at_k": _rate([{"v": row["file_rank"] > 0} for row in subset], "v"),
        }
    return {"summary": summary, "by_type": by_type, "rows": rows}


_LABELS = [  # (summary key, label, shown as a percentage)
    ("file_hit_at_1", "Correct file at rank 1", True),
    ("file_hit_at_k", "Correct file in top k", True),
    ("file_mrr", "Correct file MRR", False),
    ("definition_hit_at_k", "Chunk with the gold definition in top k", True),
    ("whole_definition_at_k", "Whole gold definition in one chunk", True),
    ("routing_accuracy", "Question routed to the right path", True),
    ("reference_valid", "References that exist (file and lines)", True),
    ("reference_grounded", "References inside given evidence", True),
    ("answers_citing_gold_file", "Answers citing a gold file", True),
    ("keyword_proxy", "Answer keyword check (proxy)", True),
    ("retrieve_ms_p50", "Retrieval latency p50 (ms)", False),
    ("retrieve_ms_p95", "Retrieval latency p95 (ms)", False),
    ("total_ms_p50", "End-to-end latency p50 (ms)", False),
    ("total_ms_p95", "End-to-end latency p95 (ms)", False),
    ("mean_context_chars", "Mean context size (chars)", False),
    ("index_seconds", "Full index time (s)", False),
    ("chunks", "Chunks in index", False),
]


def format_report(results: dict[str, dict]) -> str:
    """Markdown table with one column per evaluated configuration."""
    names = list(results)
    lines = ["| Metric | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for key, label, percent in _LABELS:
        cells = []
        for name in names:
            value = results[name]["summary"].get(key)
            cells.append("n/a" if value is None else f"{value:.0%}" if percent else str(value))
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    first = results[names[0]]["summary"]
    lines += [
        "",
        f"{first['scored']} of {first['questions']} questions scored, k={first['k']}, "
        f"answerer={first['answerer']}, embedder={first['embedder']}.",
    ]
    for name in names:
        for question_id, problem in results[name]["summary"]["invalid_gold"].items():
            lines.append(f"Not scored ({name}): {question_id}: {problem}")
        misses = [row for row in results[name]["rows"] if not row["file_rank"]]
        if misses:
            lines.append(f"Misses ({name}): " + "; ".join(f"{row['id']} -> {row['top'][:1]}" for row in misses))
    return "\n".join(lines)

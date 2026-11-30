"""Question in, cited answer out."""

from __future__ import annotations

import time

from .answer import (
    Answerer,
    AnswerUnavailable,
    ExtractiveAnswerer,
    check_citations,
    default_answerer,
    evidence_from_changes,
    evidence_from_hits,
)
from .changes import collect_changes, is_change_question
from .indexer import CodeIndex
from .models import Answer
from .retrieval import Retriever


class Assistant:
    def __init__(self, index: CodeIndex, answerer: Answerer | None = None) -> None:
        self.index = index
        self.retriever = Retriever(index)
        self.answerer = answerer or default_answerer()

    def ask(self, question: str, k: int = 8, neighbours: bool = True) -> Answer:
        started = time.perf_counter()
        hits = []
        changed_files: list[str] = []
        note = ""
        if is_change_question(question) and self.index.is_git:
            kind = "changes"
            report = collect_changes(self.index.repo, self.index.store, question)
            evidence = evidence_from_changes(report)
            changed_files = report.changed_paths
            note = report.note
        else:
            kind = "code"
            hits = self.retriever.search(question, k=k)
            if neighbours:
                hits = hits + self.retriever.neighbours(hits)
            evidence = evidence_from_hits(hits)
            if is_change_question(question):
                note = "This folder is not a git repository, so history questions are answered from current code."
        retrieved = time.perf_counter()

        answerer = self.answerer
        try:
            text = answerer.answer(question, evidence, kind)
        except AnswerUnavailable as exc:
            answerer = ExtractiveAnswerer()
            text = answerer.answer(question, evidence, kind)
            note = f"Language model unavailable ({exc}); showing retrieved evidence instead. {note}".strip()
        if note:
            text = f"{text}\n\nNote: {note}"
        answered = time.perf_counter()

        citations = check_citations(text, evidence, self.index.store, self.index.repo if self.index.is_git else None)
        return Answer(
            question=question,
            text=text,
            kind=kind,
            answerer=answerer.name,
            hits=hits,
            citations=citations,
            changed_files=changed_files,
            timings_ms={
                "retrieve": (retrieved - started) * 1000,
                "answer": (answered - retrieved) * 1000,
                "total": (time.perf_counter() - started) * 1000,
            },
        )

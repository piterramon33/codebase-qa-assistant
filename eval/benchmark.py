"""Latency and re-index time, measured fairly.

One process, one warm embedding model, both chunking strategies answering the same
questions in alternating order, then an incremental update after a real commit.

    python eval/benchmark.py <eval repository> <empty directory for the indexes>

The repository is modified (one commit is added), so point it at a throwaway copy
built by ``make_eval_repo.py``.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from codeqa.answer import ExtractiveAnswerer
from codeqa.embeddings import load_embedder
from codeqa.evaluate import load_questions
from codeqa.indexer import CodeIndex
from codeqa.pipeline import Assistant

ROUNDS = 5
QUESTIONS = Path(__file__).with_name("questions.json")
NEW_FUNCTION = "\n\ndef vocabulary_size(index):\n    return len(index.postings)\n"


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(fraction * len(ordered)))]


def main() -> int:
    if len(sys.argv) != 3:
        print(__doc__)
        return 2
    repo, home = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
    questions = load_questions(QUESTIONS)
    embedder = load_embedder(None)
    assistants: dict[str, Assistant] = {}
    for strategy in ("function", "fixed"):
        index = CodeIndex(repo, embedder=embedder, strategy=strategy, index_dir=home / strategy)
        report = index.update(full=True)
        print(f"full index [{strategy}]: {report.seconds:.1f}s, {report.total_chunks} chunks")
        assistants[strategy] = Assistant(index, ExtractiveAnswerer())
    for assistant in assistants.values():
        assistant.ask("warm up the embedding model")

    times: dict[tuple[str, str], list[float]] = {}
    for round_number in range(ROUNDS):
        for question in questions:
            order = list(assistants) if round_number % 2 == 0 else list(assistants)[::-1]
            for strategy in order:
                answer = assistants[strategy].ask(question.question)
                times.setdefault((strategy, answer.kind), []).append(answer.timings_ms["total"])
    for (strategy, kind), values in sorted(times.items()):
        print(
            f"latency [{strategy}, {kind} questions, n={len(values)}]: "
            f"p50 {percentile(values, 0.5):.0f} ms, p95 {percentile(values, 0.95):.0f} ms"
        )

    index = assistants["function"].index
    report = index.update()
    print(f"update with nothing changed: {report.seconds:.2f}s ({report.mode})")
    target = repo / "src/codeqa/bm25.py"
    target.write_bytes(target.read_bytes() + NEW_FUNCTION.encode())
    identity = ["-c", "user.name=bench", "-c", "user.email=bench@example.invalid", "-c", "commit.gpgsign=false"]
    subprocess.run(["git", "-C", str(repo), *identity, "commit", "-q", "-am", "Add vocabulary_size"], check=True)
    report = index.update()
    print(f"update after a one-function commit: {report.seconds:.2f}s")
    print("  " + report.summary())
    for assistant in assistants.values():
        assistant.index.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

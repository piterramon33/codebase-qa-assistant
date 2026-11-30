"""Build the repository the 30 evaluation questions are asked about.

It is this project's own source, committed in the order it was built: six commits,
one per layer, with fixed dates so "what changed" questions have a stable answer.
The ``eval`` folder is left out, because a question file inside the repository would
match its own questions.

    python eval/make_eval_repo.py <empty target directory>
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
README_STUB = "# codeqa\n\nWork in progress.\n"

# (commit message, files that first appear or change in that commit)
STAGES: list[tuple[str, list[str]]] = [
    (
        "Project skeleton",
        ["pyproject.toml", ".gitignore", "README.md", "src/codeqa/__init__.py"],
    ),
    (
        "Parse and chunk code by function and class",
        [
            "src/codeqa/models.py",
            "src/codeqa/languages.py",
            "src/codeqa/chunking.py",
            "tests/conftest.py",
            "tests/test_chunking.py",
        ],
    ),
    (
        "Index chunks with git metadata, BM25 and embeddings",
        [
            "src/codeqa/gitmeta.py",
            "src/codeqa/bm25.py",
            "src/codeqa/embeddings.py",
            "src/codeqa/store.py",
            "src/codeqa/vectors.py",
            "src/codeqa/indexer.py",
            "tests/test_indexer.py",
        ],
    ),
    (
        "Hybrid retrieval with imports and callers",
        ["src/codeqa/retrieval.py", "tests/test_retrieval.py"],
    ),
    (
        "Answers with checked references and what-changed questions",
        [
            "src/codeqa/changes.py",
            "src/codeqa/answer.py",
            "src/codeqa/pipeline.py",
            "tests/test_answer.py",
        ],
    ),
    (
        "CLI, evaluation harness and documentation",
        ["src/codeqa/cli.py", "src/codeqa/evaluate.py", "README.md"],
    ),
]


def git(target: Path, *args: str, day: int = 0) -> None:
    stamp = f"2026-11-{20 + day:02d}T12:00:00+00:00"
    env = {**os.environ, "GIT_AUTHOR_DATE": stamp, "GIT_COMMITTER_DATE": stamp}
    identity = ["-c", "user.name=codeqa eval", "-c", "user.email=eval@example.invalid"]
    options = ["-c", "core.autocrlf=false", "-c", "commit.gpgsign=false"]
    subprocess.run(["git", "-C", str(target), *identity, *options, *args], check=True, env=env)


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    target = Path(sys.argv[1]).resolve()
    if target.exists() and any(target.iterdir()):
        print(f"{target} is not empty; choose a new directory.")
        return 2
    target.mkdir(parents=True, exist_ok=True)
    git(target, "init", "-q", "-b", "main")
    for day, (message, files) in enumerate(STAGES):
        for name in files:
            destination = target / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            if name == "README.md" and day == 0:
                destination.write_text(README_STUB, encoding="utf-8", newline="\n")
            else:
                shutil.copyfile(PROJECT / name, destination)
        git(target, "add", "-A", day=day)
        git(target, "commit", "-q", "-m", message, day=day)
    print(f"Built {target} with {len(STAGES)} commits.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

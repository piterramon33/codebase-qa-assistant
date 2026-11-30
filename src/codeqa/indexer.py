"""Build and update the index for one repository.

A full index reads every file. An update re-reads only files that git reports as
changed since the indexed commit, plus files with uncommitted edits, and re-embeds
only the chunks whose content is new.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from . import gitmeta
from .bm25 import document_tokens
from .chunking import CHUNKER_VERSION, DEFAULT_OPTIONS, ChunkOptions, chunk_file, skip_reason, split_lines
from .embeddings import Embedder
from .languages import language_for
from .models import Chunk
from .store import Store
from .vectors import VectorIndex

STORE_FILE = "codeqa.sqlite"
VECTOR_DIR = "codeqa-vectors"

_IGNORED_DIRS = {
    ".git", "node_modules", ".venv", "venv", "__pycache__", "dist", "build", "target",
    ".pytest_cache", ".mypy_cache", ".ruff_cache", ".idea", ".vscode", ".codeqa",
}  # fmt: skip


@dataclass
class IndexReport:
    mode: str  # "full", "incremental" or "up-to-date"
    reason: str
    head: str
    files_checked: int = 0
    files_indexed: int = 0
    files_removed: int = 0
    chunks_embedded: int = 0
    chunks_removed: int = 0
    total_files: int = 0
    total_chunks: int = 0
    skipped: int = 0
    seconds: float = 0.0

    def summary(self) -> str:
        if self.mode == "up-to-date":
            return f"Index is up to date ({self.total_chunks} chunks, {self.total_files} files)."
        return (
            f"{self.mode.capitalize()} index ({self.reason}): checked {self.files_checked} files, "
            f"re-indexed {self.files_indexed}, removed {self.files_removed}; "
            f"embedded {self.chunks_embedded} chunks, dropped {self.chunks_removed}. "
            f"Now {self.total_chunks} chunks from {self.total_files} files "
            f"({self.skipped} skipped) in {self.seconds:.1f}s."
        )


def default_index_dir(repo: Path, strategy: str) -> Path:
    """Indexes live outside the repository so they never show up in ``git status``."""
    home = Path(os.environ.get("CODEQA_HOME") or Path.home() / ".codeqa")
    digest = hashlib.sha1(str(repo.resolve()).lower().encode("utf-8")).hexdigest()[:8]
    return home / "indexes" / f"{repo.name}-{digest}" / strategy


def embedding_text(chunk: Chunk) -> str:
    """What gets embedded: the code plus a line saying where it lives and what it is."""
    label = f"{chunk.symbol} ({chunk.kind})" if chunk.symbol else chunk.kind
    return f"{chunk.path} :: {label}\n{chunk.text}"


class CodeIndex:
    """An open index: SQLite store, optional vector index, and the embedder that feeds it."""

    def __init__(
        self,
        repo: Path | str,
        *,
        embedder: Embedder | None = None,
        strategy: str = "function",
        index_dir: Path | str | None = None,
        options: ChunkOptions = DEFAULT_OPTIONS,
    ) -> None:
        self.repo = Path(repo).resolve()
        root = gitmeta.repo_root(self.repo)
        self.is_git = root is not None and root.resolve() == self.repo
        self.embedder = embedder
        self.strategy = strategy
        self.options = options
        self.index_dir = Path(index_dir) if index_dir else default_index_dir(self.repo, strategy)
        self.store: Store
        self.vectors: VectorIndex | None = None
        self._open()

    # --- lifecycle ---

    def _open(self) -> None:
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.store = Store(self.index_dir / STORE_FILE)
        if self.embedder is not None:
            self.vectors = VectorIndex(self.index_dir / VECTOR_DIR, self.embedder.dim)

    def _wipe(self) -> None:
        """Delete the index, and only the index: ``--index-dir`` may hold other files."""
        for suffix in ("", "-journal", "-wal", "-shm"):
            (self.index_dir / (STORE_FILE + suffix)).unlink(missing_ok=True)
        shutil.rmtree(self.index_dir / VECTOR_DIR, ignore_errors=True)

    def close(self) -> None:
        self.store.close()
        if self.vectors is not None:
            self.vectors.close()
            self.vectors = None

    def __enter__(self) -> "CodeIndex":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    @property
    def embedder_name(self) -> str:
        return self.embedder.name if self.embedder is not None else "none"

    # --- indexing ---

    def _full_reason(self, head: str) -> str:
        """Why an incremental update is not possible, or "" when it is."""
        store = self.store
        if not store.get_meta("chunker_version"):
            return "no existing index"
        if store.get_meta("chunker_version") != CHUNKER_VERSION:
            return "chunker changed"
        if store.get_meta("strategy") != self.strategy:
            return "chunking strategy changed"
        if store.get_meta("embedder") != self.embedder_name:
            return f"embedder changed from {store.get_meta('embedder')} to {self.embedder_name}"
        indexed = store.get_meta("indexed_sha")
        if self.is_git and indexed and not gitmeta.commit_exists(self.repo, indexed):
            return "indexed commit no longer exists"
        return ""

    def _list_files(self) -> list[str]:
        if self.is_git:
            return gitmeta.list_files(self.repo)
        found = []
        for directory, names, files in os.walk(self.repo):
            names[:] = [name for name in names if name not in _IGNORED_DIRS]
            for name in files:
                found.append(Path(directory, name).relative_to(self.repo).as_posix())
        return sorted(found)

    def update(self, full: bool = False) -> IndexReport:
        started = time.perf_counter()
        head = gitmeta.head_sha(self.repo) if self.is_git else ""
        reason = "requested" if full else self._full_reason(head)
        if reason:
            self.close()
            self._wipe()
            self._open()
        store = self.store
        current = set(self._list_files())
        dirty = gitmeta.dirty_paths(self.repo) if self.is_git else set()
        indexed_sha = store.get_meta("indexed_sha")

        if reason or not self.is_git or not indexed_sha:
            candidates = current | store.known_paths()
        else:
            candidates = dirty | store.dirty_files()
            if indexed_sha != head:
                candidates |= gitmeta.changed_paths(self.repo, indexed_sha, head)
        report = IndexReport(
            mode="full" if reason else "incremental",
            reason=reason or "changed files only",
            head=head,
            files_checked=len(candidates),
        )

        hashes = store.file_hashes()
        skipped_before = store.skipped()
        known_ids = store.chunk_ids()
        to_embed: list[Chunk] = []
        removed_ids: list[str] = []
        touched: list[str] = []
        for path in sorted(candidates):
            file_path = self.repo / path
            if path not in current or not file_path.is_file():
                if path in hashes or path in skipped_before:
                    removed_ids += store.delete_file(path)
                    report.files_removed += 1
                continue
            if file_path.is_symlink():  # it could point outside the repository
                removed_ids += store.set_skipped(path, "symbolic link")
                continue
            try:
                data = file_path.read_bytes()
            except OSError as exc:
                removed_ids += store.set_skipped(path, f"unreadable: {exc.strerror or exc}")
                continue
            why_skip = skip_reason(path, data, self.options)
            if why_skip:
                if skipped_before.get(path) != why_skip:
                    removed_ids += store.set_skipped(path, why_skip)
                continue
            touched.append(path)
            content_hash = hashlib.sha1(data).hexdigest()
            if hashes.get(path) == content_hash:
                continue  # same content; only its commit metadata may have moved
            chunks = chunk_file(path, data, self.strategy, self.options)
            tokens = [document_tokens(chunk.text, chunk.symbol, chunk.path) for chunk in chunks]
            removed_ids += store.replace_file(
                path, content_hash, language_for(path) or "text", len(split_lines(data)),
                path in dirty, chunks, tokens,
            )  # fmt: skip
            to_embed += [chunk for chunk in chunks if chunk.id not in known_ids]
            report.files_indexed += 1

        if self.vectors is not None and self.embedder is not None:
            # Batches are padded to their longest text, so group chunks of similar length.
            to_embed.sort(key=lambda chunk: len(chunk.text))
            for offset in range(0, len(to_embed), 32):
                batch = to_embed[offset : offset + 32]
                vectors = self.embedder.embed_passages([embedding_text(chunk) for chunk in batch])
                self.vectors.upsert(
                    [(chunk.id, chunk.path, vector) for chunk, vector in zip(batch, vectors, strict=True)]
                )
            # Old vectors go last: if embedding fails, the store rolls back and still has them.
            self.vectors.delete(removed_ids)
        report.chunks_embedded = len(to_embed) if self.vectors is not None else 0
        report.chunks_removed = len(removed_ids)

        if self.is_git and touched:
            store.set_dirty({path: path in dirty for path in touched})
            everything = bool(reason) or not indexed_sha
            store.set_commits(gitmeta.last_commits(self.repo, None if everything else touched))

        store.set_meta("chunker_version", CHUNKER_VERSION)
        store.set_meta("strategy", self.strategy)
        store.set_meta("embedder", self.embedder_name)
        store.set_meta("indexed_sha", head)
        store.set_meta("repo", str(self.repo))
        store.set_meta("indexed_at", datetime.now(timezone.utc).isoformat(timespec="seconds"))
        store.commit()

        stats = store.stats()
        report.total_files = stats["files"]
        report.total_chunks = stats["chunks"]
        report.skipped = stats["skipped"]
        report.seconds = time.perf_counter() - started
        if not reason and not (report.files_indexed or report.files_removed or removed_ids):
            report.mode = "up-to-date"
        return report

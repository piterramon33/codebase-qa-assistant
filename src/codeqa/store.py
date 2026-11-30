"""SQLite store: the source of truth for chunks, per-file state and index metadata.

The vector index and the in-memory BM25 index are both rebuilt from what is stored here.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterable, Sequence
from pathlib import Path

from .models import Chunk, CommitInfo

_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS files (
    path TEXT PRIMARY KEY,
    content_hash TEXT NOT NULL,
    language TEXT NOT NULL,
    line_count INTEGER NOT NULL,
    dirty INTEGER NOT NULL DEFAULT 0,
    commit_sha TEXT NOT NULL DEFAULT '',
    commit_date TEXT NOT NULL DEFAULT '',
    commit_author TEXT NOT NULL DEFAULT '',
    commit_subject TEXT NOT NULL DEFAULT ''
);
CREATE TABLE IF NOT EXISTS chunks (
    id TEXT PRIMARY KEY,
    path TEXT NOT NULL,
    language TEXT NOT NULL,
    kind TEXT NOT NULL,
    symbol TEXT NOT NULL,
    name TEXT NOT NULL,
    start_line INTEGER NOT NULL,
    end_line INTEGER NOT NULL,
    part INTEGER NOT NULL,
    text TEXT NOT NULL,
    tokens TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS chunks_path ON chunks(path);
CREATE INDEX IF NOT EXISTS chunks_name ON chunks(name);
CREATE TABLE IF NOT EXISTS skipped (path TEXT PRIMARY KEY, reason TEXT NOT NULL);
"""

_CHUNK_COLUMNS = "path, language, kind, symbol, start_line, end_line, text, part"


def _chunk(row: Sequence) -> Chunk:
    return Chunk(
        path=row[0],
        language=row[1],
        kind=row[2],
        symbol=row[3],
        start_line=row[4],
        end_line=row[5],
        text=row[6],
        part=row[7],
    )


class Store:
    def __init__(self, path: Path | str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(str(path))
        self._db.executescript(_SCHEMA)

    def close(self) -> None:
        self._db.close()

    def commit(self) -> None:
        self._db.commit()

    # --- metadata ---

    def get_meta(self, key: str, default: str = "") -> str:
        row = self._db.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return row[0] if row else default

    def set_meta(self, key: str, value: str) -> None:
        self._db.execute("INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)", (key, value))

    # --- files ---

    def file_hashes(self) -> dict[str, str]:
        return dict(self._db.execute("SELECT path, content_hash FROM files"))

    def dirty_files(self) -> set[str]:
        return {row[0] for row in self._db.execute("SELECT path FROM files WHERE dirty = 1")}

    def known_paths(self) -> set[str]:
        """Every path seen at the last index, indexed or skipped."""
        rows = self._db.execute("SELECT path FROM files UNION SELECT path FROM skipped")
        return {row[0] for row in rows}

    def line_count(self, path: str) -> int | None:
        row = self._db.execute("SELECT line_count FROM files WHERE path = ?", (path,)).fetchone()
        return row[0] if row else None

    def replace_file(
        self,
        path: str,
        content_hash: str,
        language: str,
        line_count: int,
        dirty: bool,
        chunks: Sequence[Chunk],
        tokens: Sequence[Sequence[str]],
    ) -> list[str]:
        """Store a file's new chunks; returns the ids of chunks that no longer exist."""
        old_ids = {row[0] for row in self._db.execute("SELECT id FROM chunks WHERE path = ?", (path,))}
        self._db.execute("DELETE FROM chunks WHERE path = ?", (path,))
        self._db.execute("DELETE FROM skipped WHERE path = ?", (path,))
        self._db.execute(
            "INSERT OR REPLACE INTO files (path, content_hash, language, line_count, dirty)"
            " VALUES (?, ?, ?, ?, ?)",
            (path, content_hash, language, line_count, int(dirty)),
        )
        self._db.executemany(
            "INSERT OR REPLACE INTO chunks"
            " (id, path, language, kind, symbol, name, start_line, end_line, part, text, tokens)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                (
                    chunk.id,
                    chunk.path,
                    chunk.language,
                    chunk.kind,
                    chunk.symbol,
                    chunk.symbol.rsplit(".", 1)[-1],
                    chunk.start_line,
                    chunk.end_line,
                    chunk.part,
                    chunk.text,
                    " ".join(chunk_tokens),
                )
                for chunk, chunk_tokens in zip(chunks, tokens, strict=True)
            ],
        )
        return sorted(old_ids - {chunk.id for chunk in chunks})

    def delete_file(self, path: str) -> list[str]:
        """Forget a file entirely; returns the ids of its chunks."""
        ids = [row[0] for row in self._db.execute("SELECT id FROM chunks WHERE path = ?", (path,))]
        for table in ("chunks", "files", "skipped"):
            self._db.execute(f"DELETE FROM {table} WHERE path = ?", (path,))
        return ids

    def set_skipped(self, path: str, reason: str) -> list[str]:
        ids = self.delete_file(path)
        self._db.execute("INSERT OR REPLACE INTO skipped (path, reason) VALUES (?, ?)", (path, reason))
        return ids

    def skipped(self) -> dict[str, str]:
        return dict(self._db.execute("SELECT path, reason FROM skipped ORDER BY path"))

    def set_dirty(self, flags: dict[str, bool]) -> None:
        """Record which files had uncommitted edits when they were indexed."""
        self._db.executemany(
            "UPDATE files SET dirty = ? WHERE path = ?",
            [(int(flag), path) for path, flag in flags.items()],
        )

    def set_commits(self, commits: dict[str, CommitInfo]) -> None:
        self._db.executemany(
            "UPDATE files SET commit_sha = ?, commit_date = ?, commit_author = ?, commit_subject = ?"
            " WHERE path = ?",
            [(c.sha, c.date, c.author, c.subject, path) for path, c in commits.items()],
        )

    def commit_for(self, path: str) -> CommitInfo:
        row = self._db.execute(
            "SELECT commit_sha, commit_date, commit_author, commit_subject FROM files WHERE path = ?",
            (path,),
        ).fetchone()
        return CommitInfo(*row) if row else CommitInfo()

    # --- chunks ---

    def chunk_ids(self) -> set[str]:
        return {row[0] for row in self._db.execute("SELECT id FROM chunks")}

    def all_tokens(self) -> Iterable[tuple[str, list[str]]]:
        for chunk_id, tokens in self._db.execute("SELECT id, tokens FROM chunks ORDER BY id"):
            yield chunk_id, tokens.split()

    def get_chunks(self, ids: Sequence[str]) -> dict[str, Chunk]:
        found: dict[str, Chunk] = {}
        for offset in range(0, len(ids), 500):
            batch = list(ids[offset : offset + 500])
            marks = ",".join("?" * len(batch))
            query = f"SELECT id, {_CHUNK_COLUMNS} FROM chunks WHERE id IN ({marks})"
            for row in self._db.execute(query, batch):
                found[row[0]] = _chunk(row[1:])
        return found

    def chunks_for_file(self, path: str) -> list[Chunk]:
        query = f"SELECT {_CHUNK_COLUMNS} FROM chunks WHERE path = ? ORDER BY start_line"
        return [_chunk(row) for row in self._db.execute(query, (path,))]

    def find_symbol(self, name: str) -> list[Chunk]:
        """Chunks whose symbol is ``name`` or ends in ``.name`` (``Class.method`` also matches whole)."""
        last = name.rsplit(".", 1)[-1]
        query = f"SELECT {_CHUNK_COLUMNS} FROM chunks WHERE name = ? ORDER BY path, start_line"
        chunks = [_chunk(row) for row in self._db.execute(query, (last,))]
        if "." in name:
            chunks = [c for c in chunks if c.symbol == name or c.symbol.endswith("." + name)]
        return chunks

    def symbol_names(self) -> set[str]:
        return {row[0] for row in self._db.execute("SELECT DISTINCT name FROM chunks WHERE name != ''")}

    def paths(self) -> list[str]:
        return [row[0] for row in self._db.execute("SELECT path FROM files ORDER BY path")]

    def stats(self) -> dict[str, int]:
        one = lambda sql: self._db.execute(sql).fetchone()[0]  # noqa: E731
        return {
            "files": one("SELECT COUNT(*) FROM files"),
            "chunks": one("SELECT COUNT(*) FROM chunks"),
            "symbols": one("SELECT COUNT(DISTINCT symbol) FROM chunks WHERE symbol != ''"),
            "skipped": one("SELECT COUNT(*) FROM skipped"),
        }

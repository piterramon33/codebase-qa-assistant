"""MCP server: the index as tools for Claude Code, Claude Desktop or any other MCP client.

The tools return evidence (code with ``path:start-end`` references, or history hunks from
git) and the client's own model writes the answer. The server never calls a language model,
so it needs no API key and sends no code anywhere.

Each tool call opens the index, uses it and closes it. Qdrant's on-disk mode allows one
open handle per index, and two editor windows on the same repository start two servers, so
holding it for the life of the process would make the second one fail. The in-memory
keyword index is kept between calls and rebuilt only when the stored index changes.
"""

from __future__ import annotations

import difflib
import functools
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from . import gitmeta
from .answer import evidence_from_changes, evidence_from_hits, render_evidence
from .changes import collect_changes
from .embeddings import Embedder, load_embedder
from .indexer import CodeIndex
from .models import Chunk, Hit
from .retrieval import Retriever

MAX_TEXT_CHARS = 2000
MAX_RESULTS = 20
MAX_DEFINITIONS = 5
MAX_COMMITS_LISTED = 25
CALLER_BUDGET_CHARS = 12000

INSTRUCTIONS = (
    "Tools for questions about one code repository, answered from an index of its functions and "
    "classes. Use search_code to find where something is implemented or how it works, "
    "find_definition for the whole body of a named function or class and the code that calls it, "
    "and what_changed for questions about history (recent commits, who changed what and when). "
    "The tools return evidence, not answers. Every block is labelled path:start-end with 1-based "
    "line numbers: cite those labels. If the evidence does not show the answer, say so instead of guessing."
)


class WorkspaceError(RuntimeError):
    """A problem the user can act on. The message goes back to the client as it is."""


def _text(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise WorkspaceError(f"{name} must be a non-empty string.")
    value = value.strip()
    if len(value) > MAX_TEXT_CHARS:
        raise WorkspaceError(f"{name} is too long ({len(value)} characters; the limit is {MAX_TEXT_CHARS}).")
    return value


class Workspace:
    """One repository: its index, kept current, and the operations the tools expose."""

    def __init__(
        self,
        repo: Path | str,
        *,
        strategy: str = "function",
        embedder: str | None = None,
        index_dir: Path | str | None = None,
        refresh_seconds: float = 10.0,
    ) -> None:
        path = Path(repo).resolve()
        if not path.is_dir():
            raise WorkspaceError(f"Not a directory: {path}")
        self.repo = (gitmeta.repo_root(path) or path).resolve()
        self.strategy = strategy
        self.embedder_name = embedder
        self.index_dir = index_dir
        self.refresh_seconds = refresh_seconds  # 0 or less: only the reindex tool updates the index
        self._embedder: Embedder | None = None
        self._embedder_ready = False
        self._retriever: Retriever | None = None
        self._stamp: tuple = ()
        self._last_update: float | None = None
        self._lock = threading.Lock()  # tools run in worker threads, and one index handle is allowed

    # --- opening and refreshing ---

    def _load_embedder(self) -> Embedder | None:
        if not self._embedder_ready:
            try:
                self._embedder = load_embedder(self.embedder_name)
            except RuntimeError as exc:
                raise WorkspaceError(str(exc)) from exc
            self._embedder_ready = True
        return self._embedder

    def _open(self, embed: bool = True) -> CodeIndex:
        embedder = self._load_embedder() if embed else None
        try:
            return CodeIndex(self.repo, embedder=embedder, strategy=self.strategy, index_dir=self.index_dir)
        except RuntimeError as exc:
            if "already accessed" in str(exc):
                raise WorkspaceError(
                    "The index is open in another process (a `codeqa` command or another server on this "
                    "repository). Try again in a moment."
                ) from exc
            raise

    def _bring_up_to_date(self, index: CodeIndex) -> None:
        indexed = bool(index.store.get_meta("chunker_version"))
        automatic = self.refresh_seconds > 0
        if not indexed and not automatic:
            raise WorkspaceError(
                f"{self.repo.name} has no index yet. Run `codeqa index --repo \"{self.repo}\"` or call the reindex tool."
            )
        recent = self._last_update is not None and time.monotonic() - self._last_update < self.refresh_seconds
        if not indexed or (automatic and not recent):
            report = index.update()  # a first index can take minutes: it embeds every chunk
            self._last_update = time.monotonic()
            if report.mode != "up-to-date":
                self._retriever = None

    def _retriever_for(self, index: CodeIndex) -> Retriever:
        stats = index.store.stats()
        stamp = (index.store.get_meta("indexed_sha"), stats["files"], stats["chunks"])
        if self._retriever is None or stamp != self._stamp:  # also catches an update made by another process
            self._retriever = Retriever(index)
            self._stamp = stamp
        else:
            self._retriever.index = index  # the keyword index depends on the stored chunks, not on the handle
        return self._retriever

    @contextmanager
    def _session(self) -> Iterator[tuple[CodeIndex, Retriever]]:
        with self._lock:
            index = self._open()
            try:
                self._bring_up_to_date(index)
                yield index, self._retriever_for(index)
            finally:
                index.close()

    @staticmethod
    def _commit_note(index: CodeIndex) -> str:
        sha = index.store.get_meta("indexed_sha")
        return f", index at commit {sha[:8]}" if sha else ""

    # --- operations ---

    def search(self, query: str, k: int = 8, neighbours: bool = True) -> str:
        query = _text(query, "query")
        k = max(1, min(MAX_RESULTS, int(k)))
        with self._session() as (index, retriever):
            hits = retriever.search(query, k=k)
            if not hits:
                return f"No code in {self.repo.name} matched {query!r}. Try other words, an identifier or a file name."
            extra = retriever.neighbours(hits) if neighbours else []
            header = f"{len(hits)} matching chunks"
            if extra:
                header += f" and {len(extra)} neighbours (imports and callers)"
            header += f" in {self.repo.name}{self._commit_note(index)}."
            return header + "\n\n" + render_evidence(evidence_from_hits(hits + extra))

    def definition(self, symbol: str) -> str:
        symbol = _text(symbol, "symbol").strip("`() ")
        with self._session() as (index, retriever):
            store = index.store
            found = store.find_symbol(symbol)
            if not found:
                close = difflib.get_close_matches(symbol.rsplit(".", 1)[-1], sorted(store.symbol_names()), n=5)
                hint = f" Did you mean: {', '.join(close)}?" if close else " Try search_code."
                return f"No definition named {symbol!r} in {self.repo.name}.{hint}"
            groups: dict[tuple[str, str], list[Chunk]] = {}
            for chunk in found:
                groups.setdefault((chunk.path, chunk.symbol), []).append(chunk)
            chosen = list(groups.items())[:MAX_DEFINITIONS]
            hits = [
                Hit(chunk, 1.0, store.commit_for(chunk.path))
                for _, chunks in chosen
                for chunk in sorted(chunks, key=lambda c: c.start_line)
            ]
            seen = {hit.chunk.id for hit in hits}
            callers: list[Hit] = []
            used = 0
            for (_, name), chunks in chosen:
                first = next((c for c in chunks if c.part == 0), chunks[0])
                for caller in retriever.callers_of(first):
                    if caller.id in seen or used + len(caller.text) > CALLER_BUDGET_CHARS:
                        continue
                    seen.add(caller.id)
                    used += len(caller.text)
                    callers.append(
                        Hit(caller, 0.0, store.commit_for(caller.path), relation=f"calls {name} (name match)")
                    )
            header = f"{len(chosen)} definition(s) of {symbol} in {self.repo.name}{self._commit_note(index)}"
            if len(groups) > len(chosen):
                header += f"; {len(groups) - len(chosen)} more not shown (give Class.method to narrow it)"
            header += f", with {len(callers)} caller(s) found by name." if callers else "."
            return header + "\n\n" + render_evidence(evidence_from_hits(hits + callers))

    def changes(self, question: str) -> str:
        question = _text(question, "question")
        with self._session() as (index, _):
            if not index.is_git:
                raise WorkspaceError(f"{self.repo.name} is not the root of a git repository, so it has no history to read.")
            try:
                report = collect_changes(index.repo, index.store, question)
            except gitmeta.GitError as exc:
                raise WorkspaceError(f"git error: {exc}") from exc
            lines = [f"History for {question!r}: {report.scope.describe()}; {len(report.commits)} commit(s)."]
            for commit in report.commits[:MAX_COMMITS_LISTED]:
                info = commit.info
                lines.append(f"  {info.short} {info.date[:10]} {info.author}: {info.subject} ({len(commit.files)} files)")
            if len(report.commits) > MAX_COMMITS_LISTED:
                lines.append(f"  ... and {len(report.commits) - MAX_COMMITS_LISTED} more")
            if report.note:
                lines.append(f"Note: {report.note}")
            evidence = evidence_from_changes(report)
            if evidence:
                lines += ["", render_evidence(evidence)]
            return "\n".join(lines)

    def status(self) -> str:
        with self._lock:
            index = self._open(embed=False)  # reading the store needs no embedding model
            try:
                store = index.store
                if not store.get_meta("chunker_version"):
                    return f"No index yet for {self.repo}. Run `codeqa index --repo \"{self.repo}\"` or call reindex."
                stats = store.stats()
                indexed = store.get_meta("indexed_sha")
                lines = [
                    f"Repository : {self.repo}" + ("" if index.is_git else "  (not a git repository)"),
                    f"Strategy   : {store.get_meta('strategy')}   Embedder: {store.get_meta('embedder')}",
                    f"Indexed at : {store.get_meta('indexed_at')}   commit {indexed[:8] or 'none'}",
                ]
                if index.is_git:
                    head = gitmeta.head_sha(index.repo)
                    lines.append(f"HEAD       : {head[:8] or 'none'}  " + ("(index is current)" if head == indexed else "(index is behind)"))
                lines.append(f"Contents   : {stats['chunks']} chunks, {stats['symbols']} symbols, {stats['files']} files")
                if stats["skipped"]:
                    lines.append(f"Skipped    : {stats['skipped']} files")
                lines.append(
                    f"Refresh    : every {self.refresh_seconds:g} s on use" if self.refresh_seconds > 0 else "Refresh    : only when reindex is called"
                )
                return "\n".join(lines)
            finally:
                index.close()

    def reindex(self, full: bool = False) -> str:
        with self._lock:
            index = self._open()
            try:
                report = index.update(full=bool(full))
            finally:
                index.close()
            self._last_update = time.monotonic()
            self._retriever = None
            return report.summary()


def build_server(workspace: Workspace):
    """An MCP server (mcp 2.x ``MCPServer``) with the workspace's operations as tools."""
    try:
        from mcp.server.mcpserver import MCPServer
        from mcp.server.mcpserver.exceptions import ToolError
        from mcp_types import ToolAnnotations
    except ImportError as exc:
        raise WorkspaceError('The MCP server needs mcp 2.x. Install it with: pip install "codeqa[mcp]"') from exc

    server = MCPServer("codeqa", instructions=INSTRUCTIONS)
    reads = ToolAnnotations(read_only_hint=True, destructive_hint=False, idempotent_hint=True, open_world_hint=False)
    rebuilds = ToolAnnotations(read_only_hint=False, destructive_hint=False, idempotent_hint=True, open_world_hint=False)

    def guarded(fn):
        @functools.wraps(fn)
        def run(*args, **kwargs):
            try:
                return fn(*args, **kwargs)
            except WorkspaceError as exc:
                raise ToolError(str(exc)) from exc

        return run

    @server.tool(annotations=reads)
    @guarded
    def search_code(query: str, k: int = 8, neighbours: bool = True) -> str:
        """Find code in the repository by meaning or by exact name.

        Combines keyword, identifier, file-path and embedding search over function- and
        class-level chunks, then adds the imports and callers of the best matches. Returns code
        with line numbers; each block is labelled path:start-end with the file's last commit.
        Use it for "where is X implemented" and "how does Y work", and cite the labels.

        query: words or identifiers to look for, up to 2000 characters.
        k: how many chunks to return, 1 to 20 (default 8).
        neighbours: also return imports and callers of the best matches (default true).
        """
        return workspace.search(query, k, neighbours)

    @server.tool(annotations=reads)
    @guarded
    def find_definition(symbol: str) -> str:
        """Return the whole body of a function, method or class, and code that calls it.

        symbol: a name such as add_item, or Class.method to pick one method. Callers are found
        by matching the name followed by "(", so same-named functions are not told apart.
        """
        return workspace.definition(symbol)

    @server.tool(annotations=reads)
    @guarded
    def what_changed(question: str) -> str:
        """Answer a history question from git: recent commits, who changed what, and the diff hunks.

        question: for example "what changed in the last 5 commits", "what changed since
        2026-12-01 in app/store.py", or "history of Inventory.add_item". A file path or a symbol
        in the question narrows it; a time span or a number of commits sets the window.
        Needs a git repository.
        """
        return workspace.changes(question)

    @server.tool(annotations=reads)
    @guarded
    def index_status() -> str:
        """Say what is indexed: strategy, embedder, indexed commit against HEAD, and the size."""
        return workspace.status()

    @server.tool(annotations=rebuilds)
    @guarded
    def reindex(full: bool = False) -> str:
        """Update the index now, or rebuild it from scratch with full=true.

        Normally unnecessary: search_code and the other tools refresh changed files themselves.
        A full rebuild embeds every chunk again and can take minutes on a large repository.
        Only the index is rewritten; the repository is never changed.
        """
        return workspace.reindex(full)

    return server


def serve(workspace: Workspace) -> None:
    """Run on stdin and stdout until the client disconnects. Nothing else may write to stdout."""
    build_server(workspace).run("stdio")

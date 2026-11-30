"""Hybrid retrieval: exact symbol lookup, BM25 and dense search fused by reciprocal rank,
then neighbouring code (the file's imports and likely callers) added around the top hits.
"""

from __future__ import annotations

import re
from pathlib import PurePosixPath

from .bm25 import BM25, QUERY_STOPWORDS, tokenize_query
from .indexer import CodeIndex
from .models import Chunk, Hit, clean_path

RRF_K = 60
_WORD = re.compile(r"`?((?<!\w)\.?[A-Za-z_][\w./\\-]*)`?(\s*\()?")
_IMPORT = re.compile(
    r"^\s*(import\s|from\s+\S+\s+import\s|use\s|#include|package\s|(const|let|var)\s.*require\()",
    re.MULTILINE,
)
_TEST_PATH = re.compile(r"(^|/)(tests?|__tests__|spec)(/|$)|(^|/)test_|_test\.|\.test\.|\.spec\.")
_ASKS_ABOUT_TESTS = re.compile(r"\btest(s|ed|ing)?\b|\bspecs?\b|\bfixtures?\b|\bconftest\b", re.IGNORECASE)
TEST_WEIGHT = 0.6
BARE_HEADER_WEIGHT = 0.6


def _code_like(word: str, backticked: bool, called: bool) -> bool:
    return (
        backticked
        or called
        or "_" in word
        or "." in word
        or any(ch.isdigit() for ch in word)
        or any(ch.isupper() for ch in word[1:])
    )


class Retriever:
    def __init__(self, index: CodeIndex) -> None:
        self.index = index
        self.refresh()

    def refresh(self) -> None:
        """Rebuild the in-memory keyword index from the store (call after an index update)."""
        store = self.index.store
        self.bm25 = BM25(store.all_tokens())
        self._names = store.symbol_names()
        self._lower_names: dict[str, list[str]] = {}
        for name in self._names:
            self._lower_names.setdefault(name.lower(), []).append(name)
        self._paths = store.paths()

    # --- direct hits ---

    def _symbol_ranking(self, query: str) -> tuple[list[str], float]:
        """Chunks defining a symbol the question names; weight 2 when it is clearly an identifier."""
        strong: list[Chunk] = []
        weak: list[Chunk] = []
        for match in _WORD.finditer(query):
            word = match.group(1).strip(".")
            if not word or "/" in word or "\\" in word:
                continue
            last = word.rsplit(".", 1)[-1]
            code_like = _code_like(word, match.group(0).startswith("`"), bool(match.group(2)))
            if last in self._names:
                names = [word]
            elif code_like and last.lower() in self._lower_names:
                names = self._lower_names[last.lower()]
            else:
                continue
            if not code_like and last.lower() in QUERY_STOPWORDS:
                continue
            for name in names:
                found = self.index.store.find_symbol(name) or self.index.store.find_symbol(last)
                (strong if code_like else weak).extend(found)
        ordered = sorted(strong, key=lambda c: c.part) + sorted(weak, key=lambda c: c.part)
        ids = list(dict.fromkeys(chunk.id for chunk in ordered))
        return ids, (2.0 if strong else 1.0)

    def _path_ranking(self, query: str, keyword_hits: list[tuple[str, float]]) -> list[str]:
        """Chunks from a file the question names (``bm25.py``, ``src/app/main.ts``)."""
        wanted: set[str] = set()
        for match in _WORD.finditer(query):
            word = clean_path(match.group(1))
            if "." not in word and "/" not in word:
                continue
            for path in self._paths:
                if path == word or path.endswith("/" + word) or PurePosixPath(path).name == word:
                    wanted.add(path)
        if not wanted:
            return []
        chunks = self.index.store.get_chunks([chunk_id for chunk_id, _ in keyword_hits])
        ranked = [cid for cid, _ in keyword_hits if cid in chunks and chunks[cid].path in wanted]
        for path in sorted(wanted):
            ranked += [c.id for c in self.index.store.chunks_for_file(path) if c.id not in ranked]
        return ranked

    def search(self, query: str, k: int = 8, pool: int = 40) -> list[Hit]:
        index = self.index
        keyword_hits = self.bm25.search(tokenize_query(query), max(pool, 200))
        symbol_ids, symbol_weight = self._symbol_ranking(query)
        rankings: list[tuple[str, float, list[str]]] = [
            ("symbol", symbol_weight, symbol_ids[:pool]),
            ("path", 1.5, self._path_ranking(query, keyword_hits)[:pool]),
            ("bm25", 1.0, [chunk_id for chunk_id, _ in keyword_hits[:pool]]),
        ]
        if index.vectors is not None and index.embedder is not None:
            dense = index.vectors.search(index.embedder.embed_query(query), pool)
            rankings.append(("dense", 1.0, [chunk_id for chunk_id, _ in dense]))

        scores: dict[str, float] = {}
        sources: dict[str, dict[str, int]] = {}
        for name, weight, ids in rankings:
            for rank, chunk_id in enumerate(ids, start=1):
                scores[chunk_id] = scores.get(chunk_id, 0.0) + weight / (RRF_K + rank)
                sources.setdefault(chunk_id, {})[name] = rank
        chunks = index.store.get_chunks(list(scores))
        about_tests = bool(_ASKS_ABOUT_TESTS.search(query))
        for chunk_id, chunk in chunks.items():
            # Tests repeat the vocabulary of the code they exercise; unless the question is
            # about tests, the implementation is the better answer.
            if not about_tests and _TEST_PATH.search(chunk.path):
                scores[chunk_id] *= TEST_WEIGHT
            # A class line with its methods split off says almost nothing by itself. It keeps
            # its score only when the question names the class.
            bare_header = chunk.kind == "class" and chunk.start_line == chunk.end_line
            if bare_header and "symbol" not in sources[chunk_id]:
                scores[chunk_id] *= BARE_HEADER_WEIGHT
        best = sorted(scores, key=lambda chunk_id: (-scores[chunk_id], chunk_id))[:k]
        return [
            Hit(chunks[cid], scores[cid], index.store.commit_for(chunks[cid].path), sources[cid])
            for cid in best
            if cid in chunks
        ]

    # --- neighbours ---

    def imports_of(self, path: str) -> Chunk | None:
        """The first module-level chunk of a file that contains import statements."""
        for chunk in self.index.store.chunks_for_file(path):
            if chunk.kind in ("module", "window", "text") and _IMPORT.search(chunk.text):
                return chunk
        return None

    def callers_of(self, chunk: Chunk, limit: int = 3) -> list[Chunk]:
        """Chunks that appear to call ``chunk``'s symbol.

        This matches the bare name followed by "(" anywhere in the repository. It does
        not resolve imports or types, so same-named functions are indistinguishable.
        """
        name = chunk.symbol.rsplit(".", 1)[-1]
        if len(name) < 3 or name.startswith("__"):  # ``__init__(`` matches every ``super()`` call
            return []
        call = re.compile(rf"(?<!def )(?<!fn )(?<!func )(?<!function )(?<!class )\b{re.escape(name)}\s*\(")
        candidates = self.index.store.get_chunks(self.bm25.containing(name))
        callers = [
            other
            for other in candidates.values()
            if other.id != chunk.id and other.symbol != chunk.symbol and call.search(other.text)
        ]
        callers.sort(key=lambda c: (bool(_TEST_PATH.search(c.path)), c.path != chunk.path, c.path, c.start_line))
        return callers[:limit]

    def neighbours(self, hits: list[Hit], top: int = 3, budget_chars: int = 12000) -> list[Hit]:
        """Imports and callers for the first ``top`` hits, within a size budget."""
        seen = {hit.chunk.id for hit in hits}
        out: list[Hit] = []
        used = 0

        def add(chunk: Chunk, relation: str) -> None:
            nonlocal used
            if chunk.id in seen or used + len(chunk.text) > budget_chars:
                return
            seen.add(chunk.id)
            used += len(chunk.text)
            out.append(Hit(chunk, 0.0, self.index.store.commit_for(chunk.path), relation=relation))

        for hit in hits[:top]:
            chunk = hit.chunk
            imports = self.imports_of(chunk.path)
            if imports is not None:
                add(imports, f"imports of {chunk.path}")
            if chunk.symbol and chunk.kind in ("function", "method", "class") and chunk.part == 0:
                for caller in self.callers_of(chunk):
                    add(caller, f"calls {chunk.symbol} (name match)")
        return out

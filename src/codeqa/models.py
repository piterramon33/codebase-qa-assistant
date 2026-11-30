"""Plain data types shared across the pipeline."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field


def clean_path(text: str) -> str:
    """A path as written in prose, in repository form. Keeps the dot of ``.github/...``."""
    path = text.replace("\\", "/")
    while path.startswith("./"):
        path = path[2:]
    return path.rstrip("./")


@dataclass(frozen=True)
class Chunk:
    """A contiguous range of lines from one file.

    ``start_line`` and ``end_line`` are 1-based and inclusive, and ``text`` is exactly
    those lines, so a reference built from a chunk always points at real code.
    """

    path: str
    language: str
    kind: str  # function | method | class | module | doc | text | window
    symbol: str  # qualified name such as "Indexer.update"; "" when the range has no name
    start_line: int
    end_line: int
    text: str
    part: int = 0  # window number when one definition is split across several chunks

    @property
    def id(self) -> str:
        body = hashlib.sha1(self.text.encode("utf-8", "replace")).hexdigest()
        key = f"{self.path}\0{self.start_line}\0{self.end_line}\0{body}"
        return hashlib.sha1(key.encode("utf-8", "replace")).hexdigest()[:32]

    @property
    def ref(self) -> str:
        return f"{self.path}:{self.start_line}-{self.end_line}"


@dataclass(frozen=True)
class CommitInfo:
    sha: str = ""
    date: str = ""  # ISO 8601 committer date
    author: str = ""
    subject: str = ""

    @property
    def short(self) -> str:
        return self.sha[:8]


@dataclass
class Hit:
    """A retrieved chunk plus why it was retrieved."""

    chunk: Chunk
    score: float
    commit: CommitInfo = field(default_factory=CommitInfo)
    sources: dict[str, int] = field(default_factory=dict)  # ranking name -> rank (1-based)
    relation: str = ""  # "" for a direct hit; "imports" or "caller of X" for neighbours


@dataclass(frozen=True)
class Citation:
    path: str
    start_line: int
    end_line: int
    sha: str = ""  # set for references into a specific commit ("what changed" answers)
    valid: bool = False  # the file exists and the lines are inside it
    grounded: bool = False  # the lines fall inside evidence the answer was given
    problem: str = ""

    @property
    def ref(self) -> str:
        base = f"{self.path}:{self.start_line}-{self.end_line}"
        return f"{base}@{self.sha}" if self.sha else base


@dataclass
class Answer:
    question: str
    text: str
    kind: str  # "code" or "changes"
    answerer: str
    hits: list[Hit] = field(default_factory=list)
    citations: list[Citation] = field(default_factory=list)
    changed_files: list[str] = field(default_factory=list)  # filled for "changes" answers
    timings_ms: dict[str, float] = field(default_factory=dict)

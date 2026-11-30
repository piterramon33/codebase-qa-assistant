"""The "what changed" question type.

Questions about history are answered from ``git log`` and ``git show``, not from the
vector index: the index only knows the current code, while git knows what moved.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

from . import gitmeta
from .bm25 import QUERY_STOPWORDS
from .gitmeta import CommitChange, GitError, Hunk
from .models import CommitInfo, clean_path
from .store import Store

_CHANGE = re.compile(
    r"what(?:'s| has| was| is)? (?:been )?(?:changed|new|modified|added|removed)"
    r"|what changed|what did .* change|chang(?:es|ed) (?:recently|lately|in|to|since)"
    r"|recent(?:ly)? (?:chang|commit|modif|edit|updat|added)"
    r"|(?:last|latest|most recent|previous) (?:\d+ )?(?:commit|change)"
    r"|commit history|history of|changelog|git log"
    r"|who (?:last )?(?:changed|modified|touched|wrote|edited|added)"
    r"|when (?:was|were|did) .*(?:changed|modified|added|introduced|created|removed|updated)"
    r"|since (?:yesterday|last|the last|\d{4}-\d{2}-\d{2})"
    r"|(?:in|over) the (?:last|past) \d+ (?:day|week|month|year|commit)"
    r"|qu[eé] cambi[oó]|cambios recientes|[uú]ltimos? (?:\d+ )?commits?|qui[eé]n (?:cambi|modific)",
    re.IGNORECASE,
)
_ASKS_WHERE = re.compile(r"[\s¿]*(where|d[oó]nde)\b", re.IGNORECASE)
_MENTIONS_CHANGE = re.compile(r"chang|modif|cambi", re.IGNORECASE)
_SPAN = re.compile(r"(?:last|past) (\d+) (day|week|month|year)s?", re.IGNORECASE)
_COUNT = re.compile(r"(?:last|latest|past|recent|[uú]ltimos?) (\d+) (?:commit|change)", re.IGNORECASE)
_SINCE_DATE = re.compile(r"since (\d{4}-\d{2}-\d{2})", re.IGNORECASE)
_SINGLE = re.compile(r"(?:last|latest|most recent|[uú]ltimo) (?:commit|change)\b", re.IGNORECASE)
_WORD = re.compile(r"`?((?<!\w)\.?[A-Za-z_][\w./\\-]*)`?")
_PHRASES = [
    (re.compile(r"\btoday\b", re.IGNORECASE), "midnight"),
    (re.compile(r"\byesterday\b", re.IGNORECASE), "yesterday midnight"),
    (re.compile(r"\b(?:this|last|past) week\b", re.IGNORECASE), "1 week ago"),
    (re.compile(r"\b(?:this|last|past) month\b", re.IGNORECASE), "1 month ago"),
    (re.compile(r"\b(?:this|last|past) year\b", re.IGNORECASE), "1 year ago"),
]


def is_change_question(question: str) -> bool:
    # "Where is the latest commit read from git?" asks for a place in the code, not for history.
    if _ASKS_WHERE.match(question) and not _MENTIONS_CHANGE.search(question):
        return False
    return bool(_CHANGE.search(question))


@dataclass
class ChangeScope:
    since: str | None = None
    max_count: int = 10
    paths: list[str] = field(default_factory=list)
    line_range: tuple[str, int, int] | None = None  # follow one symbol's lines through history
    symbol: str = ""

    def describe(self) -> str:
        parts = [f"since {self.since}" if self.since else f"last {self.max_count} commits"]
        if self.symbol:
            parts.append(f"touching {self.symbol}")
        elif self.paths:
            parts.append("touching " + ", ".join(self.paths[:4]) + ("..." if len(self.paths) > 4 else ""))
        return ", ".join(parts)


@dataclass
class ChangedFile:
    commit: CommitInfo
    path: str
    added: int
    deleted: int
    hunks: list[Hunk] = field(default_factory=list)


@dataclass
class ChangeReport:
    scope: ChangeScope
    commits: list[CommitChange] = field(default_factory=list)
    files: list[ChangedFile] = field(default_factory=list)  # with diff hunks, newest commit first
    note: str = ""

    @property
    def changed_paths(self) -> list[str]:
        return list(dict.fromkeys(f.path for commit in self.commits for f in commit.files))


def parse_scope(question: str, store: Store) -> ChangeScope:
    """Time window, commit count, and the files or symbol a history question is about."""
    scope = ChangeScope()
    if match := _SINCE_DATE.search(question):
        scope.since = match.group(1)
    elif match := _SPAN.search(question):
        scope.since = f"{match.group(1)} {match.group(2)}s ago"
    else:
        for pattern, since in _PHRASES:
            if pattern.search(question):
                scope.since = since
                break
    if match := _COUNT.search(question):
        scope.max_count = max(1, min(50, int(match.group(1))))
    elif _SINGLE.search(question):
        scope.max_count = 1
    if scope.since:
        scope.max_count = 50

    paths = store.paths()
    names = store.symbol_names()
    for match in _WORD.finditer(question):
        word = clean_path(match.group(1))
        if not word or word.lower() in QUERY_STOPWORDS:
            continue
        if "." in word or "/" in word:
            exact = [p for p in paths if p == word or p.endswith("/" + word)]
            under = [p for p in paths if p.startswith(word.rstrip("/") + "/")]
            if exact or under:
                scope.paths += exact or [word.rstrip("/")]
                continue
        last = word.rsplit(".", 1)[-1]
        code_like = match.group(0).startswith("`") or "_" in last or any(c.isupper() for c in last[1:])
        if code_like and last in names and scope.line_range is None:
            found = [c for c in store.find_symbol(word) or store.find_symbol(last) if c.part == 0]
            if len({(c.path, c.symbol) for c in found}) == 1:
                first = found[0]
                whole = [c for c in store.chunks_for_file(first.path) if c.symbol == first.symbol]
                scope.line_range = (first.path, first.start_line, max(c.end_line for c in whole))
                scope.symbol = first.symbol
                continue
        if len(word) >= 4 and "." not in word and "/" not in word:
            scope.paths += [p for p in paths if PurePosixPath(p).stem.lower() == word.lower()]
    scope.paths = list(dict.fromkeys(scope.paths))
    return scope


def collect_changes(
    repo: Path, store: Store, question: str, max_files: int = 12, hunks_per_file: int = 3
) -> ChangeReport:
    scope = parse_scope(question, store)
    report = ChangeReport(scope)
    commits: list[CommitChange] = []
    if scope.line_range is not None:
        try:
            commits = gitmeta.log_commits(
                repo, since=scope.since, max_count=scope.max_count, line_range=scope.line_range
            )
        except GitError:  # the lines are uncommitted, or this git cannot follow the range
            scope.paths = [scope.line_range[0]]
            scope.line_range = None
    if scope.line_range is None:
        commits = gitmeta.log_commits(
            repo, since=scope.since, max_count=scope.max_count, paths=scope.paths or None
        )
    report.commits = commits
    if not commits:
        report.note = f"No commits found ({scope.describe()})."
        return report
    for commit in commits:
        room = max_files - len(report.files)
        if len(commit.files) > room:
            report.note = "More files changed than are shown; narrow the question to see the rest."
        shown = commit.files[:room]
        if not shown:
            continue
        wanted = [change.path for change in shown if change.hunks is None]
        by_path: dict[str, list[Hunk]] = {}
        if wanted:
            try:
                by_path = gitmeta.hunks(repo, commit.info.sha, wanted)
            except GitError:
                pass
        for change in shown:
            own = change.hunks if change.hunks is not None else by_path.get(change.path, [])
            found = list(own[:hunks_per_file])
            report.files.append(ChangedFile(commit.info, change.path, change.added, change.deleted, found))
    return report

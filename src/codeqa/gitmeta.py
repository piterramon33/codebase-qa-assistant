"""Thin wrappers over the git command line. Nothing here writes to the repository."""

from __future__ import annotations

import re
import subprocess
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

from .models import CommitInfo

_HEADER = "%x01%H%x1f%cI%x1f%an%x1f%s"
_HUNK = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@")


class GitError(RuntimeError):
    pass


@dataclass(frozen=True)
class Hunk:
    start_line: int  # in the file as of the commit
    end_line: int
    text: str
    added: int = 0
    deleted: int = 0


@dataclass(frozen=True)
class FileChange:
    path: str
    added: int
    deleted: int
    hunks: tuple[Hunk, ...] | None = None  # filled only when following a line range


@dataclass
class CommitChange:
    info: CommitInfo
    files: list[FileChange] = field(default_factory=list)


def git(repo: Path | str, *args: str, check: bool = True) -> str:
    command = ["git", "-c", "core.quotepath=off", "-C", str(repo), *args]
    try:
        proc = subprocess.run(command, capture_output=True)
    except FileNotFoundError as exc:
        raise GitError("git is not installed or not on PATH") from exc
    if check and proc.returncode != 0:
        raise GitError(proc.stderr.decode("utf-8", "replace").strip() or f"git {args[0]} failed")
    return proc.stdout.decode("utf-8", "replace")


def repo_root(path: Path | str) -> Path | None:
    """Top-level directory of the git work tree containing ``path``, or None."""
    try:
        out = git(path, "rev-parse", "--show-toplevel").strip()
    except GitError:
        return None
    return Path(out) if out else None


def head_sha(repo: Path | str) -> str:
    """Current commit, or "" for a repository with no commits yet."""
    try:
        return git(repo, "rev-parse", "--verify", "HEAD").strip()
    except GitError:
        return ""


def commit_exists(repo: Path | str, sha: str) -> bool:
    if not sha:
        return False
    try:
        git(repo, "cat-file", "-e", f"{sha}^{{commit}}")
    except GitError:
        return False
    return True


def list_files(repo: Path | str) -> list[str]:
    """Tracked files plus untracked files that are not ignored."""
    out = git(repo, "ls-files", "-co", "--exclude-standard", "-z")
    return sorted({path for path in out.split("\0") if path})


def changed_paths(repo: Path | str, old: str, new: str) -> set[str]:
    """Every path touched between two commits; a rename contributes both names."""
    out = git(repo, "diff", "--name-status", "-M", "-z", old, new)
    fields = [f for f in out.split("\0") if f]
    paths: set[str] = set()
    index = 0
    while index < len(fields):
        status = fields[index]
        count = 2 if status[:1] in ("R", "C") else 1
        paths.update(fields[index + 1 : index + 1 + count])
        index += 1 + count
    return paths


def dirty_paths(repo: Path | str) -> set[str]:
    """Paths with uncommitted changes, including untracked files."""
    out = git(repo, "status", "--porcelain", "-z", "--untracked-files=all")
    fields = out.split("\0")
    paths: set[str] = set()
    index = 0
    while index < len(fields):
        entry = fields[index]
        index += 1
        if len(entry) < 4:
            continue
        paths.add(entry[3:])
        if entry[0] in ("R", "C"):  # the next field is the path it was renamed from
            if index < len(fields) and fields[index]:
                paths.add(fields[index])
            index += 1
    return paths


def _parse_header(line: str) -> CommitInfo:
    sha, date, author, subject = (line[1:].split("\x1f") + ["", "", "", ""])[:4]
    return CommitInfo(sha=sha, date=date, author=author, subject=subject)


def last_commits(repo: Path | str, paths: Iterable[str] | None = None) -> dict[str, CommitInfo]:
    """The most recent commit touching each path, from a single ``git log`` pass."""
    wanted = set(paths) if paths is not None else None
    if wanted is not None and not wanted:
        return {}
    command = ["git", "-c", "core.quotepath=off", "-C", str(repo), "log", f"--format={_HEADER}"]
    command += ["--name-only", "--no-renames"]
    if wanted is not None and len(wanted) <= 200:
        command += ["--", *sorted(wanted)]
    found: dict[str, CommitInfo] = {}
    proc = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    assert proc.stdout is not None
    current = CommitInfo()
    try:
        for raw in proc.stdout:
            line = raw.decode("utf-8", "replace").rstrip("\r\n")
            if line.startswith("\x01"):
                current = _parse_header(line)
            elif line and line not in found and (wanted is None or line in wanted):
                found[line] = current
                if wanted is not None and len(found) == len(wanted):
                    break
    finally:
        proc.stdout.close()
        proc.kill()
        proc.wait()
    return found


def log_commits(
    repo: Path | str,
    *,
    since: str | None = None,
    max_count: int | None = None,
    paths: Iterable[str] | None = None,
    line_range: tuple[str, int, int] | None = None,
) -> list[CommitChange]:
    """Commits newest first with per-file line counts.

    ``line_range`` is ``(path, start, end)`` and follows that range through history
    (``git log -L``). Each commit's hunk then spans the range as it stood in that commit,
    and shows only what changed inside it.
    """
    args = ["log", f"--format={_HEADER}"]
    if since:
        args.append(f"--since={since}")
    if max_count:
        args += ["-n", str(max_count)]
    if line_range is not None:
        path, start, end = line_range
        args += ["--src-prefix=a/", "--dst-prefix=b/", f"-L{start},{end}:{path}"]
        return _range_history(git(repo, *args))
    args += ["--numstat", "--no-renames"]
    if paths:
        args += ["--", *paths]
    commits: list[CommitChange] = []
    for line in git(repo, *args).split("\n"):
        if line.startswith("\x01"):
            commits.append(CommitChange(_parse_header(line)))
        elif commits and line.count("\t") >= 2:
            added, deleted, path = line.split("\t", 2)
            commits[-1].files.append(
                FileChange(path, int(added) if added.isdigit() else 0, int(deleted) if deleted.isdigit() else 0)
            )
    return commits


def _range_history(out: str) -> list[CommitChange]:
    """Parse ``git log -L``: a header line per commit followed by the diff of the range."""
    blocks: list[tuple[str, list[str]]] = []
    for line in out.split("\n"):
        if line.startswith("\x01"):
            blocks.append((line, []))
        elif blocks:
            blocks[-1][1].append(line)
    commits = []
    for header, body in blocks:
        commit = CommitChange(_parse_header(header))
        for path, found in _parse_diff(body).items():  # the path as of that commit
            added = sum(hunk.added for hunk in found)
            deleted = sum(hunk.deleted for hunk in found)
            commit.files.append(FileChange(path, added, deleted, tuple(found)))
        commits.append(commit)
    return commits


def hunks(
    repo: Path | str, sha: str, paths: Iterable[str] | None = None, max_lines: int = 40
) -> dict[str, list[Hunk]]:
    """Added or modified line ranges per file in commit ``sha``, with the diff text.

    One ``git show`` covers every requested file of the commit. Files without lines on the
    new side (deletions, binaries) are left out.
    """
    args = ["show", "--format=", "--unified=0", "--no-renames", "--src-prefix=a/", "--dst-prefix=b/", sha]
    if paths:
        args += ["--", *paths]
    return _parse_diff(git(repo, *args).split("\n"), max_lines)


def _parse_diff(lines: Iterable[str], max_lines: int = 40) -> dict[str, list[Hunk]]:
    """Hunks per new-side path from a unified diff produced with ``a/`` and ``b/`` prefixes."""
    result: dict[str, list[Hunk]] = {}
    path = ""
    start = count = 0
    body: list[str] = []

    def flush() -> None:
        if path and count > 0:
            text = "\n".join(body[:max_lines])
            if len(body) > max_lines:
                text += f"\n... ({len(body) - max_lines} more diff lines)"
            added = sum(line.startswith("+") for line in body)
            result.setdefault(path, []).append(Hunk(start, start + count - 1, text, added, len(body) - added))

    for line in lines:
        if line.startswith("diff --git "):
            flush()
            path, start, count, body = "", 0, 0, []
        elif match := _HUNK.match(line):
            flush()
            start = int(match.group(1))
            count = int(match.group(2)) if match.group(2) is not None else 1
            body = []
        elif start:  # inside a hunk, where "+++" and "---" are ordinary changed lines
            if line[:1] in ("+", "-"):
                body.append(line.rstrip("\r"))
        elif line.startswith("+++ b/"):
            path = line[6:].rstrip("\r\t")  # git appends a tab to names containing spaces
    flush()
    return result

"""Turn retrieved evidence into an answer with ``path:start-end`` references, and check
every reference in the answer against the repository and the evidence it was given.
"""

from __future__ import annotations

import os
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol
from urllib.parse import urlparse

from . import gitmeta
from .changes import ChangeReport
from .models import Citation, Hit, clean_path
from .store import Store

DEFAULT_MODEL = "claude-opus-5-5"
# Google serves Gemini through an endpoint that speaks the OpenAI protocol.
GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
GEMINI_MODEL = "gemini-3.5-flash-lite"

SYSTEM_PROMPT = """\
You answer questions about a code repository for a developer who is working in it.

Each request carries evidence retrieved from that repository: code chunks labelled with \
their file path, line range, symbol and last commit, or, for questions about history, \
commits with the diff hunks they introduced. Code lines are prefixed with their line \
number in the file. The evidence is everything you know about this repository; you have \
not seen the rest of it.

The developer will open the files and lines you point to, so a wrong reference costs \
them more than a missing one. Ground every statement about the code in the evidence and \
attach a reference written as `path:start-end`, using the line numbers shown. Point at \
the narrowest range that supports the statement rather than a whole block. For history \
answers, reference the commit as `path:start-end@sha` with the short sha shown.

The numbers in square brackets that label the blocks only tell the blocks apart. Never \
cite a block by its number (not `[3]`, not `[3:10-20]`) and never give a bare file name \
where a reference belongs: write the full `path:start-end` every time.

Some blocks are neighbours rather than direct matches. "imports of" blocks show what a \
file depends on. "calls X (name match)" blocks were found by matching the name alone, so \
they may call a different function with the same name; check the code in the block \
before you describe it as a caller.

If the evidence does not contain the answer, say what is missing and which of the shown \
files looks closest. Do not fill gaps from general knowledge of how such code is usually \
written.

Lead with the direct answer in a sentence or two, then the supporting detail. Keep it \
brief: the references carry the detail."""

_CITATION = re.compile(
    r"(?<![\w/.\\-])(?P<path>[\w.\\/-]*\w\.\w+|[\w\\/-]*[Dd]ockerfile|[\w\\/-]*[Mm]akefile)"
    r"(?::(?P<start>\d+)(?:\s*[-–]\s*(?P<end>\d+))?)?"
    r"(?:@(?P<sha>[0-9a-f]{7,40}))?"
)


class AnswerUnavailable(RuntimeError):
    """The language model could not be reached; the caller falls back to extractive answers."""


@dataclass(frozen=True)
class Evidence:
    path: str
    start_line: int  # 0 for a whole-file entry (a deleted or binary file in a commit)
    end_line: int
    title: str
    body: str
    sha: str = ""
    relation: str = ""

    @property
    def ref(self) -> str:
        base = f"{self.path}:{self.start_line}-{self.end_line}" if self.start_line else self.path
        return f"{base}@{self.sha[:8]}" if self.sha else base


def _numbered(text: str, first_line: int) -> str:
    return "\n".join(f"{first_line + i:>5} | {line}" for i, line in enumerate(text.split("\n")))


def evidence_from_hits(hits: Sequence[Hit]) -> list[Evidence]:
    evidence = []
    for hit in hits:
        chunk = hit.chunk
        label = f"{chunk.kind} {chunk.symbol}".strip()
        if chunk.part:
            label += f" (part {chunk.part + 1})"
        if hit.commit.sha:
            label += f"; last commit {hit.commit.short} {hit.commit.date[:10]} {hit.commit.subject}"
        evidence.append(
            Evidence(
                chunk.path, chunk.start_line, chunk.end_line, label,
                _numbered(chunk.text, chunk.start_line), relation=hit.relation,
            )  # fmt: skip
        )
    return evidence


def evidence_from_changes(report: ChangeReport) -> list[Evidence]:
    evidence = []
    for changed in report.files:
        info = changed.commit
        title = (
            f"commit {info.short} {info.date[:10]} {info.author}: {info.subject} "
            f"(+{changed.added}/-{changed.deleted})"
        )
        if not changed.hunks:
            evidence.append(Evidence(changed.path, 0, 0, title, "(no added lines to show)", sha=info.sha))
        for hunk in changed.hunks:
            evidence.append(
                Evidence(changed.path, hunk.start_line, hunk.end_line, title, hunk.text, sha=info.sha)
            )
    return evidence


def render_evidence(evidence: Sequence[Evidence]) -> str:
    blocks = []
    for number, item in enumerate(evidence, start=1):
        relation = f" [neighbour: {item.relation}]" if item.relation else ""
        blocks.append(f"[{number}] {item.ref} - {item.title}{relation}\n{item.body}")
    return "\n\n".join(blocks)


class Answerer(Protocol):
    name: str

    def answer(self, question: str, evidence: Sequence[Evidence], kind: str) -> str: ...


class ExtractiveAnswerer:
    """No language model: lists the best evidence with references instead of writing prose."""

    name = "extractive"

    def answer(self, question: str, evidence: Sequence[Evidence], kind: str) -> str:
        if not evidence:
            return "Nothing in the index matched this question."
        if kind == "changes":
            return self._changes(evidence)
        direct = [item for item in evidence if not item.relation]
        related = [item for item in evidence if item.relation]
        lines = ["Most relevant code (no language model configured, so this is a ranked listing):", ""]
        for number, item in enumerate(direct, start=1):
            lines.append(f"{number}. `{item.ref}` - {item.title}")
            if number <= 3:
                preview = [row for row in item.body.split("\n") if row.split("|", 1)[-1].strip()][:6]
                lines += [f"       {row}" for row in preview]
        if related:
            lines += ["", "Related:"]
            lines += [f"- `{item.ref}` - {item.relation}" for item in related]
        return "\n".join(lines)

    @staticmethod
    def _changes(evidence: Sequence[Evidence]) -> str:
        lines = ["Changes found in git history (newest first):", ""]
        current = ""
        for item in evidence:
            if item.title != current:
                current = item.title
                lines.append(f"- {item.title}")
            lines.append(f"    `{item.ref}`")
        return "\n".join(lines)


def _request_content(question: str, evidence: Sequence[Evidence], kind: str) -> str:
    subject = "commits and diff hunks" if kind == "changes" else "code"
    return f"<evidence kind=\"{subject}\">\n{render_evidence(evidence)}\n</evidence>\n\nQuestion: {question}"


@dataclass(frozen=True)
class CompatibleSettings:
    """An endpoint that speaks the OpenAI chat protocol: Gemini, OpenAI, OpenRouter, a local server."""

    api_key: str = field(repr=False)  # never printed, not even in a traceback
    base_url: str
    model: str


def compatible_settings(env: Mapping[str, str]) -> CompatibleSettings | None:
    """Read ``LLM_API_KEY`` + ``LLM_BASE_URL`` + ``LLM_MODEL``, or just ``GEMINI_API_KEY``.

    ``OPENAI_API_KEY`` is deliberately not picked up: code is only ever sent to an
    endpoint the user named for this tool.
    """
    if key := env.get("LLM_API_KEY"):
        base_url, model = env.get("LLM_BASE_URL"), env.get("LLM_MODEL")
        if not base_url or not model:
            raise ValueError("LLM_API_KEY also needs LLM_BASE_URL and LLM_MODEL")
        return CompatibleSettings(key, base_url, model)
    if key := env.get("GEMINI_API_KEY"):
        return CompatibleSettings(key, GEMINI_BASE_URL, env.get("LLM_MODEL") or GEMINI_MODEL)
    return None


class OpenAICompatibleAnswerer:
    def __init__(self, settings: CompatibleSettings) -> None:
        try:
            import openai
        except ImportError as exc:
            raise AnswerUnavailable("the 'llm' extra is not installed: pip install 'codeqa[llm]'") from exc
        self._openai = openai
        self._api_key = settings.api_key
        # The SDK retries rate limits and server errors, waiting as long as the server asks.
        self._client = openai.OpenAI(api_key=settings.api_key, base_url=settings.base_url, timeout=90, max_retries=5)
        self.model = settings.model
        gemini = urlparse(settings.base_url).hostname == urlparse(GEMINI_BASE_URL).hostname
        self.name = f"{'gemini' if gemini else 'openai-compatible'}:{self.model}"

    def answer(self, question: str, evidence: Sequence[Evidence], kind: str) -> str:
        openai = self._openai
        try:
            response = self._client.chat.completions.create(
                model=self.model,
                max_tokens=8000,  # room for models that reason before they answer
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": _request_content(question, evidence, kind)},
                ],
            )
        except openai.AuthenticationError as exc:
            raise AnswerUnavailable("the endpoint rejected the API key") from exc
        except openai.RateLimitError as exc:
            raise AnswerUnavailable("API rate limit reached") from exc
        except openai.APIStatusError as exc:
            detail = str(exc.message).replace(self._api_key, "***")[:300]
            raise AnswerUnavailable(f"API error {exc.status_code}: {detail}") from exc
        except openai.APIConnectionError as exc:
            raise AnswerUnavailable("could not reach the API") from exc
        except openai.OpenAIError as exc:
            raise AnswerUnavailable(str(exc).replace(self._api_key, "***")[:300]) from exc
        choice = response.choices[0] if response.choices else None
        finish = choice.finish_reason if choice else None
        text = (choice.message.content or "").strip() if choice else ""
        if finish == "content_filter":
            raise AnswerUnavailable("the model declined to answer this question")
        if not text:
            raise AnswerUnavailable(f"the model returned no text (finish reason: {finish})")
        if finish == "length":
            text += "\n\n(The answer was cut off at the token limit.)"
        return text


class ClaudeAnswerer:
    def __init__(self, model: str | None = None, effort: str = "medium") -> None:
        try:
            import anthropic
        except ImportError as exc:
            raise AnswerUnavailable("the 'llm' extra is not installed: pip install 'codeqa[llm]'") from exc
        self._anthropic = anthropic
        self._client = anthropic.Anthropic()
        self.model = model or os.environ.get("CODEQA_MODEL") or DEFAULT_MODEL
        self.effort = effort
        self.name = f"claude:{self.model}"

    def answer(self, question: str, evidence: Sequence[Evidence], kind: str) -> str:
        anthropic = self._anthropic
        content = _request_content(question, evidence, kind)
        try:
            # A request the model declines for safety reasons is re-run on a fallback model.
            response = self._client.beta.messages.create(
                model=self.model,
                max_tokens=16000,
                system=SYSTEM_PROMPT,
                output_config={"effort": self.effort},
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
                messages=[{"role": "user", "content": content}],
            )
        except anthropic.AuthenticationError as exc:
            raise AnswerUnavailable("Claude rejected the credentials; check ANTHROPIC_API_KEY") from exc
        except anthropic.RateLimitError as exc:
            raise AnswerUnavailable("Claude API rate limit reached") from exc
        except anthropic.APIStatusError as exc:
            raise AnswerUnavailable(f"Claude API error {exc.status_code}: {exc.message}") from exc
        except anthropic.APIConnectionError as exc:
            raise AnswerUnavailable("could not reach the Claude API") from exc
        except anthropic.AnthropicError as exc:
            raise AnswerUnavailable(str(exc)) from exc
        except TypeError as exc:  # how the SDK reports that it found no credentials at all
            if "authentication method" not in str(exc):
                raise
            raise AnswerUnavailable("no Claude credentials; set ANTHROPIC_API_KEY") from exc
        if response.stop_reason == "refusal":
            raise AnswerUnavailable("the model declined to answer this question")
        text = "".join(block.text for block in response.content if block.type == "text").strip()
        if not text:
            raise AnswerUnavailable(f"the model returned no text (stop reason: {response.stop_reason})")
        return text


PROVIDERS = ("auto", "claude", "compatible")


def default_answerer(use_llm: bool = True, provider: str = "auto") -> Answerer:
    """Pick who writes the answer.

    ``auto``: Claude when ``ANTHROPIC_API_KEY`` is set, else the endpoint named by ``LLM_*``
    or ``GEMINI_API_KEY``, else whatever credentials the Claude SDK finds on its own.
    ``claude`` and ``compatible`` force one of them and fail instead of switching silently,
    which is what a measurement needs.
    """
    if not use_llm:
        return ExtractiveAnswerer()
    try:
        if provider == "compatible" or (
            provider == "auto" and not os.environ.get("ANTHROPIC_API_KEY") and compatible_settings(os.environ)
        ):
            settings = compatible_settings(os.environ)
            if not settings:
                raise ValueError("--provider compatible needs GEMINI_API_KEY, or LLM_API_KEY with LLM_BASE_URL and LLM_MODEL")
            return OpenAICompatibleAnswerer(settings)
        if provider == "claude":
            return ClaudeAnswerer()
    except AnswerUnavailable as exc:
        raise ValueError(str(exc)) from exc  # asked for it by name: say so, do not switch silently
    try:
        return ClaudeAnswerer()
    except Exception:  # SDK missing or no credentials resolvable at construction time
        return ExtractiveAnswerer()


# --- reference checking ------------------------------------------------------------------


def _covered(start: int, end: int, ranges: Sequence[tuple[int, int]]) -> bool:
    """True when every line in ``start..end`` lies inside the union of ``ranges``."""
    line = start
    for lo, hi in sorted(ranges):
        if lo <= line <= hi:
            line = hi + 1
        if line > end:
            return True
    return line > end


def check_citations(
    text: str, evidence: Sequence[Evidence], store: Store, repo: Path | None = None
) -> list[Citation]:
    """Find every ``path:lines`` reference in ``text`` and verify it.

    ``valid`` means the file exists and has those lines (at the cited commit when a sha
    is given). ``grounded`` means the lines were part of the evidence the answer saw.
    """
    known = set(store.paths())
    by_basename: dict[str, list[str]] = {}
    for path in known:
        by_basename.setdefault(path.rsplit("/", 1)[-1], []).append(path)
    citations: list[Citation] = []
    seen: set[tuple] = set()
    for match in _CITATION.finditer(text):
        if match.group("start") is None and match.group("sha") is None:
            continue  # a bare file name is a mention, not a reference
        path = clean_path(match.group("path"))
        if path not in known and len(by_basename.get(path, [])) == 1:
            path = by_basename[path][0]
        start = int(match.group("start") or 0)
        end = int(match.group("end") or start)
        sha = match.group("sha") or ""
        key = (path, start, end, sha)
        if key in seen:
            continue
        seen.add(key)

        related = [
            item for item in evidence
            if item.path == path and (not sha or item.sha.startswith(sha)) and bool(sha) == bool(item.sha)
        ]  # fmt: skip
        ranges = [(item.start_line, item.end_line) for item in related if item.start_line]
        problem = ""
        if start and end < start:
            problem = "end line is before start line"
        elif sha and related and (not start or _covered(start, end, ranges)):
            pass  # these lines came from git for this very commit; no second lookup is needed
        elif sha:
            problem = _check_at_commit(repo, sha, path, end, bool(related))
        elif path not in known:
            problem = "file is not in the index"
        elif end > (store.line_count(path) or 0):
            problem = f"file has only {store.line_count(path)} lines"
        valid = not problem
        grounded = valid and bool(related) and (not start or _covered(start, end, ranges))
        if valid and not grounded:
            problem = "not part of the evidence given to the answerer"
        citations.append(Citation(path, start, end, sha, valid, grounded, problem))
    return citations


def _check_at_commit(repo: Path | None, sha: str, path: str, end: int, in_evidence: bool) -> str:
    if repo is None:
        return "" if in_evidence else "commit cannot be checked without a repository"
    if not gitmeta.commit_exists(repo, sha):
        return f"commit {sha} does not exist"
    try:
        content = gitmeta.git(repo, "show", f"{sha}:{path}")
    except gitmeta.GitError:
        # A file the commit deleted has no content at that commit; that is still a real reference.
        return "" if in_evidence and not end else f"{path} does not exist at {sha}"
    line_count = content.count("\n") + (0 if content.endswith("\n") or not content else 1)
    if end > line_count:
        return f"{path} has only {line_count} lines at {sha}"
    return ""

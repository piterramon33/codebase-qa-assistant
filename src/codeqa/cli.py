"""Command line: ``codeqa index | ask | status | eval | serve``."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from . import gitmeta
from .answer import PROVIDERS, default_answerer
from .chunking import STRATEGIES
from .embeddings import load_embedder
from .evaluate import format_report, load_questions, run_eval
from .indexer import CodeIndex
from .pipeline import Assistant


def _repo(args: argparse.Namespace) -> Path:
    path = Path(args.repo).resolve()
    if not path.is_dir():
        raise SystemExit(f"Not a directory: {path}")
    return gitmeta.repo_root(path) or path


def _open(args: argparse.Namespace, strategy: str | None = None, embed: bool = True) -> CodeIndex:
    try:
        embedder = load_embedder(args.embedder) if embed else None
    except RuntimeError as exc:
        raise SystemExit(str(exc)) from exc
    return CodeIndex(_repo(args), embedder=embedder, strategy=strategy or args.strategy, index_dir=args.index_dir)


def cmd_index(args: argparse.Namespace) -> int:
    with _open(args) as index:
        report = index.update(full=args.full)
        print(report.summary())
        print(f"Index: {index.index_dir}")
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    with _open(args, embed=False) as index:  # reading the store needs no embedding model
        store = index.store
        if not store.get_meta("chunker_version"):
            print(f"No index yet for {index.repo}. Run: codeqa index --repo \"{index.repo}\"")
            return 1
        stats = store.stats()
        head = gitmeta.head_sha(index.repo) if index.is_git else ""
        indexed = store.get_meta("indexed_sha")
        print(f"Repository : {index.repo}" + ("" if index.is_git else "  (not a git repository)"))
        print(f"Index      : {index.index_dir}")
        print(f"Strategy   : {store.get_meta('strategy')}   Embedder: {store.get_meta('embedder')}")
        print(f"Indexed at : {store.get_meta('indexed_at')}   commit {indexed[:8] or 'none'}")
        if index.is_git:
            print(f"HEAD       : {head[:8] or 'none'}  " + ("(index is current)" if head == indexed else "(index is behind)"))
        print(f"Contents   : {stats['chunks']} chunks, {stats['symbols']} symbols, {stats['files']} files")
        skipped = store.skipped()
        if skipped:
            print(f"Skipped    : {len(skipped)} files")
            for path, reason in list(skipped.items())[: args.show_skipped]:
                print(f"  {path}: {reason}")
    return 0


PROVIDER_HELP = (
    "who writes the answer: auto (Claude if ANTHROPIC_API_KEY is set, else Gemini/LLM_*), "
    "claude, or compatible (Gemini or LLM_*, whatever else is set); a named provider never falls back to another"
)
ENV_FILE_KEYS = ("ANTHROPIC_API_KEY", "GEMINI_API_KEY", "LLM_API_KEY", "LLM_BASE_URL", "LLM_MODEL")


def load_env_file(path: str) -> None:
    """Set the language-model settings found in a ``KEY=value`` file.

    Only the names in ``ENV_FILE_KEYS`` are read, and variables already set win.
    """
    try:
        lines = Path(path).read_text(encoding="utf-8-sig").splitlines()
    except OSError as exc:
        raise SystemExit(f"Cannot read {path}: {exc.strerror}") from exc
    for line in lines:
        name, separator, value = line.partition("=")
        name = name.strip().removeprefix("export ").strip()
        value = value.strip()
        if len(value) > 1 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        if separator and value and name in ENV_FILE_KEYS:
            os.environ.setdefault(name, value)


def _answerer(args: argparse.Namespace):
    if args.env_file:
        load_env_file(args.env_file)
    try:
        return default_answerer(use_llm=not args.no_llm, provider=args.provider)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc


def cmd_ask(args: argparse.Namespace) -> int:
    answerer = _answerer(args)
    with _open(args) as index:
        if not args.no_update:
            report = index.update()
            if report.mode != "up-to-date":
                print(report.summary(), file=sys.stderr)
        assistant = Assistant(index, answerer)
        answer = assistant.ask(" ".join(args.question), k=args.k)
    if args.json:
        payload = {
            "question": answer.question,
            "kind": answer.kind,
            "answerer": answer.answerer,
            "answer": answer.text,
            "citations": [{"ref": c.ref, "valid": c.valid, "grounded": c.grounded, "problem": c.problem} for c in answer.citations],
            "hits": [{"ref": h.chunk.ref, "symbol": h.chunk.symbol, "kind": h.chunk.kind, "relation": h.relation, "score": round(h.score, 4), "sources": h.sources, "last_commit": h.commit.short} for h in answer.hits],
            "timings_ms": {key: round(value, 1) for key, value in answer.timings_ms.items()},
        }  # fmt: skip
        print(json.dumps(payload, indent=2))
        return 0
    print(answer.text)
    bad = [c for c in answer.citations if not c.grounded]
    print(f"\nReferences: {len(answer.citations) - len(bad)} of {len(answer.citations)} verified against the repository.")
    for citation in bad:
        print(f"  unverified: {citation.ref} ({citation.problem})")
    if args.show_evidence and answer.hits:
        print("\nRetrieved:")
        for hit in answer.hits:
            how = hit.relation or ", ".join(f"{name}#{rank}" for name, rank in hit.sources.items())
            print(f"  {hit.chunk.ref}  {hit.chunk.kind} {hit.chunk.symbol}  [{how}]")
    timings = answer.timings_ms
    print(f"\n[{answer.kind} | {answer.answerer} | retrieve {timings['retrieve']:.0f} ms, total {timings['total']:.0f} ms]")
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    questions = load_questions(args.questions)
    answerer = _answerer(args)
    results: dict[str, dict] = {}
    for strategy in STRATEGIES if args.compare else (args.strategy,):
        with _open(args, strategy) as index:
            report = index.update(full=True)
            print(f"[{strategy}] {report.summary()}", file=sys.stderr)

            def progress(row: dict, strategy: str = strategy) -> None:
                print(f"[{strategy}] {row['id']} answered by {row['answerer']}", file=sys.stderr, flush=True)

            result = run_eval(Assistant(index, answerer), questions, k=args.k, pause=args.pause, on_row=progress)
            result["summary"]["index_seconds"] = round(report.seconds, 2)
            result["summary"]["chunks"] = report.total_chunks
            results[strategy] = result
    print(format_report(results))
    if answerer.name != "extractive":
        for strategy, result in results.items():
            fallbacks = [row["id"] for row in result["rows"] if row["answerer"] != answerer.name]
            if fallbacks:
                print(f"\nWARNING ({strategy}): {answerer.name} did not answer: {', '.join(fallbacks)}")
    if args.out:
        Path(args.out).write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"\nFull results: {args.out}")
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    from .mcp_server import Workspace, WorkspaceError, serve  # keeps the mcp package optional

    try:
        serve(
            Workspace(
                args.repo,
                strategy=args.strategy,
                embedder=args.embedder,
                index_dir=args.index_dir,
                refresh_seconds=args.refresh_seconds,
            )
        )
    except WorkspaceError as exc:
        raise SystemExit(str(exc)) from exc
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="codeqa", description="Ask questions about a code repository.")
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--repo", default=".", help="repository to work on (default: current directory)")
    common.add_argument("--strategy", choices=STRATEGIES, default="function", help="chunking strategy")
    common.add_argument(
        "--embedder",
        default=os.environ.get("CODEQA_EMBEDDER"),
        help="fastembed model name, 'hash' (offline stand-in) or 'none' (BM25 only)",
    )
    common.add_argument("--index-dir", default=None, help="where to keep the index (default: ~/.codeqa)")
    sub = parser.add_subparsers(dest="command", required=True)

    index = sub.add_parser("index", parents=[common], help="build or update the index")
    index.add_argument("--full", action="store_true", help="rebuild from scratch")
    index.set_defaults(run=cmd_index)

    status = sub.add_parser("status", parents=[common], help="show what is indexed")
    status.add_argument("--show-skipped", type=int, default=10, metavar="N")
    status.set_defaults(run=cmd_status)

    ask = sub.add_parser("ask", parents=[common], help="ask a question")
    ask.add_argument("question", nargs="+")
    ask.add_argument("-k", type=int, default=8, help="chunks to retrieve")
    ask.add_argument("--no-llm", action="store_true", help="list evidence instead of calling a language model")
    ask.add_argument("--env-file", help="read the model settings (e.g. GEMINI_API_KEY) from this file")
    ask.add_argument("--provider", choices=PROVIDERS, default="auto", help=PROVIDER_HELP)
    ask.add_argument("--no-update", action="store_true", help="do not refresh the index first")
    ask.add_argument("--show-evidence", action="store_true", help="list retrieved chunks and why")
    ask.add_argument("--json", action="store_true")
    ask.set_defaults(run=cmd_ask)

    evaluate = sub.add_parser("eval", parents=[common], help="score a question set")
    evaluate.add_argument("--questions", required=True, help="JSON file of questions with gold answers")
    evaluate.add_argument("-k", type=int, default=5)
    evaluate.add_argument("--compare", action="store_true", help="run function and fixed-size chunking side by side")
    evaluate.add_argument("--no-llm", action="store_true")
    evaluate.add_argument("--env-file", help="read the model settings (e.g. GEMINI_API_KEY) from this file")
    evaluate.add_argument("--provider", choices=PROVIDERS, default="auto", help=PROVIDER_HELP)
    evaluate.add_argument("--pause", type=float, default=0.0, metavar="S", help="wait between questions (rate limits)")
    evaluate.add_argument("--out", help="write per-question results as JSON")
    evaluate.set_defaults(run=cmd_eval)

    serve = sub.add_parser(
        "serve",
        parents=[common],
        help="serve the index to MCP clients (Claude Code, Claude Desktop) over stdio",
        description=(
            "Run an MCP server for one repository. It returns code and history as evidence and calls no "
            "language model. Index the repository first with `codeqa index`, or the first tool call builds it."
        ),
    )
    serve.add_argument(
        "--refresh-seconds",
        type=float,
        default=10.0,
        metavar="S",
        help="update the index from changed files at most this often when a tool is used; 0 turns it off (default 10)",
    )
    serve.set_defaults(run=cmd_serve)
    return parser


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    args = build_parser().parse_args(argv)
    try:
        return args.run(args)
    except gitmeta.GitError as exc:
        print(f"git error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

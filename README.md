# codeqa

Ask questions about a code repository and get answers that point at files and lines:
where a feature is implemented, how a function is used, and what changed recently.

```text
$ codeqa ask "where are the keyword and dense rankings fused?" --repo path/to/repo
```

Everything runs locally except the optional call to a language model that writes the
answer: Claude, Gemini, or any endpoint that speaks the OpenAI chat protocol. Without an
API key the assistant still works: it returns the ranked code with references instead of
prose.

## Quick start

Needs Python 3.11 or later (developed and tested on 3.13) and git.

```bash
uv sync --python 3.13 --extra dev --extra llm
uv run codeqa index --repo path/to/repo      # first run builds the index
uv run codeqa ask "how does the retry logic work?" --repo path/to/repo
uv run codeqa ask "what changed in the last 3 commits?" --repo path/to/repo
uv run codeqa status --repo path/to/repo
```

With pip: `pip install -e ".[dev,llm]"`, then call `codeqa` directly.

`codeqa ask` refreshes the index before answering, so there is no separate update step.
For written answers set one of these, or put it in a file and pass `--env-file`:

| Model | Variables |
|---|---|
| Claude | `ANTHROPIC_API_KEY` (wins if several are set) |
| Gemini | `GEMINI_API_KEY`, optionally `LLM_MODEL` (default `gemini-3.5-flash-lite`) |
| Other OpenAI-compatible endpoint | `LLM_API_KEY`, `LLM_BASE_URL`, `LLM_MODEL` |

With a key set, the retrieved code is sent to that provider; add `--no-llm` to keep
everything local. `OPENAI_API_KEY` is not read, so a key meant for another tool never
receives your code. Files git ignores are never indexed, but untracked files that are not
ignored are, so keep secrets in ignored files.

The first run downloads the embedding model (`BAAI/bge-small-en-v1.5`, about 67 MB) from
Hugging Face. If that download stalls, set `HF_HUB_DISABLE_XET=1` and retry, or use
`--embedder hash` (offline, lexical only) or `--embedder none` (BM25 only).

## How it works

1. **Parse and chunk by definition.** tree-sitter parses Python, JavaScript, TypeScript,
   TSX, Go, Java and Rust. Each function, method and class header becomes one chunk.
   Lines no definition claims (imports, constants, script code) become `module` chunks, so
   every non-blank line is covered, once, except where the windows of an oversized
   definition overlap. Markdown is split by heading; other text files fall back to line
   windows. See `src/codeqa/chunking.py`.
2. **Metadata.** Every chunk carries its path, language, kind, qualified symbol name
   (`Class.method`) and exact line range. The last commit of each file comes from a single
   `git log` pass (`src/codeqa/gitmeta.py`).
3. **Two indexes.** Chunks are embedded into a local Qdrant collection and tokenized for
   BM25. The tokenizer keeps identifiers whole and also splits `camelCase` and
   `snake_case`, so `parse_config`, `parse` and `config` all find `parse_config`.
4. **Hybrid retrieval, then neighbours.** Four rankings are fused by reciprocal rank:
   exact symbol matches, files named in the question, BM25, and dense search. Test files
   rank lower unless the question is about tests, and so do class headers with nothing
   under them unless the class is named. For the top hits the retriever then adds the
   file's import block and up to three callers.
5. **Answer with references.** The answer cites `path:start-end`. Every reference is then
   checked: the file must exist, the lines must be inside it, and they must fall inside
   the evidence the answer was given. Unverified references are listed under the answer.
6. **Incremental re-index.** The index stores the commit it was built from. An update
   reads only the files in `git diff` since that commit plus files with uncommitted edits,
   and embeds only chunks whose content is new. A test asserts that an incremental update
   produces exactly the index a fresh build would.
7. **Evaluation.** `codeqa eval` scores a question file; see below.

### "What changed" questions

Questions about history ("what changed in the last 2 commits?", "who last modified
`parse_scope`?", "what changed in src/api since 2026-11-01?") are routed to git instead of
the vector index. The scope is parsed from the question: a time window or commit count,
plus any file, directory or symbol it names. A symbol is followed through history with
`git log -L`, so the answer is about that function and not the whole file: each reference
spans the function as it stood in that commit. References take the form
`path:start-end@sha` and are checked against that commit.

### Very large files

- Lock files, `*.min.js`, source maps, binaries and files whose lines are thousands of
  characters long are skipped, with the reason recorded (`codeqa status` lists them).
- A large source file is parsed whole and still chunked by definition; size alone does
  not change how it is handled, up to 5 MB.
- A definition longer than 120 lines is split into 60-line windows that overlap by 8
  lines. Each window keeps the symbol name and its true line range.

### Function chunks versus fixed-size chunks

`--strategy fixed` indexes the same repository as plain 40-line windows. The two
strategies keep separate indexes, and `codeqa eval --compare` runs both on the same
questions.

| 30 questions, hybrid search, k = 5 | Function | Fixed |
|---|---|---|
| Correct file in top 5 | 100% | 100% |
| Correct file at rank 1 | 87% | 87% |
| Whole gold definition retrieved | **87%** | 61% |
| Mean context size (characters) | 10,773 | 14,076 |
| Full index time | 51 to 59 s | 39 to 43 s |
| Code question latency, p50 | 25 ms | 20 ms |

A fixed window often cuts a function in half, which a function chunk never does unless the
function exceeds 120 lines. Fixed windows find the right file about as often. These
figures come from one small repository and the ranking was tuned on these questions; see
[eval/RESULTS.md](eval/RESULTS.md) for the untuned first run and what was not measured.

## Use it from Claude Code or Claude Desktop (MCP)

`codeqa serve` exposes the index as tools over the Model Context Protocol, so an MCP
client can look things up in a repository while it works. The server never calls a
language model and needs no API key: it returns evidence (code with `path:start-end`
labels, commit hunks) and the client's own model writes the answer.

```bash
uv sync --python 3.13 --extra mcp          # or: pip install -e ".[mcp]"
codeqa index --repo /path/to/repo           # optional, but the first call is slow without it
claude mcp add codeqa -- codeqa serve --repo /path/to/repo
```

Use an absolute path for `--repo`: the client starts the server from its own folder. If
`codeqa` is not on the client's `PATH`, give the interpreter instead:
`claude mcp add codeqa -- /path/to/venv/python -m codeqa.cli serve --repo /path/to/repo`.
Any other MCP client takes the same command and arguments in its own configuration file.

**Startup timeout.** Claude Code gives a server 30 seconds to start, set by `MCP_TIMEOUT`
in milliseconds. The server keeps the vector libraries out of its start-up, but loading the
MCP SDK alone can pass 30 seconds on a slow or busy machine. If `/mcp` reports that
`codeqa` failed to connect, raise it (for example `MCP_TIMEOUT=600000`) and start a new
terminal.

**Model cache.** If your embedding model is cached somewhere other than the default, pass
that folder explicitly so the server finds it:
`claude mcp add codeqa -e FASTEMBED_CACHE_PATH=/path/to/cache -- codeqa serve --repo ...`

| Tool | Use it for |
|---|---|
| `search_code(query, k=8, neighbours=True)` | "Where is X implemented?": hybrid search, plus the imports and callers of the top hits |
| `find_definition(symbol)` | The whole definition of a function, method or class (`Class.method` works), with its callers; suggests the closest name when none matches |
| `what_changed(question)` | Recent commits, or the history of one symbol, with the hunks that touched it |
| `index_status()` | What is indexed, from which commit, and whether the index is current |
| `reindex(full=False)` | Re-read files now; `full=True` rebuilds the index |

Things worth knowing:

- **Freshness.** Before a call, the server re-reads the files that changed since the index
  was built, at most every `--refresh-seconds` (default 10; `0` turns it off, so only
  `reindex` updates). The tools never touch the repository, but they do update the cache
  index in `~/.codeqa` (or `--index-dir`), so they are not read-only on disk.
- **First call.** With no index yet, the first search builds it. On a 50-file repository
  that took about ten minutes on a heavily loaded laptop, and some clients give up on a
  call that slow. Run `codeqa index` once first, with the same `--strategy`, `--embedder`
  and `--index-dir` you give `serve`. `index_status` never builds anything. Even with an
  index, the first call of a session is slower than the rest: the vector libraries load then.
- **Local only.** The server speaks stdio, opens no port, and sends nothing anywhere. The
  repository is fixed by `--repo`, and no tool takes a file path. The client's model does
  see whatever code the tools return.
- **Several clients.** Each call opens and closes the index, so two windows on one
  repository do not lock each other out. A `codeqa ask` running at the same moment on the
  same index can, briefly; the tool then says so and can be retried.
- **What was checked.** The tests drive the tools in process and through a real stdio
  subprocess. A separate client also called `index_status`, `search_code`,
  `find_definition` and `what_changed` over stdio on the 50-file bodega repository used in
  the evaluation below, including a misspelt symbol and an empty query (returned as an
  error result, not a crash). `reindex` is covered by the tests only. Nothing here
  measures how good the answers a client writes from these tools are.

## Evaluation

```bash
python eval/make_eval_repo.py ../codeqa-eval-repo
codeqa eval --repo ../codeqa-eval-repo --questions eval/questions.json --compare --no-llm
```

`eval/questions.json` holds 30 questions about this project's own code: 13 "where", 10
"how", 3 "usage" and 4 "what changed". Gold answers name files and symbols; their line
ranges are read from the checkout when the evaluation runs, so they cannot go stale
silently. A question whose gold symbol no longer exists is reported and not scored.

`eval/questions-bodega.json` holds 30 more, about a second, public repository
([bodega-chatbot-mendoza](https://github.com/piterramon33/bodega-chatbot-mendoza) at commit
`5e17a43`). I wrote them after reading its code; its author did not. With Claude answering,
function chunks and fixed windows both gave 26 of 30 correct answers, and function chunks
retrieved the whole gold definition more often (90% against 57%). Details and limits are in
`eval/RESULTS.md`.

| Measure | How it is computed |
|---|---|
| Correct file found | A gold file is among the top k retrieved chunks (rank 1, top k, MRR) |
| Reference accuracy | Share of cited `path:lines` that exist, and that lie inside the given evidence |
| Answer correctness | Keyword proxy (`must_include`) in every run; for a real judgement, `eval --provider compatible` (Gemini or another endpoint) or `eval --provider claude` collects a model's answers and a person reads them (see `eval/RESULTS.md`) |
| Index time | Wall time of a full index, embeddings included |
| Latency | p50 and p95 of retrieval and of the whole question |

`python eval/benchmark.py <throwaway eval repo> <empty index dir>` measures latency for
both strategies in one warm process and times an incremental re-index.

## Configuration

| Setting | Meaning |
|---|---|
| `--embedder` / `CODEQA_EMBEDDER` | fastembed model name, `hash`, or `none` |
| `--strategy` | `function` (default) or `fixed` |
| `--index-dir` / `CODEQA_HOME` | Where indexes live. Default `~/.codeqa`, outside the repository |
| `CODEQA_MODEL` | Claude model for answers. Default `claude-opus-5-5` |
| `ANTHROPIC_API_KEY` | Written answers from Claude |
| `GEMINI_API_KEY`, or `LLM_API_KEY` + `LLM_BASE_URL` | Written answers from Gemini or a compatible endpoint; `LLM_MODEL` names the model |
| `--env-file` | Read the variables above from a file; ones already set win |

Changing the embedder, the strategy or the chunker version rebuilds the index from scratch.

## Limits

- Callers are found by name: any chunk containing `name(`. Two functions with the same
  name are not told apart, and the evidence labels these hits "name match".
- "Last commit" is per file, not per function. Ask a history question about the symbol to
  get its own history.
- A history question follows one symbol at a time; name two and only the first is traced.
- History questions are recognised by wording (English, and some Spanish). Code search
  works best in English, the language of the embedding model.
- The dense model is a general English text model. A code-specific model
  (`--embedder jinaai/jina-embeddings-v2-base-code`) is supported but much larger.
- A folder that is not a git repository can be indexed (by content hash), but history
  questions are answered from current code only.

## Tests

```bash
pytest
```

The tests build small git repositories from scripted commits and use the offline hash
embedder, so they need no network and no API key.

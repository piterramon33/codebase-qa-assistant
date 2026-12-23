# Measured results

Measured on 2026-11-30.

| | |
|---|---|
| Repository | This project's own source in six commits (`make_eval_repo.py`), 24 files |
| Questions | 30 in `questions.json`: 13 where, 10 how, 3 usage, 4 what changed |
| Machine | Intel i5-1135G7 (8 threads), 40 GB RAM, Windows 11, CPU only, Python 3.13 |
| Embedding model | `BAAI/bge-small-en-v1.5` via fastembed, stored in Qdrant local mode |
| Answerer | Extractive (no language model) for the retrieval and latency tables; `gemini-3.5-flash-lite` for the answer-correctness section below |

## Retrieval: function chunks against fixed-size chunks

k = 5. "Hybrid" is symbol + path + BM25 + dense; "BM25" runs with `--embedder none`.

| Measure | Function, hybrid | Fixed, hybrid | Function, BM25 | Fixed, BM25 |
|---|---|---|---|---|
| Correct file at rank 1 | 87% | 87% | 70% | 70% |
| Correct file in top 5 | 100% | 100% | 97% | 97% |
| Correct file MRR | 0.908 | 0.915 | 0.815 | 0.828 |
| A top-5 chunk holds the first line of the gold definition | 87% | 91% | 78% | 74% |
| A top-5 chunk holds the whole gold definition | **87%** | 61% | 78% | 52% |
| Question routed to code search or git history correctly | 100% | 100% | 100% | 100% |
| Mean context size (characters) | 10,773 | 14,076 | 10,840 | 14,042 |
| Chunks in the index | 297 | 114 | 297 | 114 |

One question is worth 3 to 4 points here, and small edits to the code between runs moved
fixed-window figures by up to 7 points. Read only large differences as real.

What the comparison shows:

- **Function chunks return whole definitions** far more often (87% against 61%) with 23%
  less context. This held in every run, and it is the difference that matters for
  answering "how does X work".
- **Finding the file shows no clear winner.** Fixed windows cover more lines each and
  there are 2.6 times fewer of them, so five results cover more of the repository.
- **Dense search earns its cost**: with function chunks it adds 17 points at rank 1.

## Index time and latency

From `benchmark.py`: one warm process, both strategies answering all 30 questions five
times in alternating order. No language-model call is involved.

| Measure | Function | Fixed |
|---|---|---|
| Full index, with embeddings (two runs) | 51 to 59 s | 39 to 43 s |
| Full index, BM25 only | 0.7 s | 0.6 s |
| Code question, p50 / p95 | 25 / 48 ms | 20 / 35 ms |
| History question, p50 / p95 (n = 20) | 208 / 326 ms | 238 / 507 ms |

| Re-index (function chunks) | Time |
|---|---|
| Nothing changed | 0.29 s |
| After a commit adding one function (1 file read, 1 chunk embedded) | 0.53 s |

History questions spend their time in git, so the difference between those two columns is
noise. One thing about them does depend on the strategy: following a single function's
history needs chunks that carry its name, which fixed windows do not. Full indexing with embeddings is sensitive to machine
load: earlier runs on this laptop ranged from 48 s to 223 s for function chunks. The
latency rows that `codeqa eval` prints run one strategy after the other, so use
`benchmark.py` to compare them. The second full-index run and the BM25-only index times
come from `codeqa eval`.

## Answer correctness with a language model

Run on 2026-12-20, on the source as it was after the Gemini answerer was added (315
function chunks, 122 fixed chunks). Both strategies answered the same 30 questions with
`gemini-3.5-flash-lite`, one run each, and I read every answer against the code of the
evaluation repository. The rubric was written down before any answer was read:

- **correct**: answers what was asked and states nothing false about the code.
- **partial**: right place or mechanism, but it misses a part of the question or has a
  minor false statement.
- **wrong**: wrong place or mechanism, a materially false claim, or "the evidence does not
  show it" when the repository does.
- **unanswered**: the model call failed and the extractive listing was shown instead.

Every answer, its grade and the reason for each grade that is not "correct" are in
[answers-gemini.json](answers-gemini.json).

| Measure | Function | Fixed |
|---|---|---|
| Correct | 24 of 30 | 24 of 28 answered |
| Partial | 5 | 3 |
| Wrong | 1 | 1 |
| Unanswered (could not reach the API) | 0 | 2 |
| Answers with at least one checkable `path:lines` reference | 22 of 30 | 20 of 28 |
| Those references that exist (file and lines) | 100% | 100% |
| Those references inside the evidence given to the model | 96% | 98% |
| Answers that cite a gold file | 70% | 70% |
| Keyword check (proxy) | 87% | 80% |
| Correct file at rank 1 / in top 5 | 83% / 100% | 90% / 97% |
| A top-5 chunk holds the whole gold definition | 87% | 61% |
| Mean context size (characters) | 10,671 | 14,092 |

What this shows:

- **Answer correctness does not clearly separate the strategies.** On the 28 questions
  both answered, fixed windows had 24 correct and function chunks 22. The two unanswered
  fixed questions were asked again on their own and both answers were correct, which makes
  26 of 30 against 24 of 30. With one run each that is too small a gap to read, and the two get different questions wrong. Fixed windows
  gave the model 32% more text per question, and for questions this direct that was enough:
  the 87% against 61% whole-definition gap in retrieval did not turn into a gap in
  correctness.
- **Each strategy's wrong answer has a cause in retrieval or indexing.** Function chunks
  missed "where are vectors written to Qdrant": the chunk holding `upsert` was not in the
  top 5, and the model said so rather than guess. Fixed windows missed "what is the commit
  history of `chunk_file`": windows carry no function names, so the assistant could not
  narrow the history to that function. The second is a real advantage of function chunks.
- **Partial grades are small slips or omissions.** One sounds plausible and is false:
  "other files are preferred over the same file" for the caller ordering, where the sort
  puts the same file first.
- **The model often cites in a form the checker cannot read.** Besides the answers with no
  reference at all (3 and 2), 5 and 6 answers cite evidence blocks by number, such as
  `[7:323-371]`. The reference figures above cover only `path:lines` references. A stricter
  instruction about the format is the obvious next change.
- **Latency was not measured cleanly.** End-to-end p50 was 17.6 s for both strategies
  (p95 53 s and 77 s). Retrieval p50 (1.4 s) and full index time (455 s and 402 s) are far
  above the table earlier in this file because both strategies ran at once, next to a test
  run, on a heavily loaded laptop. Use the `benchmark.py` figures for retrieval and index
  time.

Limits of this measurement:

- **I judged the answers, and I wrote the code.** A second reader would likely disagree
  on some "partial" grades. The grades are written out so they can be argued with.
- **One run per strategy, 30 questions.** One question is 3 points. Gemini was not run
  twice on the same question, so run-to-run variation is unknown.
- **A small, fast model.** Claude's correctness has not been measured. An earlier attempt
  picked up a Claude API key from the environment and `claude-opus-5-5` answered 7 of the
  questions before the API became unreachable, so the live call works; those answers were
  not graded.

## What these numbers do not show

- **The first two tables above use the extractive answerer.** Its keyword check (function
  90%, fixed 50% in that run) mostly says whether retrieval surfaced the expected names,
  and its references exist and lie inside the evidence by construction, because it copies
  them from the retrieved chunks. The checker that would catch an invented reference is
  covered by unit tests with scripted answers, and by the Gemini run above.
- **The ranking was tuned on these questions.** The first hybrid run scored:

  | Measure (first run) | Function | Fixed |
  |---|---|---|
  | Correct file at rank 1 | 73% | 83% |
  | Correct file in top 5 | 90% | 93% |
  | Correct file MRR | 0.811 | 0.883 |
  | A top-5 chunk holds the first line of the gold definition | 82% | 77% |
  | A top-5 chunk holds the whole gold definition | 82% | 50% |
  | Question routed correctly | 97% | 97% |

  After that run, three general rules were added: test files are down-weighted unless the
  question is about tests, "where is ..." questions are not treated as history questions,
  and a one-line class header is down-weighted unless the class is named. Bugs were also
  fixed between the runs, and the repository grew from 277 to 297 function chunks. Treat
  the final figures as optimistic for a repository the rules have not seen.
- **One small repository.** The questions were written by the author of the code. Ranking
  a file in the top 5 of 24 is much easier than in a repository with thousands.
- History questions count as "correct file" when any gold file appears among the files
  that changed.

## Reproduce

```bash
python eval/make_eval_repo.py ../codeqa-eval-repo
codeqa eval --repo ../codeqa-eval-repo --questions eval/questions.json --compare --no-llm
codeqa eval --repo ../codeqa-eval-repo --questions eval/questions.json --compare --no-llm --embedder none

# answers written by a model (put GEMINI_API_KEY or LLM_API_KEY + LLM_BASE_URL + LLM_MODEL in a file)
codeqa eval --repo ../codeqa-eval-repo --questions eval/questions.json --strategy function \
  --provider compatible --env-file ../model.env --pause 2 --out answers-function.json

# adds a commit to the repository it is given, so use a fresh copy
python eval/make_eval_repo.py ../codeqa-bench-repo
python eval/benchmark.py ../codeqa-bench-repo ../codeqa-bench-index
```

The evaluation repository is built from the current source, so figures move a little as
the code changes.

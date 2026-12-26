# Measured results

Measured on 2026-11-30.

| | |
|---|---|
| Repository | This project's own source in six commits (`make_eval_repo.py`), 24 files |
| Questions | 30 in `questions.json`: 13 where, 10 how, 3 usage, 4 what changed |
| Machine | Intel i5-1135G7 (8 threads), 40 GB RAM, Windows 11, CPU only, Python 3.13 |
| Embedding model | `BAAI/bge-small-en-v1.5` via fastembed, stored in Qdrant local mode |
| Answerer | Extractive (no language model) for the retrieval and latency tables; `gemini-3.5-flash-lite` and `claude-opus-5-5` for the answer-correctness sections below |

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

Two runs, both with `gemini-3.5-flash-lite`, both answering the same 30 questions with
both strategies, and I read every answer against the code of the evaluation repository.
The rubric was written down before any answer was read:

- **correct**: answers what was asked and states nothing false about the code.
- **partial**: right place or mechanism, but it misses a part of the question or has a
  minor false statement.
- **wrong**: wrong place or mechanism, a materially false claim, or "the evidence does not
  show it" when the repository does.
- **unanswered**: the model call failed and the extractive listing was shown instead.

The first run was on 2026-12-20, with the original instruction to cite as `path:start-end`.
It showed that the model often cited evidence blocks by number instead. The second run was
on 2026-12-24, after one paragraph was added to the prompt telling the model never to cite a
block by its number and to write the full `path:start-end` every time. Every answer, its
grade and the reason for each grade that is not "correct" are in
[answers-gemini.json](answers-gemini.json), for both runs.

| Measure | Function, run 1 | Fixed, run 1 | Function, run 2 | Fixed, run 2 |
|---|---|---|---|---|
| Correct | 24 of 30 | 24 of 28 answered | 25 of 30 | 26 of 30 |
| Partial | 5 | 3 | 4 | 3 |
| Wrong | 1 | 1 | 1 | 1 |
| Unanswered (could not reach the API) | 0 | 2 | 0 | 0 |
| Answers with a `path:lines` reference | 22 | 20 of 28 | 27 | 27 |
| Answers that cite only by block number | 4 | 4 | 2 | 1 |
| Answers with no reference at all | 4 | 4 | 1 | 2 |
| `path:lines` references that exist | 100% | 100% | 88% | 100% |
| Those inside the evidence given to the model | 96% | 98% | 88% | 100% |
| Answers that cite a gold file | 70% | 70% | 87% | 90% |
| Keyword check (proxy) | 87% | 80% | 77% | 70% |
| Correct file at rank 1 / in top 5 | 83% / 100% | 90% / 97% | 83% / 100% | 87% / 97% |
| A top-5 chunk holds the whole gold definition | 87% | 61% | 87% | 61% |
| Mean context size (characters) | 10,671 | 14,092 | 10,875 | 14,176 |

In run 1 the two unanswered fixed questions were asked again on their own and both answers
were correct, which makes 26 of 30 there too.

What this shows:

- **The citation instruction worked on format.** Answers with a checkable `path:lines`
  reference went from 22 to 27 (function) and from 20 of 28 to 27 of 30 (fixed). Citing only
  by block number fell from 4 to 2 and from 4 to 1, but did not disappear: the model still
  wrote `[1:77-79]` in `u01` and `[3:56-70]` in `h03`, and `[1, 3]` in `h08`, after being
  told not to.
- **It exposed a worse mistake in one answer.** In `h02` (function chunks) the model wrote
  every reference as `src:codeqa/answer.py:56-60`, with a colon where the slash goes. The
  checker could not resolve any of the 8, which is the whole drop from 100% to 88% in
  references that exist. The description in that answer was accurate. This is what the
  checker is for, but it also means that more references brings more chances to get one
  wrong.
- **Correctness did not change beyond what one run can show.** 24 became 25 for function
  chunks and fixed windows stayed at 26 (counting the retry in run 1). The same two
  questions are wrong in both runs (see below); the partial grades moved between questions.
  The keyword proxy fell ten points for both strategies while the hand grades did not,
  which says more about the proxy than about the answers.
- **Neither strategy is clearly ahead on correctness:** 25 against 26 of 30 in run 2, and 24
  against 26 in run 1, with the two getting different questions wrong. Fixed windows gave
  the model 30% more text per question, and for questions this direct that was enough: the
  87% against 61% whole-definition gap in retrieval did not turn into a gap in correctness.
- **Each strategy's wrong answer has a cause in retrieval or indexing, in both runs.**
  Function chunks missed "where are vectors written to Qdrant" (`w07`): the chunk holding
  `upsert` was not in the top 5, and the model said so rather than guess. Fixed windows
  missed "what is the commit history of `chunk_file`" (`c04`): windows carry no function
  names, so the assistant could not narrow the history to that function. The second is a
  real advantage of function chunks.
- **Partial grades are small slips or omissions, and several repeat.** In both runs, for
  both strategies, no author is named for "who last modified `chunking.py`" (the answer
  gives the commit). For function chunks, the language-model fallback is described without
  pointing at `pipeline.py`. For fixed windows, the prompt is placed on lines 25-40 when it
  runs further, and the commit count of a history question is not explained. One answer in
  run 2 calls the class `BM2ers` in `w04`, the only mangled identifier in either run.
- **Latency was not measured cleanly in either run.** In run 1 both strategies ran at the
  same time, next to a test run, on a heavily loaded laptop. In run 2 the function run
  shared the machine with the test run and the fixed run did not. Use the `benchmark.py`
  figures for retrieval and index time.

Limits of this measurement:

- **I judged the answers, and I wrote the code.** A second reader would likely disagree
  on some "partial" grades. The grades are written out so they can be argued with.
- **The two runs are not the same repository.** The evaluation repository is built from the
  project's own source. Between the runs the source gained the paragraph added to the
  prompt, so `answer.py` is five lines longer in run 2 (317 function chunks instead of 315,
  123 fixed chunks instead of 122), and the line numbers in that file moved. The questions
  and the gold files are the same.
- **One run per strategy and prompt, 30 questions.** One question is 3 points. Gemini was
  not run twice on the same question with the same prompt, so run-to-run variation is
  unknown, and the change from 24 to 25 correct is inside it.
- **A small, fast model.** Claude is measured in the next section. An attempt before run 1
  picked up a Claude API key from the environment and `claude-opus-5-5` answered 7 of the
  questions before the API became unreachable; those answers were not graded, and both
  Gemini runs force Gemini with `--provider compatible`.

## Answer correctness with Claude

Two runs on 2026-12-25 with `claude-opus-5-5`, the default `CODEQA_MODEL`. Both used the
prompt of Gemini run 2 and the same repository snapshot, the same 30 questions, the same
rubric and the same judge. Function and fixed ran one after the other with
`--provider claude`, and the second run repeated the first without changing anything. They
used the author's own Anthropic API key, and the retrieved code, which is this project's
public source, was sent to Anthropic's API. Every answer and its grade, for both runs, are
in [answers-claude.json](answers-claude.json).

| Measure | Function, run 1 | Function, run 2 | Fixed, run 1 | Fixed, run 2 |
|---|---|---|---|---|
| Correct | 27 of 30 | 27 of 30 | 26 of 30 | 26 of 30 |
| Partial | 2 | 2 | 3 | 3 |
| Wrong | 1 | 1 | 1 | 1 |
| Unanswered (could not reach the API) | 0 | 0 | 0 | 0 |
| Answers with a `path:lines` reference | 30 | 30 | 30 | 30 |
| `path:lines` references that exist | 100% (301 of 301) | 100% (286 of 286) | 100% (271 of 271) | 100% (294 of 294) |
| Those inside the evidence given to the model | 99.7% (300 of 301) | 99.7% (285 of 286) | 100% (271 of 271) | 100% (294 of 294) |
| Answers that cite a gold file | 100% | 100% | 97% | 97% |
| Keyword check (proxy) | 93% | 87% | 90% | 90% |
| Correct file at rank 1 / in top 5 | 83% / 100% | 83% / 100% | 87% / 97% | 87% / 97% |
| A top-5 chunk holds the whole gold definition | 87% | 87% | 61% | 61% |
| Mean context size (characters) | 10,875 | 10,875 | 14,176 | 14,176 |
| End-to-end latency p50 / p95 (s) | 8.6 / 13.5 | 7.9 / 17.1 | 8.6 / 11.6 | 9.4 / 15.6 |
| Retrieval latency p50 (ms) | 66 | 277 | 38 | 75 |
| Full index time (s) | 113 | 227 | 77 | 142 |

What this shows:

- **The second run graded the same as the first, question by question.** The counts match
  in both strategies, and so do the questions in each category: function misses `w07`
  (wrong), `h08` and `c02` (partial) both times; fixed misses `c04` (wrong), `w10`, `h05`
  and `c02` (partial) both times. The wording did not repeat: no pair of answers to the
  same question is more than 70% similar (difflib ratio, 0.19 to 0.69 for function, 0.22
  to 0.57 for fixed). So the content was stable while the text was not.
- **The misses are not chance.** Each one has a cause that does not change between runs.
  For `w07` with function chunks, the chunk holding `upsert` is not retrieved. For `c04`
  with fixed windows, the windows carry no symbol names. `c02` fails in both strategies
  because the history evidence has no author. The model said so each time instead of
  guessing, which the rubric still grades as partial or wrong because the repository does
  contain the answer.
- **Claude's answers are longer and always checkable.** All 120 answers carry `path:lines`
  references (Gemini run 2: 54 of 60), 1,152 in total, and every one exists. One cites lines
  of `embeddings.py` that exist but were not among the retrieved blocks, and it is the same
  one in both runs (`h03`, function). None cites by block number, and none writes a
  malformed path.
- **Correctness is close to Gemini's.** 27 against 25 of 30 for function chunks, and 26
  against 26 for fixed windows in Gemini run 2. Two questions of difference is inside what a
  single Gemini run can show, and Gemini was not repeated.
- **The keyword check is not a measure of correctness.** It moved from 93% to 87% for
  function chunks between the two runs while every grade stayed the same: a different
  wording dropped two expected names, not two correct answers.
- **Neither strategy is clearly ahead on correctness** with Claude either. Function chunks
  answer the `chunk_file` history question that fixed windows cannot, because windows carry
  no symbol names. Fixed windows answer `w07`, where the function chunk holding `upsert`
  was not retrieved, and `h08`. Across the Gemini runs and this one, the two strategies end
  within two questions of each other every time, and each loses on different questions.
- **The latency figures are good to a factor of two at best.** Retrieval and indexing did
  identical work in the two runs, yet indexing took 113 s and then 227 s for function
  chunks, and retrieval p50 went from 66 ms to 277 ms. The laptop is shared with other
  sessions. End-to-end p50 stayed between 7.9 s and 9.4 s because the model call dominates
  it, and a single test call took 8.5 s. Use the benchmark table above for index time and
  retrieval latency, not these rows.

Limits of this measurement:

- **The same judge as before, grading its own model family.** I wrote the code and read the
  answers; a second reader may disagree on some "partial" grades. I graded the second run
  knowing the first run's grades, which can pull the two together. I read every answer of
  both runs in full and checked the claims behind each partial and wrong grade, and a
  sample of the others, against the repository's source; I did not check every line number.
- **Two runs per strategy, 30 questions.** One question is 3.3 points. Two identical runs
  show no change in any grade, which suggests the variation from the model alone is small
  for this model, prompt and question set, but two runs do not bound it. Gemini was run
  once per prompt, so its run-to-run variation is not known.
- **One model.** Only `claude-opus-5-5` was run, not a smaller Claude model, so the
  comparison with `gemini-3.5-flash-lite` is between a large and a small model as much as
  between two providers.

## A second repository: bodega-chatbot-mendoza

The brief asks for a repository you know well. So far the questions were about this
project's own source, 24 files. This section uses a different one: a Spanish-language
winery chatbot (FastAPI, Telegram and WhatsApp channels, a RAG over `docs/` with Chroma, a
rule-based booking flow), public at
[github.com/piterramon33/bodega-chatbot-mendoza](https://github.com/piterramon33/bodega-chatbot-mendoza).
It was evaluated at commit `5e17a43`: 59 files, 50 of them indexed, 20 commits between
2026-12-01 and 2026-12-25.

The 30 questions are in [questions-bodega.json](questions-bodega.json), with the same split as
before (13 where, 10 how, 3 usage, 4 what changed). **I wrote them after reading the code, not
the repository's author**, and checked each expected file and symbol against the source and
`git log`. One run per strategy with `claude-opus-5-5` and the same prompt as the Claude
section, with the author's own Anthropic API key; the retrieved code, which is public, was
sent to Anthropic's API. Every answer and its grade are in
[answers-bodega.json](answers-bodega.json).

| Measure | Function | Fixed |
|---|---|---|
| Correct | 26 of 30 | 26 of 30 |
| Partial | 4 | 3 |
| Wrong | 0 | 1 |
| Unanswered (could not reach the API) | 0 | 0 |
| Answers with a `path:lines` reference | 30 | 30 |
| `path:lines` references that exist | 100% (294 of 294) | 100% (261 of 261) |
| Those inside the evidence given to the model | 100% | 100% |
| Answers that cite a gold file | 100% | 97% |
| Keyword check (proxy) | 97% | 93% |
| Correct file at rank 1 / in top 5 | 87% / 97% | 77% / 100% |
| Correct file MRR | 0.911 | 0.867 |
| A top-5 chunk holds the gold definition | 90% (19 of 21) | 76% (16 of 21) |
| A top-5 chunk holds the whole gold definition | 90% (19 of 21) | 57% (12 of 21) |
| Question routed to the right path | 100% | 100% |
| End-to-end latency p50 / p95 (s) | 9.5 / 16.4 | 8.3 / 13.1 |
| Retrieval latency p50 (ms) | 483 | 267 |
| Full index time (s) | 406 | 218 |
| Chunks in index | 426 | 136 |

What this shows:

- **Function chunks retrieve better here.** The correct file is at rank 1 for 87% of the
  questions against 77%, and the whole gold definition sits in one top-5 chunk for 90%
  against 57%. On this project's own code, rank 1 went the other way (function 83%, fixed
  87%) while the whole-definition gap was also wide (87% against 61%). So the rank-1
  ordering depends on the repository; the whole-definition gap did not.
- **Answer correctness ends level again.** 26 correct with both strategies, 4 partial and
  none wrong with function, 3 partial and 1 wrong with fixed. The wrong one is `c04` with
  fixed windows, the history of `strip_greeting`: the windows carry no symbol names, so
  no retrieved block named the function and the model said the evidence did not have it.
  It is the same kind of question, failing the same way, as `c04` on this project's code.
- **Most of the partials are in "what changed" answers.** `c01` and `c03` are partial with
  both strategies for the same reason: each leaves out one change that the commit made (the
  edit to `main()` in `c01`, a new bullet in the README's list of tests in `c03`). Everything
  they do say is true. I grade a history answer partial when it leaves out a changed file
  or hunk the question covers; a looser reader would call those two correct, which gives
  28 correct and 2 partial for function and 28 correct, 1 partial and 1 wrong for fixed.
  The other partials differ by strategy: `h08` and `u01` with function, `u03` with fixed.
- **Every reference exists, and none cites by block number.** All 555 `path:lines`
  references (294 and 261) point at lines that exist and lie inside the evidence the model
  was given. That check only tests existence: in `c02` with fixed windows, two cited
  ranges are one line short of the code they describe.
- **One retrieval miss did not cost an answer.** For `w12` (where are the fixed messages
  kept?) with function chunks, no top-5 chunk was from `prompts.py`, yet the answer is
  correct and cites it, and every reference is inside the evidence it was given. The
  model-free run for this strategy shows the same single miss.
- **The model says what it cannot see, and is sometimes wrong about it.** `h08` with
  function chunks presents as a gap that `engine.handle` has no `try` around it, while
  saying it cannot see whether `handle` catches errors; it does (`engine.py:73-77`).
- **The latency figures are good to a factor of two.** The same index work took 406 s and
  218 s here and 528 s and 279 s in the model-free run earlier the same day, on a shared
  laptop.
  The end-to-end rows are dominated by the model call, and the fixed row uses all 30 rows
  after the rerun described below.

How the run went, and its limits:

- **Nine answers were rerun.** In the first fixed-size run, Claude did not answer `w01` to
  `w09` and the extractive listing was shown instead; the log does not say why. I reran those nine
  alone on a fresh index of the same checkout, and all nine were answered. Their retrieval
  was identical in both attempts. The rows in `answers-bodega.json` are the rerun's, and
  the first attempt is not kept.
- **One gold changed after a run.** In the model-free run, `u03` ("which code calls
  `build_engine`?") could not be scored, because I had listed the callers as the gold files
  and the question set points at the file that defines the symbol, as `questions.json`
  does. I changed it to `app/services.py` before any Claude run.
- **Same judge as before**, and the questions follow the code, so they are probably easier
  than what a visitor to the repository would ask. None asks about behaviour at run time
  or about the contents of `docs/`. I read all 60 answers and checked their claims, and
  most of their line numbers, against the source; I did not check every line number.
- **One run per strategy, and one model.** One question is 3.3 points, and a larger
  Claude model against a small Gemini one was not tried here.

## What these numbers do not show

- **The first two tables above use the extractive answerer.** Its keyword check (function
  90%, fixed 50% in that run) mostly says whether retrieval surfaced the expected names,
  and its references exist and lie inside the evidence by construction, because it copies
  them from the retrieved chunks. The checker that would catch an invented reference is
  covered by unit tests with scripted answers, and by the Gemini and Claude runs above.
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
- **Two small repositories.** The first question set was written by the author of the
  code, the second by the assistant after reading it. Ranking a file in the top 5 of 24, or
  of 50, is much easier than in a repository with thousands.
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

# the same with Claude (ANTHROPIC_API_KEY must be set; the retrieved code is sent to Anthropic)
codeqa eval --repo ../codeqa-eval-repo --questions eval/questions.json --strategy function \
  --provider claude --pause 1 --out answers-claude-function.json

# the second repository, frozen at the commit that was measured
git clone https://github.com/piterramon33/bodega-chatbot-mendoza ../bodega
git -C ../bodega checkout 5e17a43
codeqa eval --repo ../bodega --questions eval/questions-bodega.json --compare --no-llm
codeqa eval --repo ../bodega --questions eval/questions-bodega.json --strategy function \
  --provider claude --pause 1 --out answers-bodega-function.json

# adds a commit to the repository it is given, so use a fresh copy
python eval/make_eval_repo.py ../codeqa-bench-repo
python eval/benchmark.py ../codeqa-bench-repo ../codeqa-bench-index
```

The evaluation repository is built from the current source, so figures move a little as
the code changes.

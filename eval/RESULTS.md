# Measured results

Measured on 2026-11-30.

| | |
|---|---|
| Repository | This project's own source in six commits (`make_eval_repo.py`), 24 files |
| Questions | 30 in `questions.json`: 13 where, 10 how, 3 usage, 4 what changed |
| Machine | Intel i5-1135G7 (8 threads), 40 GB RAM, Windows 11, CPU only, Python 3.13 |
| Embedding model | `BAAI/bge-small-en-v1.5` via fastembed, stored in Qdrant local mode |
| Answerer | Extractive (no language model): no API key was available |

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

History questions run git and do not depend on the chunking strategy, so the difference
between those two columns is noise. Full indexing with embeddings is sensitive to machine
load: earlier runs on this laptop ranged from 48 s to 223 s for function chunks. The
latency rows that `codeqa eval` prints run one strategy after the other, so use
`benchmark.py` to compare them. The second full-index run and the BM25-only index times
come from `codeqa eval`.

## What these numbers do not show

- **Answer correctness was not measured.** Without a language model there is no prose to
  judge. `codeqa eval` reports a keyword check (function 90%, fixed 50%), but with the
  extractive answerer it mostly says whether retrieval surfaced the expected names. The
  Claude answerer has been tested only against a stand-in client, never with a live call.
- **Reference accuracy with a language model was not measured.** All extractive references
  exist and lie inside the evidence (100%), but that answerer copies them from the
  retrieved chunks, so this holds by construction. The checker that would catch an
  invented reference is covered by unit tests with scripted answers.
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

# adds a commit to the repository it is given, so use a fresh copy
python eval/make_eval_repo.py ../codeqa-bench-repo
python eval/benchmark.py ../codeqa-bench-repo ../codeqa-bench-index
```

The evaluation repository is built from the current source, so figures move a little as
the code changes.

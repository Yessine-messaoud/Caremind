# Evaluation protocol

## Datasets (`datasets/`)

| Set | Questions | Use |
|---|---|---|
| `dev.jsonl` | 80 (39 care, 10 label, 17 damage, 7 unanswerable, 7 off-topic) | Every comparison and every choice |
| `test.jsonl` | 40 (11 care, 4 label, 6 damage, 15 unanswerable, 4 off-topic) | **Once**, to measure the final configuration |

Each question carries its category, language, expected route, refusal flag, expected
provider type and `(doc_id, section)` sources. The test questions were written from the
material sheets and care symbols only, without looking at system failures, and reviewed
by hand before being frozen.

A set is frozen by recording its SHA-256 in `datasets/MANIFEST.json`:

```bash
uv run python eval/freeze_dataset.py dev
```

`run_eval.py` refuses a set that is not frozen or whose content changed, and runs on
`test` only with `--final`.

## Runs (`runs/`)

```bash
uv run python eval/run_eval.py --variant dense_filters --mode retrieval
uv run python eval/run_eval.py --variant dense_filters --mode full --judge --repeats 3
uv run python eval/run_eval.py --resume <run id>     # after an interruption (sleep, crash)
uv run python eval/run_eval.py --rejudge <run id>    # answers the judge missed (429)
```

Each run writes `runs/<date>_<dataset>_<variant>_<config hash>/`:

- `manifest.json`: git commit and dirty flag, full configuration (secrets masked) and its
  hash, model names and Ollama digests, dataset hash, seed, date, machine, command line;
- `per_question.jsonl`: retrieved chunks and scores, answer, raw and valid citations,
  refusal, route, judge scores, latency per step and tokens — appended as the run goes;
- `summary.json` / `summary.md`: every metric with its 95 % CI and n.

`runs/index.csv` lists all runs, one row each.

## Metrics

- Retrieval: Hit@k and Recall@k (k = 1..10 in retrieval mode, 1..top-k in full mode),
  MRR, nDCG@5, context precision/recall (RAGAS definitions, labelled sources as ground
  truth).
- Refusal: precision, recall and F1 of "the question must be refused", false refusal
  rate on answerable questions.
- Citations: share of `[n]` markers pointing to an existing source, share of answers
  without any citation, citation precision against the labelled sources.
- Judge (full mode, `--judge`): faithfulness and answer relevancy (RAGAS definitions).
  The judge must be a different model from the generator; the run stops otherwise.
- Router and provider-type accuracy, latency p50/p95, tokens per query.

## Statistics

- 95 % percentile bootstrap CI (1,000 resamples, seed 42) over **questions**; ratio
  metrics (F1, precision) are recomputed on each resample.
- `--repeats N` for LLM variance: each repeat is scored, the value is the mean over
  repeats, and the spread is reported as mean ± std.
- `compare_runs.py A B`: paired bootstrap CI of B - A on shared questions, exact McNemar
  test for binary metrics; a difference is **significant** only if its CI excludes 0.

## Judge validation

```bash
uv run python eval/annotate.py <judged run id>              # 40 answers, stratified, seed 42
uv run python eval/annotate.py <judged run id> --agreement  # % agreement + Cohen's kappa
```

The annotator rates faithfulness (yes/no), relevance (1-3) and the answer/refuse
decision (yes/no) with judge scores hidden. The judge's continuous scores are mapped to
the same scale with fixed thresholds (faithful: faithfulness = 1.0; relevance: < 0.70,
< 0.85, above).

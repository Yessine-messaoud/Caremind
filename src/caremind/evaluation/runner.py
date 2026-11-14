"""Evaluation runner: traceable runs on frozen datasets.

Modes:
- `retrieval`: retriever + relevance gate only (no LLM). Ranking metrics up to k=10.
- `full`: the whole agent (router, tools, generation). Adds router, refusal and citation
  metrics, latency per step and tokens; with `--judge`, RAGAS-style faithfulness and
  answer relevancy by an LLM judge that must differ from the generator.

Every run writes `eval/runs/<id>/` (manifest, per-question results, summary with 95 %
bootstrap CIs) and a row in `eval/runs/index.csv`. Results are appended per question,
so an interrupted run resumes with `--resume <run id>`.

    python eval/run_eval.py --variant dense_filters --mode retrieval
    python eval/run_eval.py --variant dense_filters --mode full --judge --repeats 3
    python eval/run_eval.py --resume <run id>          # continue an interrupted run
    python eval/run_eval.py --rejudge <run id>         # judge answers left unjudged (429)
    python eval/run_eval.py --dataset test --final ... # the single final measure on test
"""

import argparse
import logging
import sys
import time
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path

from caremind.agent import build_agent
from caremind.agent.agent import CareAgent
from caremind.config import Settings, get_settings
from caremind.evaluation.dataset import DATASETS, EvalQuestion, load_frozen
from caremind.evaluation.judge import Judge
from caremind.evaluation.metrics import Key
from caremind.evaluation.stats import SEED
from caremind.evaluation.summary import (
    RETRIEVAL_MAX_K,
    Mode,
    QuestionResult,
    summarize,
    summary_dict,
    summary_markdown,
)
from caremind.evaluation.tracking import (
    RunManifest,
    RunStore,
    config_hash,
    git_state,
    machine_info,
    make_run_id,
    model_inventory,
    public_config,
)
from caremind.generation.llm import get_judge_client, get_llm_client
from caremind.indexing.embedder import get_embedder
from caremind.retrieval.factory import VARIANTS, build_retriever, is_relevant, settings_for_variant
from caremind.retrieval.models import Retriever
from caremind.retrieval.rerank import CrossEncoderReranker

ROOT = Path(__file__).resolve().parents[3]
DATASETS_DIR = ROOT / "eval" / "datasets"
RUNS_DIR = ROOT / "eval" / "runs"
Progress = Callable[[str], None]
WARMUP_QUESTION = "Comment entretenir un vêtement en laine ?"


class SameJudgeError(ValueError):
    """The judge must be a different model from the generator it evaluates."""


def check_judge(settings: Settings) -> None:
    same_model = settings.judge_model.lower() == settings.llm_model.lower()
    if same_model and settings.judge_provider == settings.llm_provider:
        raise SameJudgeError(
            f"Judge and generator are the same model ({settings.llm_model}): "
            "set JUDGE_MODEL to another model."
        )


def load_chunk_index(path: Path) -> tuple[dict[str, Key], dict[Key, str]]:
    """From the ingestion output: chunk_id -> (doc_id, section), and key -> passage text."""
    import json

    keys: dict[str, Key] = {}
    passages: dict[Key, list[str]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        key = (row["doc_id"], row["section"])
        keys[row["chunk_id"]] = key
        passages.setdefault(key, []).append(f"{row['title']} — {row['section']}\n{row['content']}")
    return keys, {k: "\n".join(v) for k, v in passages.items()}


def _base_result(q: EvalQuestion, variant: str, mode: Mode, repeat: int) -> dict[str, object]:
    return {
        "id": q.id,
        "category": q.category,
        "language": q.language,
        "variant": variant,
        "mode": mode,
        "repeat": repeat,
        "should_refuse": q.should_refuse,
        "expected_route": q.expected_route,
        "expected_service_type": q.expected_service_type,
        "expected": [s.key for s in q.expected_sources],
    }


def run_retrieval_question(
    q: EvalQuestion, retriever: Retriever, settings: Settings, variant: str, repeat: int
) -> QuestionResult:
    """Top-10 ranking (for Recall@k) and the refusal gate on the top-k actually used."""
    start = time.perf_counter()
    result = retriever.search(q.question, max(RETRIEVAL_MAX_K, settings.top_k))
    latency = (time.perf_counter() - start) * 1000
    kept = [c for c in result.chunks if is_relevant(c, settings)]
    refused = not any(is_relevant(c, settings) for c in result.chunks[: settings.top_k])
    return QuestionResult.model_validate(
        {
            **_base_result(q, variant, "retrieval", repeat),
            "refused": refused,
            "retrieved": [(c.doc_id, c.section) for c in kept],
            "retrieved_scores": [round(c.score, 4) for c in kept],
            "latency_ms": latency,
            "step_latency_ms": {"retrieve": latency},
        }
    )


def run_full_question(
    q: EvalQuestion,
    agent: CareAgent,
    chunk_keys: dict[str, Key],
    variant: str,
    repeat: int,
) -> QuestionResult:
    start = time.perf_counter()
    answer = agent.ask(q.question, city=q.city)
    latency = (time.perf_counter() - start) * 1000
    steps = {s.name: s for s in answer.trace}
    step_latency: dict[str, float] = {}
    for s in answer.trace:
        step_latency[s.name] = step_latency.get(s.name, 0.0) + s.latency_ms
    route_step, search_step, gen_step = (
        steps.get("route"),
        steps.get("tool:rag_search"),
        steps.get("generate"),
    )
    chunk_ids = search_step.details.get("chunk_ids", []) if search_step else []
    return QuestionResult.model_validate(
        {
            **_base_result(q, variant, "full", repeat),
            "refused": answer.refused,
            "route": answer.route,
            "service_type": route_step.details.get("service_type") if route_step else None,
            "retrieved": [chunk_keys[c] for c in chunk_ids if c in chunk_keys],
            "retrieved_scores": search_step.details.get("chunk_scores", []) if search_step else [],
            "cited": [(c.doc_id, c.section) for c in answer.citations],
            "raw_citations": gen_step.details.get("raw_citations", []) if gen_step else [],
            "n_sources": gen_step.details.get("n_sources", 0) if gen_step else 0,
            "latency_ms": latency,
            "step_latency_ms": step_latency,
            "input_tokens": sum(s.input_tokens or 0 for s in answer.trace),
            "output_tokens": sum(s.output_tokens or 0 for s in answer.trace),
            "answer": answer.answer,
        }
    )


def judge_result(
    r: QuestionResult, question: str, judge: Judge, passages: dict[Key, str]
) -> QuestionResult:
    contexts = [passages[k] for k in dict.fromkeys(r.retrieved) if k in passages]
    scores = judge.score(question, r.answer, contexts)
    return r.model_copy(
        update={
            "faithfulness": scores.faithfulness,
            "answer_relevancy": scores.answer_relevancy,
            "judge_claims": scores.n_claims,
            "error": None,
        }
    )


def _maybe_judge(
    r: QuestionResult,
    q: EvalQuestion,
    judge: Judge | None,
    passages: dict[Key, str],
    say: Progress,
) -> QuestionResult:
    if judge is None or not r.needs_judge:
        return r
    try:
        return judge_result(r, q.question, judge, passages)
    except Exception as exc:  # one failed judgement must not lose the run (--rejudge)
        say(f"[judge] {r.id}#{r.repeat} failed: {exc}")
        return r.model_copy(update={"error": f"judge: {exc}"})


def finalize(store: RunStore, manifest: RunManifest, settings: Settings) -> str:
    """Summary files and index row from the stored per-question results."""
    results = [QuestionResult.model_validate(row) for row in store.read_rows()]
    mode: Mode = "full" if manifest.mode == "full" else "retrieval"
    summary = summarize(results, mode, settings.top_k, seed=manifest.seed)
    judged = sum(1 for r in results if r.answer_relevancy is not None)
    context = (
        f"Run `{manifest.run_id}` — dataset `{manifest.dataset}` "
        f"({manifest.n_questions} questions, sha256 {manifest.dataset_sha256[:12]}), "
        f"variant `{manifest.variant}`, mode `{manifest.mode}`, {manifest.repeats} repeat(s), "
        f"commit `{(manifest.git.commit or '?')[:8]}`"
        f"{' (dirty)' if manifest.git.dirty else ''}. "
        f"Generator `{settings.llm_model}`; {judged} judged answers. "
        "CIs: 95 % percentile bootstrap over questions (1,000 resamples)."
    )
    markdown = summary_markdown(
        f"Evaluation — {manifest.run_id}", summary, manifest.repeats, context
    )
    store.write_summary(
        {
            "run_id": manifest.run_id,
            "dataset": manifest.dataset,
            "mode": manifest.mode,
            "variant": manifest.variant,
            "repeats": manifest.repeats,
            "n_results": len(results),
            "judged": judged,
            "metrics": summary_dict(summary),
        },
        markdown,
    )
    value = {name: m.value for name, m in summary.items()}
    store.update_index(
        {
            "run_id": manifest.run_id,
            "created_at": manifest.created_at,
            "dataset": manifest.dataset,
            "mode": manifest.mode,
            "variant": manifest.variant,
            "n_questions": manifest.n_questions,
            "repeats": manifest.repeats,
            "commit": (manifest.git.commit or "")[:8],
            "dirty": manifest.git.dirty,
            "hit_at_5": value.get("hit_at_5"),
            "mrr": value.get("mrr"),
            "ndcg_at_5": value.get("ndcg_at_5"),
            "refusal_f1": value.get("refusal_f1"),
            "false_refusal_rate": value.get("false_refusal_rate"),
            "faithfulness": value.get("faithfulness"),
            "answer_relevancy": value.get("answer_relevancy"),
            "latency_p50_ms": value.get("latency_p50_ms"),
        }
    )
    return markdown


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--dataset", choices=DATASETS, default="dev")
    parser.add_argument(
        "--final", action="store_true", help="required to run on the test set (used once)"
    )
    parser.add_argument("--variant", choices=list(VARIANTS), default="dense_filters")
    parser.add_argument("--mode", choices=["retrieval", "full"], default="retrieval")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--judge", action="store_true", help="full mode: LLM-judge metrics")
    parser.add_argument("--limit", type=int, default=None, help="smoke test on N questions")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--resume", metavar="RUN_ID", help="continue an interrupted run")
    parser.add_argument("--rejudge", metavar="RUN_ID", help="judge unjudged answers of a run")
    parser.add_argument("--runs-dir", type=Path, default=RUNS_DIR)
    args = parser.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    logging.basicConfig(level=logging.WARNING)

    def say(msg: str) -> None:
        print(msg, flush=True)

    base = get_settings()
    existing = args.resume or args.rejudge
    if existing:
        store = RunStore(args.runs_dir, existing)
        manifest = store.read_manifest()
        settings = settings_for_variant(base, manifest.variant)
        if config_hash(public_config(settings)) != manifest.config_sha256:
            raise SystemExit(
                f"The configuration changed since run {existing} started; start a new run."
            )
        questions, digest = load_frozen(DATASETS_DIR, manifest.dataset)
        if digest != manifest.dataset_sha256:
            raise SystemExit(f"Dataset {manifest.dataset} changed since run {existing}.")
        questions = questions[: manifest.n_questions]
        use_judge = bool(args.rejudge) or "judge" in manifest.models
    else:
        if args.dataset == "test" and not args.final:
            raise SystemExit("The test set is used once, for the final configuration: add --final.")
        questions, digest = load_frozen(DATASETS_DIR, args.dataset)
        questions = questions[: args.limit]
        settings = settings_for_variant(base, args.variant)
        use_judge = args.judge and args.mode == "full"
        created = datetime.now(UTC)
        cfg = public_config(settings)
        cfg_hash = config_hash(cfg)
        run_id = make_run_id(created, args.dataset, args.variant, cfg_hash)
        store = RunStore(args.runs_dir, run_id)
        manifest = RunManifest(
            run_id=run_id,
            created_at=created.isoformat(timespec="seconds"),
            dataset=args.dataset,
            dataset_sha256=digest,
            n_questions=len(questions),
            mode=args.mode,
            variant=args.variant,
            repeats=args.repeats,
            seed=args.seed,
            git=git_state(ROOT),
            config=cfg,
            config_sha256=cfg_hash,
            models=model_inventory(settings, judge=use_judge, generator=args.mode == "full"),
            machine=machine_info(),
            command=["run_eval.py", *(argv if argv is not None else sys.argv[1:])],
        )
        store.write_manifest(manifest)
        say(f"Run {run_id} -> {store.dir}")

    if use_judge:
        check_judge(settings)
    embedder = get_embedder(settings)
    chunk_keys, passages = load_chunk_index(settings.data_dir / "processed" / "chunks.jsonl")
    judge = (
        Judge(
            get_judge_client(settings),
            embedder,
            settings.judge_model,
            cache_path=args.runs_dir / "judge_cache.jsonl",
        )
        if use_judge
        else None
    )
    by_id = {q.id: q for q in questions}

    if args.rejudge:
        rows = [QuestionResult.model_validate(r) for r in store.read_rows()]
        pending = sum(r.needs_judge for r in rows)
        say(f"{pending} answers to judge")
        rows = [_maybe_judge(r, by_id[r.id], judge, passages, say) for r in rows]
        store.rewrite_rows(rows)
    else:
        reranker = (
            CrossEncoderReranker(
                settings.reranker_model,
                device=settings.reranker_device,
                batch_size=settings.reranker_batch_size,
            )
            if settings.use_rerank
            else None
        )
        retriever = build_retriever(settings, embedder, reranker)
        agent = (
            build_agent(retriever, get_llm_client(settings), settings)
            if manifest.mode == "full"
            else None
        )
        # Warm-up (not measured): loads the models so the first latency is not a cold start.
        if agent is not None:
            agent.ask(WARMUP_QUESTION)
        else:
            retriever.search(WARMUP_QUESTION, 1)
        done = {(row["id"], row["repeat"]) for row in store.read_rows()}
        total = manifest.repeats * len(questions)
        count = len(done)
        for repeat in range(manifest.repeats):
            for q in questions:
                if (q.id, repeat) in done:
                    continue
                if agent is not None:
                    result = run_full_question(q, agent, chunk_keys, manifest.variant, repeat)
                else:
                    result = run_retrieval_question(
                        q, retriever, settings, manifest.variant, repeat
                    )
                result = _maybe_judge(result, q, judge, passages, say)
                store.append(result)
                count += 1
                say(
                    f"[{count}/{total}] r{repeat} {q.id} route={result.route} "
                    f"refused={result.refused} {result.latency_ms:.0f} ms"
                    + (
                        f" faith={result.faithfulness}"
                        if result.answer_relevancy is not None
                        else ""
                    )
                )

    say("\n" + finalize(store, manifest, settings))
    say(f"Written to {store.dir}")

"""Evaluation runner.

Modes:
- `retrieval`: retriever + relevance gate only (no LLM). Fast; compares variants on
  hit@5, MRR, context precision/recall and gate-level refusals.
- `full`: the whole agent (router, tools, generation). Adds router accuracy, refusal
  accuracy, citation precision, latency and token usage. With `--judge`, an LLM judge
  adds RAGAS-style faithfulness and answer relevancy (see `caremind.evaluation.judge`).

Usage: python eval/run_eval.py --variant hybrid_rerank [--mode full] [--judge] [--limit 10]
       python eval/run_eval.py --all-variants --mode retrieval
       python eval/run_eval.py --variant dense --judge-existing   # judge a saved full run
"""

import argparse
import json
import logging
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from caremind.agent import build_agent
from caremind.config import Settings, get_settings
from caremind.evaluation.dataset import EvalQuestion, load_questions
from caremind.evaluation.judge import Judge
from caremind.evaluation.metrics import (
    Key,
    citation_precision,
    context_precision,
    context_recall,
    hit_at_k,
    mean,
    percentile,
    rate,
    reciprocal_rank,
)
from caremind.generation.llm import LLMClient, get_judge_client, get_llm_client
from caremind.indexing.embedder import Embedder, get_embedder
from caremind.retrieval.factory import VARIANTS, build_retriever, is_relevant, settings_for_variant
from caremind.retrieval.rerank import CrossEncoderReranker, Reranker

Mode = Literal["retrieval", "full"]
ROOT = Path(__file__).resolve().parents[3]
Progress = Callable[[str], None]


class QuestionResult(BaseModel):
    id: str
    category: str
    variant: str
    mode: Mode
    should_refuse: bool
    refused: bool
    expected_route: str
    route: str | None = None
    expected_service_type: str | None = None
    service_type: str | None = None
    retrieved: list[Key]
    cited: list[Key] = []
    expected: list[Key]
    latency_ms: float
    input_tokens: int = 0
    output_tokens: int = 0
    answer: str = ""
    faithfulness: float | None = None
    answer_relevancy: float | None = None

    @property
    def answerable(self) -> bool:
        return not self.should_refuse


class VariantSummary(BaseModel):
    variant: str
    mode: Mode
    n: int
    hit_at_5: float
    mrr_at_5: float
    context_precision: float
    context_recall: float
    correct_refusal_rate: float
    false_refusal_rate: float
    router_accuracy: float | None = None
    service_type_accuracy: float | None = None
    citation_precision: float | None = None
    latency_p50_ms: float
    latency_p95_ms: float
    avg_tokens: float | None = None
    faithfulness: float | None = None
    answer_relevancy: float | None = None
    judged: int = 0
    cost_per_query_eur: float = 0.0  # local / free-tier models


def summarize(variant: str, mode: Mode, results: Sequence[QuestionResult]) -> VariantSummary:
    answerable = [r for r in results if r.answerable]
    to_refuse = [r for r in results if r.should_refuse]
    latencies = [r.latency_ms for r in results]
    summary = VariantSummary(
        variant=variant,
        mode=mode,
        n=len(results),
        hit_at_5=rate([hit_at_k(r.retrieved, r.expected) for r in answerable]),
        mrr_at_5=mean([reciprocal_rank(r.retrieved, r.expected) for r in answerable]),
        context_precision=mean([context_precision(r.retrieved, r.expected) for r in answerable]),
        context_recall=mean([context_recall(r.retrieved, r.expected) for r in answerable]),
        correct_refusal_rate=rate([r.refused for r in to_refuse]),
        false_refusal_rate=rate([r.refused for r in answerable]),
        latency_p50_ms=percentile(latencies, 50),
        latency_p95_ms=percentile(latencies, 95),
    )
    if mode == "full":
        with_service = [r for r in results if r.expected_service_type]
        cit = [citation_precision(r.cited, r.expected) for r in answerable]
        summary.router_accuracy = rate([r.route == r.expected_route for r in results])
        summary.service_type_accuracy = rate(
            [r.service_type == r.expected_service_type for r in with_service]
        )
        summary.citation_precision = mean([c for c in cit if c is not None])
        summary.avg_tokens = mean([float(r.input_tokens + r.output_tokens) for r in results])
        faith = [r.faithfulness for r in results if r.faithfulness is not None]
        relevancy = [r.answer_relevancy for r in results if r.answer_relevancy is not None]
        if relevancy:
            summary.faithfulness = mean(faith)
            summary.answer_relevancy = mean(relevancy)
            summary.judged = len(relevancy)
    return summary


def _fmt(value: float | None, pct: bool = False) -> str:
    if value is None or value != value:  # None or NaN
        return "–"
    return f"{value:.1%}" if pct else f"{value:.0f}"


def summary_table(summaries: Sequence[VariantSummary]) -> str:
    full = any(s.mode == "full" for s in summaries)
    judged = any(s.judged for s in summaries)
    headers = [
        "Variant",
        "Hit@5",
        "MRR@5",
        "Ctx precision",
        "Ctx recall",
        "Correct refusals",
        "False refusals",
    ]
    if judged:
        headers += ["Faithfulness", "Answer relevancy"]
    if full:
        headers += ["Router acc.", "Service acc.", "Citation prec.", "Avg tokens"]
    headers += ["p50 (ms)", "p95 (ms)", "Cost/query"]
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    for s in summaries:
        row = [
            f"`{s.variant}`",
            _fmt(s.hit_at_5, True),
            f"{s.mrr_at_5:.3f}",
            _fmt(s.context_precision, True),
            _fmt(s.context_recall, True),
            _fmt(s.correct_refusal_rate, True),
            _fmt(s.false_refusal_rate, True),
        ]
        if judged:
            row += [_fmt(s.faithfulness, True), _fmt(s.answer_relevancy, True)]
        if full:
            row += [
                _fmt(s.router_accuracy, True),
                _fmt(s.service_type_accuracy, True),
                _fmt(s.citation_precision, True),
                _fmt(s.avg_tokens),
            ]
        row += [_fmt(s.latency_p50_ms), _fmt(s.latency_p95_ms), f"{s.cost_per_query_eur:.2f} €"]
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def load_chunk_index(path: Path) -> tuple[dict[str, Key], dict[Key, str]]:
    """From the ingestion output: chunk_id -> (doc_id, section), and key -> passage text."""
    keys: dict[str, Key] = {}
    passages: dict[Key, list[str]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        key = (row["doc_id"], row["section"])
        keys[row["chunk_id"]] = key
        passages.setdefault(key, []).append(f"{row['title']} — {row['section']}\n{row['content']}")
    return keys, {k: "\n".join(v) for k, v in passages.items()}


def run_retrieval(
    questions: Sequence[EvalQuestion],
    variant: str,
    settings: Settings,
    embedder: Embedder,
    reranker: Reranker | None,
) -> list[QuestionResult]:
    retriever = build_retriever(settings, embedder, reranker)
    results: list[QuestionResult] = []
    for q in questions:
        start = time.perf_counter()
        chunks = [
            c
            for c in retriever.search(q.question, settings.top_k).chunks
            if is_relevant(c, settings)
        ]
        results.append(
            QuestionResult(
                id=q.id,
                category=q.category,
                variant=variant,
                mode="retrieval",
                should_refuse=q.should_refuse,
                refused=not chunks,
                expected_route=q.expected_route,
                retrieved=[(c.doc_id, c.section) for c in chunks],
                expected=[s.key for s in q.expected_sources],
                latency_ms=(time.perf_counter() - start) * 1000,
            )
        )
    return results


def run_full(
    questions: Sequence[EvalQuestion],
    variant: str,
    settings: Settings,
    embedder: Embedder,
    reranker: Reranker | None,
    llm: LLMClient,
    chunk_keys: dict[str, Key],
    progress: Progress,
) -> list[QuestionResult]:
    agent = build_agent(build_retriever(settings, embedder, reranker), llm, settings)
    results: list[QuestionResult] = []
    for i, q in enumerate(questions, start=1):
        start = time.perf_counter()
        answer = agent.ask(q.question, city=q.city)
        latency = (time.perf_counter() - start) * 1000
        route_step = next((s for s in answer.trace if s.name == "route"), None)
        search_step = next((s for s in answer.trace if s.name == "tool:rag_search"), None)
        chunk_ids = search_step.details.get("chunk_ids", []) if search_step else []
        results.append(
            QuestionResult(
                id=q.id,
                category=q.category,
                variant=variant,
                mode="full",
                should_refuse=q.should_refuse,
                refused=answer.refused,
                expected_route=q.expected_route,
                route=answer.route,
                expected_service_type=q.expected_service_type,
                service_type=route_step.details.get("service_type") if route_step else None,
                retrieved=[chunk_keys[c] for c in chunk_ids if c in chunk_keys],
                cited=[(c.doc_id, c.section) for c in answer.citations],
                expected=[s.key for s in q.expected_sources],
                latency_ms=latency,
                input_tokens=sum(s.input_tokens or 0 for s in answer.trace),
                output_tokens=sum(s.output_tokens or 0 for s in answer.trace),
                answer=answer.answer,
            )
        )
        progress(
            f"[{variant}] {i}/{len(questions)} {q.id} route={answer.route} "
            f"refused={answer.refused} {latency:.0f} ms"
        )
    return results


def judge_results(
    results: Sequence[QuestionResult],
    questions: Sequence[EvalQuestion],
    judge: Judge,
    passages: dict[Key, str],
    progress: Progress,
) -> list[QuestionResult]:
    """Add faithfulness / answer relevancy to answered (non-refused) results."""
    by_id = {q.id: q for q in questions}
    judged: list[QuestionResult] = []
    for i, r in enumerate(results, start=1):
        if r.refused or r.route == "off_topic" or not r.answer or r.id not in by_id:
            judged.append(r)
            continue
        contexts = [passages[k] for k in dict.fromkeys(r.retrieved) if k in passages]
        try:
            scores = judge.score(by_id[r.id].question, r.answer, contexts)
        except Exception as exc:  # one failed judgement must not lose the whole run
            progress(f"[judge] {r.id} failed: {exc}")
            judged.append(r)
            continue
        judged.append(
            r.model_copy(
                update={
                    "faithfulness": scores.faithfulness,
                    "answer_relevancy": scores.answer_relevancy,
                }
            )
        )
        progress(
            f"[judge] {i}/{len(results)} {r.id} faithfulness={scores.faithfulness} "
            f"relevancy={scores.answer_relevancy:.3f}"
        )
    return judged


def write_results(path: Path, results: Sequence[QuestionResult]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for r in results:
            f.write(r.model_dump_json() + "\n")


def load_results(path: Path) -> list[QuestionResult]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [QuestionResult.model_validate_json(line) for line in lines if line.strip()]


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--variant", choices=list(VARIANTS), default="hybrid_rerank_filters")
    parser.add_argument("--all-variants", action="store_true")
    parser.add_argument("--mode", choices=["retrieval", "full"], default="retrieval")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--questions", type=Path, default=ROOT / "eval" / "questions.jsonl")
    parser.add_argument("--out", type=Path, default=ROOT / "eval" / "results")
    parser.add_argument("--judge", action="store_true", help="full mode: add LLM-judge metrics")
    parser.add_argument(
        "--judge-existing",
        action="store_true",
        help="judge saved full-mode results instead of running the agent again",
    )
    args = parser.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    logging.basicConfig(level=logging.WARNING)

    mode: Mode = "full" if args.judge_existing else args.mode
    use_judge = args.judge or args.judge_existing
    questions = load_questions(args.questions)[: args.limit]
    variants = list(VARIANTS) if args.all_variants else [args.variant]
    base = get_settings()
    embedder = get_embedder(base)
    reranker = CrossEncoderReranker(
        base.reranker_model, device=base.reranker_device, batch_size=base.reranker_batch_size
    )
    llm = get_llm_client(base) if mode == "full" and not args.judge_existing else None
    chunk_keys, passages = load_chunk_index(base.data_dir / "processed" / "chunks.jsonl")
    args.out.mkdir(parents=True, exist_ok=True)
    judge = (
        Judge(
            get_judge_client(base),
            embedder,
            base.judge_model,
            cache_path=args.out / "judge_cache.jsonl",
        )
        if use_judge
        else None
    )

    def say(msg: str) -> None:
        print(msg, flush=True)

    summaries: list[VariantSummary] = []
    for variant in variants:
        settings = settings_for_variant(base, variant)
        if args.judge_existing:
            results = load_results(args.out / f"full_{variant}.jsonl")
        elif mode == "full":
            assert llm is not None
            results = run_full(
                questions, variant, settings, embedder, reranker, llm, chunk_keys, say
            )
        else:
            results = run_retrieval(questions, variant, settings, embedder, reranker)
        if judge is not None:
            results = judge_results(results, questions, judge, passages, say)
        write_results(args.out / f"{mode}_{variant}.jsonl", results)
        summary = summarize(variant, mode, results)
        summaries.append(summary)
        say(summary_table([summary]))

    table = summary_table(summaries)
    judge_note = f", judge `{base.judge_model}` ({base.judge_provider})" if use_judge else ""
    header = (
        f"# Evaluation — mode `{mode}`\n\n{len(questions)} questions, "
        f"LLM `{base.llm_model}` ({base.llm_provider}), embeddings `{base.embedding_model}`, "
        f"reranker `{base.reranker_model}`, top-k {base.top_k}{judge_note}.\n\n"
    )
    name = f"{mode}_summary.md" if args.all_variants else f"{mode}_{variants[0]}.md"
    (args.out / name).write_text(header + table + "\n", encoding="utf-8")
    say(f"\n{table}\n\nWritten to {args.out / name}")

"""Per-question results and their aggregation into metrics with confidence intervals.

Every metric is a function of a list of `QuestionResult` (one per question). With
repeated runs (LLM variance), each repeat is scored separately; the reported value is
the mean over repeats, the CI comes from a bootstrap over *questions* (all repeats of a
question are resampled together), and the spread over repeats is reported as mean ± std.
"""

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, Field

from caremind.evaluation.metrics import (
    Key,
    citation_precision,
    context_precision,
    context_recall,
    hit_at_k,
    mean,
    ndcg_at_k,
    percentile,
    precision_recall_f1,
    rate,
    recall_at_k,
    reciprocal_rank,
)
from caremind.evaluation.stats import N_RESAMPLES, SEED, bootstrap_ci, mean_std

Mode = Literal["retrieval", "full"]
Kind = Literal["pct", "score", "ms", "count"]
RETRIEVAL_MAX_K = 10


class QuestionResult(BaseModel):
    id: str
    category: str
    language: str = "fr"
    variant: str
    mode: Mode
    repeat: int = 0
    should_refuse: bool
    refused: bool
    expected_route: str
    route: str | None = None
    expected_service_type: str | None = None
    service_type: str | None = None
    retrieved: list[Key]
    retrieved_scores: list[float] = Field(default_factory=list)
    expected: list[Key]
    cited: list[Key] = Field(default_factory=list)
    raw_citations: list[int] = Field(default_factory=list)
    n_sources: int = 0
    latency_ms: float
    step_latency_ms: dict[str, float] = Field(default_factory=dict)
    input_tokens: int = 0
    output_tokens: int = 0
    answer: str = ""
    faithfulness: float | None = None
    answer_relevancy: float | None = None
    judge_claims: int | None = None
    error: str | None = None

    @property
    def answerable(self) -> bool:
        return not self.should_refuse

    @property
    def needs_judge(self) -> bool:
        """An answer was generated (not refused, not off-topic) and is not judged yet."""
        return (
            self.mode == "full"
            and not self.refused
            and self.route != "off_topic"
            and bool(self.answer)
            and self.answer_relevancy is None
        )


Subset = Callable[[QuestionResult], bool]
Score = Callable[[Sequence[QuestionResult]], float]


@dataclass(frozen=True)
class MetricSpec:
    name: str
    label: str
    kind: Kind
    score: Score
    subset: Subset = lambda r: True


class MetricResult(BaseModel):
    label: str
    kind: Kind
    value: float
    low: float
    high: float
    n: int
    repeat_mean: float
    repeat_std: float


def _has_sources(r: QuestionResult) -> bool:
    return r.answerable and bool(r.expected)


def _answerable(r: QuestionResult) -> bool:
    return r.answerable


def _with_service(r: QuestionResult) -> bool:
    return r.expected_service_type is not None


def _expects_answer(r: QuestionResult) -> bool:
    return r.answerable and r.expected_route != "off_topic"


def _mean_of(values: Sequence[float | None]) -> float:
    clean = [v for v in values if v is not None]
    return mean(clean) if clean else math.nan


def citation_validity(results: Sequence[QuestionResult]) -> float:
    """Share of [n] markers written by the model that point to an existing source."""
    total = sum(len(r.raw_citations) for r in results)
    valid = sum(1 for r in results for n in r.raw_citations if 1 <= n <= r.n_sources)
    return valid / total if total else math.nan


def no_citation_rate(results: Sequence[QuestionResult]) -> float:
    """Among generated (non-refused) answers, the share citing no source at all."""
    answered = [r for r in results if not r.refused and r.route != "off_topic"]
    return rate([not r.cited for r in answered])


def _refusal(results: Sequence[QuestionResult], part: int) -> float:
    prf = precision_recall_f1([r.refused for r in results], [r.should_refuse for r in results])
    return prf[part]


def _hit_score(k: int) -> Score:
    def score(rs: Sequence[QuestionResult]) -> float:
        return rate([hit_at_k(r.retrieved[:k], r.expected) for r in rs])

    return score


def _recall_score(k: int) -> Score:
    def score(rs: Sequence[QuestionResult]) -> float:
        return mean([recall_at_k(r.retrieved, r.expected, k) for r in rs])

    return score


def metric_specs(mode: Mode, top_k: int) -> list[MetricSpec]:
    max_k = RETRIEVAL_MAX_K if mode == "retrieval" else top_k
    specs: list[MetricSpec] = [
        MetricSpec(f"hit_at_{k}", f"Hit@{k}", "pct", _hit_score(k), _has_sources)
        for k in range(1, max_k + 1)
    ]
    specs += [
        MetricSpec(f"recall_at_{k}", f"Recall@{k}", "pct", _recall_score(k), _has_sources)
        for k in range(1, max_k + 1)
    ]
    specs += [
        MetricSpec(
            "mrr",
            f"MRR@{max_k}",
            "score",
            lambda rs: mean([reciprocal_rank(r.retrieved[:max_k], r.expected) for r in rs]),
            _has_sources,
        ),
        MetricSpec(
            "ndcg_at_5",
            "nDCG@5",
            "score",
            lambda rs: mean([ndcg_at_k(r.retrieved, r.expected, 5) for r in rs]),
            _has_sources,
        ),
        MetricSpec(
            "context_precision",
            f"Context precision@{top_k}",
            "pct",
            lambda rs: mean([context_precision(r.retrieved[:top_k], r.expected) for r in rs]),
            _has_sources,
        ),
        MetricSpec(
            "context_recall",
            f"Context recall@{top_k}",
            "pct",
            lambda rs: mean([context_recall(r.retrieved[:top_k], r.expected) for r in rs]),
            _has_sources,
        ),
        MetricSpec("refusal_precision", "Refusal precision", "pct", lambda rs: _refusal(rs, 0)),
        MetricSpec("refusal_recall", "Refusal recall", "pct", lambda rs: _refusal(rs, 1)),
        MetricSpec("refusal_f1", "Refusal F1", "pct", lambda rs: _refusal(rs, 2)),
        MetricSpec(
            "false_refusal_rate",
            "False refusal rate",
            "pct",
            lambda rs: rate([r.refused for r in rs]),
            _answerable,
        ),
    ]
    if mode == "full":
        specs += [
            MetricSpec(
                "router_accuracy",
                "Router accuracy",
                "pct",
                lambda rs: rate([r.route == r.expected_route for r in rs]),
            ),
            MetricSpec(
                "service_type_accuracy",
                "Provider type accuracy",
                "pct",
                lambda rs: rate([r.service_type == r.expected_service_type for r in rs]),
                _with_service,
            ),
            MetricSpec("citation_validity", "Valid citations", "pct", citation_validity),
            MetricSpec(
                "no_citation_rate",
                "Answers without citation",
                "pct",
                no_citation_rate,
                _expects_answer,
            ),
            MetricSpec(
                "citation_precision",
                "Citation precision",
                "pct",
                lambda rs: _mean_of([citation_precision(r.cited, r.expected) for r in rs]),
                _has_sources,
            ),
            MetricSpec(
                "faithfulness",
                "Faithfulness",
                "pct",
                lambda rs: _mean_of([r.faithfulness for r in rs]),
            ),
            MetricSpec(
                "answer_relevancy",
                "Answer relevancy",
                "pct",
                lambda rs: _mean_of([r.answer_relevancy for r in rs]),
            ),
            MetricSpec(
                "tokens_per_query",
                "Tokens / query",
                "count",
                lambda rs: mean([float(r.input_tokens + r.output_tokens) for r in rs]),
            ),
        ]
    specs += [
        MetricSpec(
            "latency_p50_ms",
            "Latency p50",
            "ms",
            lambda rs: percentile([r.latency_ms for r in rs], 50),
        ),
        MetricSpec(
            "latency_p95_ms",
            "Latency p95",
            "ms",
            lambda rs: percentile([r.latency_ms for r in rs], 95),
        ),
    ]
    return specs


def group_by_question(results: Sequence[QuestionResult]) -> list[list[QuestionResult]]:
    """One row per question (first-seen order), its results sorted by repeat."""
    groups: dict[str, list[QuestionResult]] = {}
    for r in results:
        groups.setdefault(r.id, []).append(r)
    return [sorted(g, key=lambda r: r.repeat) for g in groups.values()]


def _per_repeat(rows: Sequence[Sequence[QuestionResult]], score: Score) -> list[float]:
    repeats = max((len(row) for row in rows), default=0)
    return [score([row[i] for row in rows if len(row) > i]) for i in range(repeats)]


def _nan_mean(values: Sequence[float]) -> float:
    clean = [v for v in values if not math.isnan(v)]
    return sum(clean) / len(clean) if clean else math.nan


RowStatistic = Callable[[Sequence[Sequence[QuestionResult]]], float]


def repeat_statistic(score: Score) -> RowStatistic:
    """Statistic over question rows: the score of each repeat, averaged over repeats."""

    def statistic(sample: Sequence[Sequence[QuestionResult]]) -> float:
        return _nan_mean(_per_repeat(sample, score))

    return statistic


def summarize(
    results: Sequence[QuestionResult],
    mode: Mode,
    top_k: int,
    n_resamples: int = N_RESAMPLES,
    seed: int = SEED,
) -> dict[str, MetricResult]:
    rows = group_by_question(results)
    summary: dict[str, MetricResult] = {}
    for spec in metric_specs(mode, top_k):
        subset = [row for row in rows if spec.subset(row[0])]
        estimate = bootstrap_ci(
            subset, repeat_statistic(spec.score), n_resamples=n_resamples, seed=seed
        )
        repeat_mean, repeat_std = mean_std(_per_repeat(subset, spec.score))
        summary[spec.name] = MetricResult(
            label=spec.label,
            kind=spec.kind,
            value=estimate.value,
            low=estimate.low,
            high=estimate.high,
            n=estimate.n,
            repeat_mean=repeat_mean,
            repeat_std=repeat_std,
        )
    return summary


def format_value(value: float, kind: Kind) -> str:
    if math.isnan(value):
        return "–"
    if kind == "pct":
        return f"{value:.1%}"
    if kind == "ms":
        return f"{value:,.0f} ms"
    if kind == "count":
        return f"{value:,.0f}"
    return f"{value:.3f}"


def summary_markdown(
    title: str, summary: dict[str, MetricResult], repeats: int, context: str = ""
) -> str:
    header = "| Metric | Value | 95 % CI | n |"
    sep = "|---|---|---|---|"
    if repeats > 1:
        header += f" Mean ± std over {repeats} repeats |"
        sep += "---|"
    lines = (
        [f"# {title}", "", context, "", header, sep] if context else [f"# {title}", "", header, sep]
    )
    for m in summary.values():
        ci = (
            "–"
            if math.isnan(m.low)
            else f"[{format_value(m.low, m.kind)}, {format_value(m.high, m.kind)}]"
        )
        line = f"| {m.label} | {format_value(m.value, m.kind)} | {ci} | {m.n} |"
        if repeats > 1:
            spread = (
                "–"
                if math.isnan(m.repeat_mean)
                else f"{format_value(m.repeat_mean, m.kind)} ± {format_value(m.repeat_std, m.kind)}"
            )
            line += f" {spread} |"
        lines.append(line)
    return "\n".join(lines) + "\n"


def summary_dict(summary: dict[str, MetricResult]) -> dict[str, Any]:
    """JSON-safe dump (NaN becomes null)."""
    return {
        name: {
            k: (None if isinstance(v, float) and math.isnan(v) else v)
            for k, v in m.model_dump().items()
        }
        for name, m in summary.items()
    }

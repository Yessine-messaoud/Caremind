"""Paired comparison of two runs on the same questions.

For every metric both runs share: B - A with a paired bootstrap CI (questions resampled
jointly), and an exact McNemar p-value for binary per-question metrics (Hit@k, refusal).
A difference is called significant only when its CI excludes 0.
"""

import math
from collections.abc import Callable, Sequence

from pydantic import BaseModel

from caremind.evaluation.metrics import hit_at_k
from caremind.evaluation.stats import SEED, mcnemar_exact, paired_bootstrap
from caremind.evaluation.summary import (
    Kind,
    Mode,
    QuestionResult,
    format_value,
    group_by_question,
    metric_specs,
    repeat_statistic,
)

# Per-question binary outcome (first repeat) for the metrics where McNemar applies.
BinaryOutcome = Callable[[QuestionResult], bool]


def _hit_outcome(k: int) -> BinaryOutcome:
    def outcome(r: QuestionResult) -> bool:
        return hit_at_k(r.retrieved[:k], r.expected)

    return outcome


def _binary_outcomes() -> dict[str, BinaryOutcome]:
    outcomes = {f"hit_at_{k}": _hit_outcome(k) for k in range(1, 11)}
    outcomes["false_refusal_rate"] = lambda r: r.refused
    outcomes["router_accuracy"] = lambda r: r.route == r.expected_route
    return outcomes


class MetricComparison(BaseModel):
    name: str
    label: str
    kind: Kind
    a: float
    b: float
    diff: float
    low: float
    high: float
    n: int
    p_value: float | None = None
    significant: bool


def compare_results(
    results_a: Sequence[QuestionResult],
    results_b: Sequence[QuestionResult],
    mode: Mode,
    top_k: int,
    seed: int = SEED,
) -> list[MetricComparison]:
    rows_a = {row[0].id: row for row in group_by_question(results_a)}
    rows_b = {row[0].id: row for row in group_by_question(results_b)}
    common = [qid for qid in rows_a if qid in rows_b]
    binary = _binary_outcomes()
    comparisons: list[MetricComparison] = []
    for spec in metric_specs(mode, top_k):
        ids = [qid for qid in common if spec.subset(rows_a[qid][0])]
        if not ids:
            continue
        a_rows = [rows_a[qid] for qid in ids]
        b_rows = [rows_b[qid] for qid in ids]

        diff = paired_bootstrap(a_rows, b_rows, repeat_statistic(spec.score), seed=seed)
        p_value = None
        if spec.name in binary:
            outcome = binary[spec.name]
            p_value = mcnemar_exact(
                [outcome(r[0]) for r in a_rows], [outcome(r[0]) for r in b_rows]
            )
        comparisons.append(
            MetricComparison(
                name=spec.name,
                label=spec.label,
                kind=spec.kind,
                a=diff.a,
                b=diff.b,
                diff=diff.diff,
                low=diff.low,
                high=diff.high,
                n=diff.n,
                p_value=p_value,
                significant=diff.significant,
            )
        )
    return comparisons


def _signed(value: float, kind: Kind) -> str:
    if math.isnan(value):
        return "–"
    if kind == "pct":
        return f"{value * 100:+.1f} pts"
    if kind == "ms":
        return f"{value:+,.0f} ms"
    if kind == "count":
        return f"{value:+,.0f}"
    return f"{value:+.3f}"


def comparison_markdown(run_a: str, run_b: str, comparisons: Sequence[MetricComparison]) -> str:
    lines = [
        f"# `{run_b}` vs `{run_a}`",
        "",
        "B - A on the questions both runs share; 95 % paired bootstrap CI (1,000 resamples); "
        "McNemar exact test for binary metrics (first repeat). **Significant** = CI excludes 0.",
        "",
        "| Metric | A | B | B - A | 95 % CI | McNemar p | n | |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for c in comparisons:
        ci = "–" if math.isnan(c.low) else f"[{_signed(c.low, c.kind)}, {_signed(c.high, c.kind)}]"
        p = "–" if c.p_value is None else f"{c.p_value:.3f}"
        lines.append(
            f"| {c.label} | {format_value(c.a, c.kind)} | {format_value(c.b, c.kind)} "
            f"| {_signed(c.diff, c.kind)} | {ci} | {p} | {c.n} "
            f"| {'**significant**' if c.significant else ''} |"
        )
    return "\n".join(lines) + "\n"

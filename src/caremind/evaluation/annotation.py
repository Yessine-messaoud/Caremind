"""Human annotation of answers, to validate the LLM judge.

A fixed-seed sample of answers, stratified by category, is rated by a human:
faithful (yes/no), relevance (1-3), refusal decision correct (yes/no). Agreement with
the judge (and with the automatic refusal check) is reported as % agreement and Cohen's
kappa per criterion.

Judge scores are continuous; they are mapped to the human scale with fixed, documented
thresholds: faithful when faithfulness >= 1.0 (every claim supported); relevance
1 / 2 / 3 below 0.70 / below 0.85 / above.
"""

import json
import random
from collections import defaultdict
from collections.abc import Hashable, Sequence
from pathlib import Path

from pydantic import BaseModel, Field

from caremind.evaluation.stats import SEED, agreement, cohen_kappa
from caremind.evaluation.summary import QuestionResult

FAITHFUL_THRESHOLD = 1.0
RELEVANCE_BINS = (0.70, 0.85)


class Annotation(BaseModel):
    id: str
    repeat: int = 0
    faithful: bool | None = None  # None: not applicable (refusal, off-topic)
    relevance: int | None = Field(default=None, ge=1, le=3)
    refusal_correct: bool
    comment: str = ""


class CriterionAgreement(BaseModel):
    criterion: str
    n: int
    agreement: float
    kappa: float


def stratified_sample(
    results: Sequence[QuestionResult], n: int = 40, seed: int = SEED
) -> list[QuestionResult]:
    """`n` results of the first repeat, allocated to categories in proportion to their size
    (largest remainder, at least one per category), drawn with a fixed seed."""
    pool = [r for r in results if r.repeat == 0]
    by_category: dict[str, list[QuestionResult]] = defaultdict(list)
    for r in sorted(pool, key=lambda r: r.id):
        by_category[r.category].append(r)
    n = min(n, len(pool))
    quotas = {c: max(1, n * len(rs) // len(pool)) for c, rs in by_category.items()}
    remainders = sorted(by_category, key=lambda c: -((n * len(by_category[c])) % len(pool)))
    i = 0
    while sum(quotas.values()) < n:
        c = remainders[i % len(remainders)]
        if quotas[c] < len(by_category[c]):
            quotas[c] += 1
        i += 1
    while sum(quotas.values()) > n:
        c = max(quotas, key=lambda c: quotas[c])
        quotas[c] -= 1
    rng = random.Random(seed)
    sample: list[QuestionResult] = []
    for category in sorted(by_category):
        sample += rng.sample(by_category[category], quotas[category])
    rng.shuffle(sample)
    return sample


def relevance_bucket(score: float) -> int:
    low, high = RELEVANCE_BINS
    return 1 if score < low else 2 if score < high else 3


def judge_agreement(
    annotations: Sequence[Annotation], results: Sequence[QuestionResult]
) -> list[CriterionAgreement]:
    by_key = {(r.id, r.repeat): r for r in results}
    pairs: dict[str, tuple[list[Hashable], list[Hashable]]] = {
        "faithful": ([], []),
        "relevance": ([], []),
        "refusal_correct": ([], []),
    }
    for a in annotations:
        r = by_key.get((a.id, a.repeat))
        if r is None:
            continue
        if a.faithful is not None and r.faithfulness is not None:
            pairs["faithful"][0].append(a.faithful)
            pairs["faithful"][1].append(r.faithfulness >= FAITHFUL_THRESHOLD)
        if a.relevance is not None and r.answer_relevancy is not None:
            pairs["relevance"][0].append(a.relevance)
            pairs["relevance"][1].append(relevance_bucket(r.answer_relevancy))
        pairs["refusal_correct"][0].append(a.refusal_correct)
        pairs["refusal_correct"][1].append(r.refused == r.should_refuse)
    return [
        CriterionAgreement(
            criterion=name,
            n=len(human),
            agreement=agreement(human, machine),
            kappa=cohen_kappa(human, machine),
        )
        for name, (human, machine) in pairs.items()
    ]


def agreement_markdown(run_id: str, rows: Sequence[CriterionAgreement]) -> str:
    lines = [
        f"# Human vs judge agreement — `{run_id}`",
        "",
        f"Judge mapped to the human scale: faithful if faithfulness >= {FAITHFUL_THRESHOLD}; "
        f"relevance 1/2/3 below {RELEVANCE_BINS[0]} / below {RELEVANCE_BINS[1]} / above. "
        "Refusal: human verdict vs the automatic check (refused == should_refuse).",
        "",
        "| Criterion | n | Agreement | Cohen's kappa |",
        "|---|---|---|---|",
    ]
    for row in rows:
        kappa = "–" if row.kappa != row.kappa else f"{row.kappa:.2f}"
        agree = "–" if row.agreement != row.agreement else f"{row.agreement:.1%}"
        lines.append(f"| {row.criterion} | {row.n} | {agree} | {kappa} |")
    return "\n".join(lines) + "\n"


def load_annotations(path: Path) -> list[Annotation]:
    if not path.exists():
        return []
    lines = path.read_text(encoding="utf-8").splitlines()
    return [Annotation.model_validate(json.loads(line)) for line in lines if line.strip()]


def append_annotation(path: Path, annotation: Annotation) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(annotation.model_dump_json() + "\n")

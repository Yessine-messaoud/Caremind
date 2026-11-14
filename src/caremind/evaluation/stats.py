"""Statistics for evaluation runs (pure Python, no scipy).

- `bootstrap_ci`: percentile bootstrap confidence interval of any statistic computed on a
  sample of rows (questions). Resampling whole rows keeps ratio metrics (F1, precision)
  correct, which a per-question mean would not.
- `paired_bootstrap`: CI of the difference of a statistic between two runs on the same
  questions (rows resampled jointly).
- `mcnemar_exact`: exact McNemar test on paired binary outcomes (e.g. hit@5).
- `cohen_kappa`: agreement between two raters beyond chance.
"""

import math
import random
from collections import Counter
from collections.abc import Callable, Hashable, Sequence
from typing import TypeVar

from pydantic import BaseModel

T = TypeVar("T")
Statistic = Callable[[Sequence[T]], float]

N_RESAMPLES = 1000
SEED = 42


class Estimate(BaseModel):
    """A metric value with its 95 % bootstrap CI and the number of rows it rests on."""

    value: float
    low: float
    high: float
    n: int

    def format(self, pct: bool = True, digits: int = 1) -> str:
        if math.isnan(self.value):
            return "–"
        if pct:
            return f"{self.value:.{digits}%} [{self.low:.{digits}%}, {self.high:.{digits}%}]"
        return f"{self.value:.3f} [{self.low:.3f}, {self.high:.3f}]"


def _quantile(sorted_values: Sequence[float], q: float) -> float:
    position = (len(sorted_values) - 1) * q
    low, high = math.floor(position), math.ceil(position)
    return sorted_values[low] + (sorted_values[high] - sorted_values[low]) * (position - low)


def bootstrap_ci(
    rows: Sequence[T],
    statistic: Callable[[Sequence[T]], float],
    n_resamples: int = N_RESAMPLES,
    seed: int = SEED,
    alpha: float = 0.05,
) -> Estimate:
    """Point estimate on `rows` and percentile CI over resamples (NaN resamples skipped)."""
    value = statistic(rows) if rows else math.nan
    if not rows or math.isnan(value):
        return Estimate(value=value, low=math.nan, high=math.nan, n=len(rows))
    rng = random.Random(seed)
    stats: list[float] = []
    for _ in range(n_resamples):
        sample = [rows[rng.randrange(len(rows))] for _ in rows]
        s = statistic(sample)
        if not math.isnan(s):
            stats.append(s)
    stats.sort()
    if not stats:
        return Estimate(value=value, low=math.nan, high=math.nan, n=len(rows))
    return Estimate(
        value=value,
        low=_quantile(stats, alpha / 2),
        high=_quantile(stats, 1 - alpha / 2),
        n=len(rows),
    )


class PairedDifference(BaseModel):
    """B - A on the same questions, with CI; significant when the CI excludes 0."""

    a: float
    b: float
    diff: float
    low: float
    high: float
    n: int
    p_value: float | None = None  # McNemar, for binary metrics

    @property
    def significant(self) -> bool:
        return not math.isnan(self.low) and (self.low > 0 or self.high < 0)


def paired_bootstrap(
    rows_a: Sequence[T],
    rows_b: Sequence[T],
    statistic: Callable[[Sequence[T]], float],
    n_resamples: int = N_RESAMPLES,
    seed: int = SEED,
    alpha: float = 0.05,
) -> PairedDifference:
    """Rows must be aligned (same question at the same index in both runs)."""
    if len(rows_a) != len(rows_b):
        raise ValueError("paired_bootstrap needs aligned rows")
    a, b = statistic(rows_a), statistic(rows_b)
    rng = random.Random(seed)
    n = len(rows_a)
    diffs: list[float] = []
    for _ in range(n_resamples):
        idx = [rng.randrange(n) for _ in range(n)]
        d = statistic([rows_b[i] for i in idx]) - statistic([rows_a[i] for i in idx])
        if not math.isnan(d):
            diffs.append(d)
    diffs.sort()
    low, high = (
        (_quantile(diffs, alpha / 2), _quantile(diffs, 1 - alpha / 2))
        if diffs
        else (math.nan, math.nan)
    )
    return PairedDifference(a=a, b=b, diff=b - a, low=low, high=high, n=n)


def mcnemar_exact(outcomes_a: Sequence[bool], outcomes_b: Sequence[bool]) -> float:
    """Two-sided exact McNemar p-value (binomial test on the discordant pairs)."""
    only_a = sum(x and not y for x, y in zip(outcomes_a, outcomes_b, strict=True))
    only_b = sum(y and not x for x, y in zip(outcomes_a, outcomes_b, strict=True))
    discordant = only_a + only_b
    if discordant == 0:
        return 1.0
    k = min(only_a, only_b)
    tail = sum(math.comb(discordant, i) for i in range(k + 1)) / (1 << discordant)
    return min(1.0, 2 * tail)


def cohen_kappa(rater_a: Sequence[Hashable], rater_b: Sequence[Hashable]) -> float:
    """Cohen's kappa; 1 = perfect agreement, 0 = chance level. NaN if undefined."""
    n = len(rater_a)
    if n == 0 or n != len(rater_b):
        return math.nan
    observed = sum(x == y for x, y in zip(rater_a, rater_b, strict=True)) / n
    count_a, count_b = Counter(rater_a), Counter(rater_b)
    expected = sum(count_a[c] * count_b[c] for c in count_a.keys() | count_b.keys()) / n**2
    if expected == 1:
        return 1.0 if observed == 1 else math.nan
    return (observed - expected) / (1 - expected)


def agreement(rater_a: Sequence[Hashable], rater_b: Sequence[Hashable]) -> float:
    n = len(rater_a)
    return sum(x == y for x, y in zip(rater_a, rater_b, strict=True)) / n if n else math.nan


def mean_std(values: Sequence[float]) -> tuple[float, float]:
    """Mean and sample standard deviation (0 for a single value), NaN-free inputs."""
    clean = [v for v in values if not math.isnan(v)]
    if not clean:
        return math.nan, math.nan
    mu = sum(clean) / len(clean)
    if len(clean) < 2:
        return mu, 0.0
    return mu, math.sqrt(sum((v - mu) ** 2 for v in clean) / (len(clean) - 1))

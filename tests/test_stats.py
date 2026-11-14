import math
from collections.abc import Sequence

import pytest

from caremind.evaluation.stats import (
    agreement,
    bootstrap_ci,
    cohen_kappa,
    mcnemar_exact,
    mean_std,
    paired_bootstrap,
)


def _mean(xs: Sequence[float]) -> float:
    return sum(xs) / len(xs)


def test_bootstrap_ci_brackets_the_estimate_and_is_reproducible() -> None:
    values = [1.0] * 30 + [0.0] * 10
    est = bootstrap_ci(values, _mean)
    assert est.value == pytest.approx(0.75)
    assert est.low < 0.75 < est.high
    assert est.low > 0.55
    assert est.high < 0.9
    assert est.n == 40
    assert bootstrap_ci(values, _mean) == est  # fixed seed


def test_bootstrap_ci_degenerate_cases() -> None:
    assert math.isnan(bootstrap_ci([], _mean).value)
    constant = bootstrap_ci([1.0] * 10, _mean)
    assert constant.low == constant.high == 1.0
    assert constant.format() == "100.0% [100.0%, 100.0%]"


def test_paired_bootstrap_detects_a_real_difference() -> None:
    a = [0.0] * 20 + [1.0] * 20
    b = [1.0] * 40
    diff = paired_bootstrap(a, b, _mean)
    assert diff.diff == pytest.approx(0.5)
    assert diff.significant
    same = paired_bootstrap(a, a, _mean)
    assert same.diff == 0.0
    assert not same.significant


def test_mcnemar_exact() -> None:
    assert mcnemar_exact([True, False], [True, False]) == 1.0
    # 0 vs 6 discordant pairs: p = 2 * (1/2)^6
    a = [False] * 6 + [True] * 10
    b = [True] * 16
    assert mcnemar_exact(a, b) == pytest.approx(2 / 64)
    # 3 vs 3 discordant: no evidence
    assert mcnemar_exact([True] * 3 + [False] * 3, [False] * 3 + [True] * 3) == 1.0


def test_cohen_kappa_and_agreement() -> None:
    assert cohen_kappa(["a", "b", "a"], ["a", "b", "a"]) == 1.0
    # Classic example: observed 0.7, expected 0.5 -> kappa 0.4
    human = [True] * 5 + [False] * 5
    judge = [True] * 4 + [False] + [True] * 2 + [False] * 3
    assert agreement(human, judge) == pytest.approx(0.7)
    assert cohen_kappa(human, judge) == pytest.approx(0.4)
    assert math.isnan(cohen_kappa([], []))


def test_mean_std() -> None:
    assert mean_std([1.0, 2.0, 3.0]) == (2.0, 1.0)
    assert mean_std([5.0]) == (5.0, 0.0)
    mu, sd = mean_std([])
    assert math.isnan(mu)
    assert math.isnan(sd)

"""
Wald-Wolfowitz runs test, generalized to run on any +1/-1 indicator
series -- for this bot, a lane's own hit/miss series (e.g. "was the digit
in Over 2's cold group, tick by tick") rather than a parity recoding.

Tests whether the streak LENGTH of same-outcome runs matches what pure
chance produces, given the observed split. Too few runs than chance means
momentum (once this lane starts hitting, it keeps hitting a beat longer
than chance); too many runs means alternation. A GATE like Ljung-Box: it
flags which regime is present and which way it points, but the ensemble
decides whether that lines up with the direction the quantitative votes
already settled on.
"""
from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass
class RunsTestResult:
    n: int
    n_pos: int
    n_neg: int
    runs: int
    expected_runs: float
    se_runs: float
    z: float
    p_value: float
    predicted_positive: bool  # which outcome (+1) the momentum/alternation call favors next
    significant: bool


def _normal_sf_two_sided(z: float) -> float:
    return 2.0 * (1.0 - 0.5 * (1.0 + math.erf(abs(z) / math.sqrt(2.0))))


def runs_test(series: list[int], alpha: float) -> RunsTestResult | None:
    n = len(series)
    if n < 30:
        return None

    n_pos = sum(1 for v in series if v == 1)
    n_neg = n - n_pos
    if n_pos == 0 or n_neg == 0:
        return None

    runs = 1
    for i in range(1, n):
        if series[i] != series[i - 1]:
            runs += 1

    expected_runs = (2.0 * n_pos * n_neg) / n + 1.0
    variance_num = 2.0 * n_pos * n_neg * (2.0 * n_pos * n_neg - n)
    variance_den = (n**2) * (n - 1)
    if variance_den == 0 or variance_num <= 0:
        return None
    se_runs = math.sqrt(variance_num / variance_den)
    if se_runs == 0:
        return None

    z = (runs - expected_runs) / se_runs
    p_value = _normal_sf_two_sided(z)

    last_pos = series[-1] == 1
    predicted_positive = last_pos if z < 0 else not last_pos

    return RunsTestResult(
        n=n,
        n_pos=n_pos,
        n_neg=n_neg,
        runs=runs,
        expected_runs=expected_runs,
        se_runs=se_runs,
        z=z,
        p_value=p_value,
        predicted_positive=predicted_positive,
        significant=p_value < alpha,
    )

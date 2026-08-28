from __future__ import annotations

import random

from src.stats.arma import evaluate as arma_evaluate
from src.stats.arma import fit as arma_fit
from src.stats.ljung_box import joint_autocorrelation_test
from src.stats.runs_test import runs_test


def uniform_indicator(n: int, seed: int, p: float = 0.3) -> list[int]:
    rng = random.Random(seed)
    return [1 if rng.random() < p else -1 for d in range(n)]


def ar1_indicator(n: int, seed: int, phi: float, p: float = 0.3) -> list[int]:
    """A +1/-1 indicator series whose underlying propensity follows an
    AR(1) process -- phi>0 gives momentum (streaky hits), phi<0 gives
    alternation."""
    rng = random.Random(seed)
    threshold = rng.gauss(0, 0.001)  # negligible constant offset
    state = 0.0
    out = []
    for _ in range(n):
        state = phi * state + rng.gauss(0, 1)
        out.append(1 if state > threshold else -1)
    return out


def test_ljung_box_uniform_mostly_not_significant() -> None:
    false_positives = 0
    trials = 100
    for seed in range(trials):
        series = uniform_indicator(600, seed + 10)
        result = joint_autocorrelation_test(series, lags=10, alpha=0.01)
        assert result is not None
        if result.significant:
            false_positives += 1
    assert false_positives / trials < 0.08


def test_ljung_box_detects_momentum() -> None:
    series = ar1_indicator(2000, seed=1, phi=0.6)
    result = joint_autocorrelation_test(series, lags=10, alpha=0.01)
    assert result is not None
    assert result.significant
    assert result.acf[0] > 0


def test_runs_test_detects_momentum_and_predicts_repeat() -> None:
    series = ar1_indicator(2000, seed=2, phi=0.7)
    result = runs_test(series, alpha=0.01)
    assert result is not None
    assert result.significant
    assert result.z < 0
    assert result.predicted_positive == (series[-1] == 1)


def test_runs_test_detects_alternation_and_predicts_flip() -> None:
    series = ar1_indicator(2000, seed=3, phi=-0.7)
    result = runs_test(series, alpha=0.01)
    assert result is not None
    assert result.significant
    assert result.z > 0
    assert result.predicted_positive != (series[-1] == 1)


def test_arma_fits_and_forecasts_on_uniform_noise() -> None:
    series = [float(x) for x in uniform_indicator(1000, seed=42)]
    result = arma_evaluate(series, ar_order=3, ma_order=0, p_fair=0.3, min_n=150)
    assert result is not None
    assert 0.0 < result.p_hat < 1.0
    assert not result.significant


def test_arma_detects_momentum_direction() -> None:
    series = [float(x) for x in ar1_indicator(3000, seed=5, phi=0.6)]
    result = arma_evaluate(series, ar_order=3, ma_order=0, p_fair=0.3, min_n=150)
    assert result is not None
    predicted_positive = result.p_hat > 0.3
    assert predicted_positive == (series[-1] == 1.0)


def test_arma_returns_none_below_min_sample() -> None:
    assert arma_fit([1.0, -1.0, 1.0], ar_order=3, ma_order=0, min_n=150) is None


def test_arma_with_ma_component_fits() -> None:
    series = [float(x) for x in ar1_indicator(3000, seed=6, phi=0.5)]
    result = arma_evaluate(series, ar_order=2, ma_order=1, p_fair=0.3, min_n=150)
    assert result is not None
    assert 0.0 < result.p_hat < 1.0


def test_arma_refuses_on_constant_series() -> None:
    # Regression test: a Digit Differs pick that hasn't occurred even once
    # in the window produces an all-"-1" indicator series. This must NOT
    # fit (which would floor its SE at an artificially tiny value and make
    # a literally unprecedented event look like the ensemble's most
    # confident vote) -- it must come back unavailable, like runs_test
    # already does for the same degenerate case.
    constant_series = [-1.0] * 500
    assert arma_fit(constant_series, ar_order=3, ma_order=0, min_n=150) is None
    assert arma_evaluate(constant_series, ar_order=3, ma_order=0, p_fair=0.1, min_n=150) is None
    assert arma_fit(constant_series, ar_order=2, ma_order=1, min_n=150) is None

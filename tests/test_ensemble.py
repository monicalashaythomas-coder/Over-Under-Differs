from __future__ import annotations

import random

from src.ensemble import Ensemble, Lane
from src.stats.markov import MarkovLayer


def make_ensemble(min_models_agreeing: int = 3, min_edge: float = 0.02) -> Ensemble:
    return Ensemble(
        alpha=0.01,
        min_edge=min_edge,
        min_edge_sigma_multiple=1.5,
        min_models_agreeing=min_models_agreeing,
        min_markov_state_count=20,
        ljung_box_lags=10,
        arma_ar_order=3,
        arma_ma_order=0,
        arma_min_n=150,
    )


def train_markov(digits: list[int], orders=(1, 2, 3)) -> MarkovLayer:
    markov = MarkovLayer(orders=orders)
    history: list[int] = []
    for d in digits:
        markov.observe(history, d)
        history.append(d)
    return markov


def uniform_digits(n: int, seed: int) -> list[int]:
    rng = random.Random(seed)
    return [rng.randint(0, 9) for _ in range(n)]


def biased_digits(n: int, seed: int, cold_digits: set[int], cold_weight: float) -> list[int]:
    rng = random.Random(seed)
    hot_digits = [d for d in range(10) if d not in cold_digits]
    weights = [cold_weight if d in cold_digits else (1.0 - cold_weight * len(cold_digits)) / len(hot_digits) for d in range(10)]
    return rng.choices(range(10), weights=weights, k=n)


def test_uniform_random_over_rarely_trades() -> None:
    ensemble = make_ensemble()
    trades = 0
    trials = 30
    for seed in range(trials):
        digits = uniform_digits(1000, seed + 5000)
        markov = train_markov(digits)
        weights = {"group_test": 1.0, "arma": 1.0, "markov_order_1": 1.0, "markov_order_2": 1.0, "markov_order_3": 1.0}
        result = ensemble.evaluate_over("R_10", digits, (0, 1, 2), markov, weights)
        if result.should_trade:
            trades += 1
    assert trades / trials < 0.15, f"trades too often on uniform noise: {trades}/{trials}"


def test_over_fires_on_strongly_cold_low_group() -> None:
    ensemble = make_ensemble(min_models_agreeing=3)
    digits = biased_digits(3000, seed=1, cold_digits={0, 1, 2}, cold_weight=0.03)
    markov = train_markov(digits)
    weights = {"group_test": 1.0, "arma": 1.0, "markov_order_1": 1.0, "markov_order_2": 1.0, "markov_order_3": 1.0}
    result = ensemble.evaluate_over("R_10", digits, (0, 1, 2), markov, weights)
    assert result.should_trade
    assert result.combined_edge is not None and result.combined_edge > 0
    assert result.lane == Lane.OVER


def test_under_fires_on_strongly_cold_high_group() -> None:
    ensemble = make_ensemble(min_models_agreeing=3)
    digits = biased_digits(3000, seed=2, cold_digits={7, 8, 9}, cold_weight=0.03)
    markov = train_markov(digits)
    weights = {"group_test": 1.0, "arma": 1.0, "markov_order_1": 1.0, "markov_order_2": 1.0, "markov_order_3": 1.0}
    result = ensemble.evaluate_under("R_10", digits, (7, 8, 9), markov, weights)
    assert result.should_trade
    assert result.lane == Lane.UNDER


def test_over_does_not_fire_when_group_runs_hot() -> None:
    # Low group running HOT (more than fair) is evidence AGAINST Over 2,
    # never a reason to trade (there's no mirrored contract for that).
    ensemble = make_ensemble(min_models_agreeing=3)
    digits = biased_digits(3000, seed=3, cold_digits={3, 4, 5, 6, 7, 8, 9}, cold_weight=0.03)
    markov = train_markov(digits)
    weights = {"group_test": 1.0, "arma": 1.0, "markov_order_1": 1.0, "markov_order_2": 1.0, "markov_order_3": 1.0}
    result = ensemble.evaluate_over("R_10", digits, (0, 1, 2), markov, weights)
    assert not result.should_trade


def test_differs_picks_no_digit_when_joint_chi2_not_significant() -> None:
    ensemble = make_ensemble()
    digits = uniform_digits(1000, seed=99)
    markov = train_markov(digits)
    weights = {"group_test": 1.0, "arma": 1.0, "markov_order_1": 1.0, "markov_order_2": 1.0, "markov_order_3": 1.0}
    result = ensemble.evaluate_differs("R_10", digits, markov, weights)
    assert result.picked_digit is None
    assert not result.should_trade


def test_differs_picks_the_coldest_digit_and_fires() -> None:
    ensemble = make_ensemble(min_models_agreeing=3)
    digits = biased_digits(4000, seed=4, cold_digits={7}, cold_weight=0.01)
    markov = train_markov(digits)
    weights = {"group_test": 1.0, "arma": 1.0, "markov_order_1": 1.0, "markov_order_2": 1.0, "markov_order_3": 1.0}
    result = ensemble.evaluate_differs("R_10", digits, markov, weights)
    assert result.picked_digit == 7
    assert result.should_trade
    assert abs(result.p_fair - 0.1) < 1e-9


def test_lanes_are_evaluated_independently() -> None:
    # A window cold on the low group but not on digit 5 or the high group
    # should fire Over 2 without also firing Under 7 or Differs on digit 5.
    ensemble = make_ensemble(min_models_agreeing=3)
    digits = biased_digits(3000, seed=6, cold_digits={0, 1, 2}, cold_weight=0.03)
    markov = train_markov(digits)
    weights = {"group_test": 1.0, "arma": 1.0, "markov_order_1": 1.0, "markov_order_2": 1.0, "markov_order_3": 1.0}
    over_result = ensemble.evaluate_over("R_10", digits, (0, 1, 2), markov, weights)
    under_result = ensemble.evaluate_under("R_10", digits, (7, 8, 9), markov, weights)
    assert over_result.should_trade
    assert not under_result.should_trade

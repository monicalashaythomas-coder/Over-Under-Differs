from __future__ import annotations

import random

from src.stats.digit_multinomial import estimate as digit_estimate
from src.stats.group_test import group_proportion_test


def uniform_digits(n: int, seed: int) -> list[int]:
    rng = random.Random(seed)
    return [rng.randint(0, 9) for _ in range(n)]


def biased_digits(n: int, seed: int, cold_digits: set[int], cold_weight: float) -> list[int]:
    """Digits drawn so that `cold_digits` collectively appear less often
    than a uniform 10-way split would predict."""
    rng = random.Random(seed)
    hot_digits = [d for d in range(10) if d not in cold_digits]
    weights = [cold_weight if d in cold_digits else (1.0 - cold_weight * len(cold_digits)) / len(hot_digits) for d in range(10)]
    return rng.choices(range(10), weights=weights, k=n)


def test_digit_multinomial_returns_none_below_min_sample() -> None:
    assert digit_estimate([1, 2, 3], alpha=0.01) is None


def test_digit_multinomial_uniform_mostly_not_significant() -> None:
    false_positives = 0
    trials = 100
    for seed in range(trials):
        digits = uniform_digits(1000, seed + 1000)
        result = digit_estimate(digits, alpha=0.01)
        assert result is not None
        assert len(result.probs) == 10
        assert abs(sum(result.probs) - 1.0) < 1e-9
        if result.joint_significant:
            false_positives += 1
    rate = false_positives / trials
    assert rate < 0.08, f"false positive rate too high: {rate}"


def test_digit_multinomial_detects_cold_group() -> None:
    digits = biased_digits(2000, seed=1, cold_digits={0, 1, 2}, cold_weight=0.04)
    result = digit_estimate(digits, alpha=0.01)
    assert result is not None
    assert result.joint_significant
    mean_cold_residual = sum(result.residuals[d] for d in (0, 1, 2)) / 3
    assert mean_cold_residual < 0


def test_group_proportion_test_returns_none_below_min_sample() -> None:
    assert group_proportion_test([1, 2, 3], group=(0, 1, 2), alpha=0.01) is None


def test_group_proportion_test_uniform_mostly_not_significant() -> None:
    false_positives = 0
    trials = 200
    for seed in range(trials):
        digits = uniform_digits(1000, seed + 2000)
        result = group_proportion_test(digits, group=(0, 1, 2), alpha=0.01)
        assert result is not None
        if result.significant:
            false_positives += 1
    rate = false_positives / trials
    assert rate < 0.05, f"false positive rate too high: {rate}"


def test_group_proportion_test_detects_cold_over_group() -> None:
    digits = biased_digits(2000, seed=2, cold_digits={0, 1, 2}, cold_weight=0.04)
    result = group_proportion_test(digits, group=(0, 1, 2), alpha=0.01)
    assert result is not None
    assert result.significant
    assert result.edge > 0  # p_fair - p_hat > 0 => group running cold => favors Over 2
    assert abs(result.p_fair - 0.3) < 1e-9


def test_group_proportion_test_detects_cold_under_group() -> None:
    digits = biased_digits(2000, seed=3, cold_digits={7, 8, 9}, cold_weight=0.04)
    result = group_proportion_test(digits, group=(7, 8, 9), alpha=0.01)
    assert result is not None
    assert result.significant
    assert result.edge > 0  # favors Under 7


def test_group_proportion_test_singleton_group_matches_differs_use_case() -> None:
    digits = biased_digits(3000, seed=4, cold_digits={5}, cold_weight=0.01)
    result = group_proportion_test(digits, group=(5,), alpha=0.01)
    assert result is not None
    assert result.significant
    assert abs(result.p_fair - 0.1) < 1e-9
    assert result.edge > 0

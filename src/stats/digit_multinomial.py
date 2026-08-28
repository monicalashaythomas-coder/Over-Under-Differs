"""
Per-digit multinomial frequency estimate over the rolling digit window.

This is the shared foundation every lane (Over 2, Under 7, Digit Differs)
reads from -- one pass over the window produces a probability estimate for
EACH of the 10 digits, not just a single even/odd split. Each digit's
estimate uses the full window (n ~ 1000 by design), so no lane's estimate
is starved for data -- what's genuinely thinner here is not sample size
per digit, it's the fact that 10 simultaneous per-digit significance
checks are being run against the same window, which inflates the chance
that *some* digit clears a per-digit alpha purely from chance (multiple
comparisons), not that any one digit's own estimate is unreliable.

`joint_significant` is the resolution to that: it's the SAME chi-square
goodness-of-fit test already used in the even/odd bot (see that project's
src/stats/chi_square.py), just exposing every digit's own standardized
residual instead of collapsing all 10 into one even/odd direction score.
The design decision, worked out in discussion before this was built: no
individual digit's residual is trusted as a real signal unless this joint
10-cell test is itself significant first -- a joint gate before any
individual-cell vote, the same "gate before vote" role chi-square already
plays for parity, just extended to cover all 10 cells before any ONE of
them is trusted. This is deliberately preferred over a flat Bonferroni
split (alpha/10 per digit): Bonferroni treats the 10 tests as independent,
but they're not -- they're 10 draws from the same multinomial that must
sum to 1, so a single joint test is the statistically honest way to
control the false-positive rate here, and it reuses machinery that's
already validated rather than inventing a new correction.

Recency weighting (`half_life`): with BUFFER_SIZE~1000, one new tick moves
an unweighted frequency estimate by only 1/n, so the Digit Differs pick
(argmin over probs, see ensemble.py) barely reacts to a genuine recent hot
run until it's had ~100+ ticks to accumulate. Passing a `half_life` (in
ticks) makes each observation's contribution decay exponentially by its
age -- age 0 (most recent tick) has weight 1, weight halves every
`half_life` ticks further back -- so a real shift in the last 50-100 ticks
can move the coldest-digit pick well before it would under equal
weighting, while still using the full window's shape rather than
truncating it outright. `half_life=None` (the default) reproduces the
original equal-weight behavior exactly.
"""
from __future__ import annotations

from dataclasses import dataclass

from scipy import stats as sp_stats

N_DIGITS = 10


@dataclass
class DigitMultinomialEstimate:
    n: int
    counts: list[float]  # length 10, (recency-weighted, if half_life given) counts observed
    probs: list[float]  # length 10, empirical p_hat per digit
    residuals: list[float]  # length 10, standardized residual per digit: (o - e) / sqrt(e)
    chi2_stat: float
    chi2_p_value: float
    df: int
    joint_significant: bool  # the Thread-A gate: True only if the WHOLE 10-cell test clears alpha


def _weighted_counts(digits: list[int], half_life: float | None) -> list[float]:
    """Per-digit counts, each observation weighted by recency. Weight is 1
    for the most recent tick (the end of `digits`) and halves every
    `half_life` ticks further back. Rescaled so the weighted counts sum to
    n, the same total as a plain count -- this keeps `expected = n/10` and
    the chi-square test's degrees-of-freedom/asymptotics meaningful instead
    of quietly shrinking the effective sample size every time half_life is
    tightened.
    """
    n = len(digits)
    counts = [0.0] * N_DIGITS
    if not half_life or half_life <= 0:
        for d in digits:
            counts[d] += 1.0
        return counts

    decay = 0.5 ** (1.0 / half_life)
    weight = 1.0
    total_weight = 0.0
    for d in reversed(digits):
        counts[d] += weight
        total_weight += weight
        weight *= decay

    scale = n / total_weight if total_weight else 1.0
    return [c * scale for c in counts]


def estimate(digits: list[int], alpha: float, half_life: float | None = None) -> DigitMultinomialEstimate | None:
    n = len(digits)
    if n < 100:
        # 10 cells means an average of n/10 per cell -- the same "don't
        # trust thin cells" floor as chi_square.py's n<30 for 2 cells,
        # scaled up for 5x as many cells (30 * 10/2 = 150, rounded down
        # slightly since real deployments run n~1000 anyway and this floor
        # mainly matters during cold start).
        return None

    counts = _weighted_counts(digits, half_life)
    expected = n / N_DIGITS

    chi2_stat, p_value = sp_stats.chisquare(counts, f_exp=[expected] * N_DIGITS)
    residuals = [(c - expected) / (expected**0.5) for c in counts]
    probs = [c / n for c in counts]

    return DigitMultinomialEstimate(
        n=n,
        counts=counts,
        probs=probs,
        residuals=residuals,
        chi2_stat=float(chi2_stat),
        chi2_p_value=float(p_value),
        df=N_DIGITS - 1,
        joint_significant=p_value < alpha,
    )

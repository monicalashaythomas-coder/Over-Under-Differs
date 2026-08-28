"""
Ljung-Box joint multi-lag autocorrelation test, generalized to run on ANY
numeric series -- not locked to a parity recoding the way the even/odd
bot's version was. Same math (see that project's version for the full
derivation), reworked here so every lane can point it at whichever series
is actually relevant to that lane:

- The RAW digit stream (values 0-9, mean-centered) -- one whole-window
  check, shared by all three lanes, answering "does this window show ANY
  joint-lag serial structure at all" independent of which contract type is
  being evaluated.
- A LANE INDICATOR series (+1/-1 for "in Over 2's cold group" or "in Under
  7's cold group") -- lane-specific, answering "does THIS particular
  group's hit/miss pattern show serial structure."

Still a GATE, not a directional vote by itself: it flags whether structure
exists and which lag carries most of it, but a caller (the ensemble) is
the one that turns that into an agree/disagree check against a proposed
direction.

Q = n(n+2) * sum_{k=1}^{h} r_k^2 / (n-k), asymptotically chi-square(h)
under the null of no autocorrelation up to lag h (Ljung & Box, 1978).
"""
from __future__ import annotations

from dataclasses import dataclass

from scipy import stats as sp_stats


@dataclass
class LjungBoxResult:
    n: int
    lags: int
    q_stat: float
    p_value: float
    acf: list[float]  # r_1 .. r_lags
    dominant_lag: int  # 1-indexed lag with the largest |autocorrelation|
    dominant_direction: float  # signed acf at dominant_lag
    significant: bool


def _sample_acf(x: list[float], lags: int) -> list[float]:
    n = len(x)
    mean = sum(x) / n
    centered = [v - mean for v in x]
    denom = sum(v * v for v in centered)
    if denom == 0:
        return [0.0] * lags
    out = []
    for k in range(1, lags + 1):
        num = sum(centered[t] * centered[t - k] for t in range(k, n))
        out.append(num / denom)
    return out


def joint_autocorrelation_test(series: list[float], lags: int, alpha: float) -> LjungBoxResult | None:
    n = len(series)
    if lags < 1 or n < max(50, 10 * lags):
        return None

    acf = _sample_acf(series, lags)
    q_stat = n * (n + 2) * sum((r**2) / (n - k) for k, r in enumerate(acf, start=1))
    p_value = float(sp_stats.chi2.sf(q_stat, df=lags))

    dominant_lag = max(range(1, lags + 1), key=lambda k: abs(acf[k - 1]))
    dominant_direction = acf[dominant_lag - 1]

    return LjungBoxResult(
        n=n,
        lags=lags,
        q_stat=float(q_stat),
        p_value=p_value,
        acf=acf,
        dominant_lag=dominant_lag,
        dominant_direction=dominant_direction,
        significant=p_value < alpha,
    )

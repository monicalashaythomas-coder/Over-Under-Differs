"""
ARMA(p, q) one-step-ahead forecaster, generalized to run on any real-valued
series -- for this bot, a lane's own +1/-1 indicator series (hit/miss for
Over 2 or Under 7's cold group).

Same fitting approach as the even/odd bot's version (see that project's
arma.py docstring for the full rationale): Yule-Walker for pure AR
(`ma_order=0`), the two-stage Hannan-Rissanen procedure for ARMA(p,q) with
q>0. Both are closed-form-ish (one linear solve, not an iterative
likelihood search), chosen specifically because this needs to be cheap
enough to refit from scratch every tick, for every lane, on every symbol.

`fit()` refuses (returns None) on a numerically constant series -- see the
comment at that check for why this matters specifically for Digit Differs,
where the picked digit can genuinely have zero occurrences in the fitted
window.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.linalg import toeplitz

P_FAIR_DEFAULT = 0.5


@dataclass
class ArmaCoeffs:
    ar: list[float]
    ma: list[float]
    intercept: float
    resid_var: float
    fitted_n: int
    last_residuals: list[float] = field(default_factory=list)


@dataclass
class ArmaResult:
    n: int
    p_hat: float
    edge: float
    se: float
    significant: bool
    coeffs: ArmaCoeffs


def _yule_walker(centered: np.ndarray, order: int) -> tuple[np.ndarray, float]:
    n = len(centered)
    acov = np.array([np.dot(centered[: n - k], centered[k:]) / n for k in range(order + 1)])
    if acov[0] == 0:
        return np.zeros(order), 0.0
    R = toeplitz(acov[:order])
    r = acov[1 : order + 1]
    try:
        phi = np.linalg.solve(R, r)
    except np.linalg.LinAlgError:
        phi = np.linalg.lstsq(R, r, rcond=None)[0]
    return phi, float(acov[0])


def _fit_ar(x: np.ndarray, order: int) -> tuple[np.ndarray, np.ndarray, float]:
    mean = x.mean()
    centered = x - mean
    phi, _ = _yule_walker(centered, order)
    fitted = np.array(
        [sum(phi[j] * centered[t - 1 - j] for j in range(order)) for t in range(order, len(x))]
    )
    residuals = centered[order:] - fitted
    resid_var = float(np.var(residuals)) if len(residuals) > 1 else float(centered.var())
    return phi, residuals, resid_var


def _fit_arma_hannan_rissanen(x: np.ndarray, p: int, q: int, long_ar_order: int) -> ArmaCoeffs | None:
    n = len(x)
    mean = x.mean()
    centered = x - mean

    _, long_resid, _ = _fit_ar(x, long_ar_order)
    offset = long_ar_order
    start = offset + q
    if n - start < max(10, p + q + 5):
        return None

    rows, targets = [], []
    for t in range(start, n):
        ar_lags = [centered[t - 1 - j] for j in range(p)]
        ma_lags = [long_resid[t - offset - 1 - j] for j in range(q)]
        rows.append([1.0] + ar_lags + ma_lags)
        targets.append(centered[t])

    A = np.array(rows)
    b = np.array(targets)
    coeffs, *_ = np.linalg.lstsq(A, b, rcond=None)
    intercept, ar, ma = coeffs[0], list(coeffs[1 : 1 + p]), list(coeffs[1 + p : 1 + p + q])

    fitted = A @ coeffs
    residuals = b - fitted
    resid_var = float(np.var(residuals)) if len(residuals) > 1 else 1.0
    last_residuals = list(residuals[-q:]) if q > 0 else []

    return ArmaCoeffs(
        ar=ar,
        ma=ma,
        intercept=float(intercept + mean * (1 - sum(ar))),
        resid_var=resid_var,
        fitted_n=len(residuals),
        last_residuals=last_residuals,
    )


def fit(series: list[float], ar_order: int, ma_order: int, min_n: int = 150) -> ArmaCoeffs | None:
    n = len(series)
    if ar_order < 1 or n < max(min_n, 5 * (ar_order + ma_order + 1)):
        return None
    x = np.array(series, dtype=float)

    if float(np.var(x)) <= 1e-12:
        # Degenerate window: the series is numerically constant throughout
        # -- for Digit Differs specifically, this happens when the picked
        # (coldest) digit didn't occur even once in the fitted window, so
        # its +1/-1 indicator series is all "miss." Yule-Walker would still
        # "fit" this fine (phi=0, resid_var=0 exactly), and forecast()'s
        # se = max(resid_var**0.5 / 2, 1e-4) floor would then treat a
        # literally unprecedented event as the TIGHTEST, most confident
        # vote in the whole ensemble -- backwards, since zero occurrences
        # deserves more caution, not less. Mark unavailable instead, the
        # same way runs_test.py already refuses when one outcome never
        # occurred in the window (its n_pos==0/n_neg==0 guard) -- this is
        # that same guard, generalized to a real-valued series instead of
        # counting +1/-1 occurrences directly.
        return None

    if ma_order == 0:
        mean = x.mean()
        phi, residuals, resid_var = _fit_ar(x, ar_order)
        intercept = mean * (1 - sum(phi))
        return ArmaCoeffs(
            ar=list(phi), ma=[], intercept=float(intercept), resid_var=resid_var, fitted_n=len(residuals)
        )

    long_order = max(ar_order + ma_order + 5, 10)
    if n <= long_order + ma_order + 10:
        return None
    return _fit_arma_hannan_rissanen(x, ar_order, ma_order, long_order)


def forecast(
    series: list[float], coeffs: ArmaCoeffs, p_fair: float = P_FAIR_DEFAULT, min_fitted_n: int = 50
) -> ArmaResult | None:
    """One-step-ahead forecast of the series' next value, mapped onto a
    probability via x = 2p - 1 (so the series is expected in [-1, 1], as a
    lane indicator series always is). `p_fair` is the null-hypothesis
    probability for whatever event this series' +1 represents (0.5 for a
    symmetric split, 0.3 for a 3-digit group's "in group" indicator, etc.)
    -- it only affects `edge`, not the forecast itself."""
    n = len(series)
    p = len(coeffs.ar)
    if n < p:
        return None
    x = np.array(series, dtype=float)

    ar_part = sum(coeffs.ar[j] * x[-1 - j] for j in range(p))
    q = len(coeffs.ma)
    if q > 0 and len(coeffs.last_residuals) >= q:
        ma_part = sum(coeffs.ma[j] * coeffs.last_residuals[-1 - j] for j in range(q))
    else:
        ma_part = 0.0

    x_hat = coeffs.intercept + ar_part + ma_part
    x_hat_clamped = max(min(x_hat, 1.0), -1.0)
    p_hat = min(max((x_hat_clamped + 1.0) / 2.0, 1e-4), 1 - 1e-4)

    se = max((coeffs.resid_var**0.5) / 2.0, 1e-4)
    edge = p_hat - p_fair
    significant = abs(edge) >= 2.0 * se and coeffs.fitted_n >= min_fitted_n

    return ArmaResult(n=n, p_hat=p_hat, edge=edge, se=se, significant=significant, coeffs=coeffs)


def evaluate(
    series: list[float], ar_order: int, ma_order: int, p_fair: float = P_FAIR_DEFAULT, min_n: int = 150
) -> ArmaResult | None:
    coeffs = fit(series, ar_order, ma_order, min_n)
    if coeffs is None:
        return None
    return forecast(series, coeffs, p_fair)

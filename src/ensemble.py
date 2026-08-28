"""
Ensemble decision layer for three independently-firing lanes: Over 2,
Under 7, and Digit Differs.

The key structural insight this bot is built around: all three lanes are
the SAME underlying question -- "is this specific subset of digits running
colder than its fair share?" -- just asked about a different subset.

- Over 2 asks it about the group {0, 1, 2} (fair share 0.3).
- Under 7 asks it about the group {7, 8, 9} (fair share 0.3).
- Digit Differs asks it about a single digit {d*} (fair share 0.1) --
  literally the same grouped-binomial question with a group of size 1,
  where d* is chosen first as the coldest digit by raw frequency and then
  every other layer (Markov, ARMA, Ljung-Box, runs test) is pointed at
  THAT one digit rather than re-optimizing 10 separate candidates. This is
  what keeps Differs' cost in line with a single group lane instead of 10x
  it -- one anchor pick via cheap frequency counting, then the expensive
  layers (ARMA fit, Ljung-Box, runs test) run once, on that one digit's
  indicator series, not once per digit.

Every lane therefore reuses ONE evaluator core (`_evaluate_claim`) built
around: chi-square as a JOINT gate across the whole 10-digit distribution
(this is the resolution to the multiple-comparisons problem discussed
before building this -- no single digit's or group's residual is trusted
unless the full 10-cell test is itself significant first, which is a more
honest false-positive control than a flat per-cell Bonferroni split would
be, since the 10 cells aren't independent tests to begin with); an exact
grouped-binomial proportion test as the direct quantitative estimate
(src/stats/group_test.py -- no covariance math needed, because grouping
multinomial cells into "in" vs "out" collapses them into an exact binomial
by construction); Markov orders 1-3 evaluated at that same group/digit;
an ARMA forecast on the group's own +1/-1 indicator series; and Ljung-Box
+ the runs test as GATES on that same indicator series (present but not
part of the inverse-variance combination, exactly mirroring how chi-square
already served as a gate rather than a vote in the earlier even/odd bot).

Every lane trades in exactly ONE fixed direction (a lane never flips to
betting "the group runs hot instead" -- there's no contract that pays for
that), so unlike the bidirectional even/odd ensemble, there's no
direction-sign bookkeeping here: "positive edge" always means "cold enough
to trade," everywhere in this module.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

from src.stats import arma
from src.stats.digit_multinomial import DigitMultinomialEstimate, estimate as digit_multinomial_estimate
from src.stats.group_test import GroupProportionResult, group_proportion_test
from src.stats.ljung_box import LjungBoxResult, joint_autocorrelation_test
from src.stats.markov import MarkovEstimate, MarkovLayer
from src.stats.runs_test import RunsTestResult, runs_test


class Lane(str, Enum):
    OVER = "OVER"
    UNDER = "UNDER"
    DIFFERS = "DIFFERS"


@dataclass
class ModelVote:
    name: str
    available: bool
    edge: float | None = None  # p_fair - p_hat, signed so POSITIVE always means "colder, favors the trade"
    se: float | None = None
    significant: bool = False
    weight: float = 1.0


@dataclass
class ClaimResult:
    """Result of evaluating one claim: 'this group of digits is running
    colder than its fair share.' Shared shape for all three lanes -- see
    module docstring."""

    lane: Lane
    symbol: str
    n: int
    group: tuple[int, ...]
    p_fair: float
    picked_digit: int | None  # set only for Differs -- which digit the claim is about
    votes: list[ModelVote]
    combined_edge: float | None
    combined_se: float | None
    agreement_count: int
    votes_available: int
    should_trade: bool
    reasons: list[str]
    digit_multinomial: DigitMultinomialEstimate | None
    group_test: GroupProportionResult | None
    ljung_box: LjungBoxResult | None
    runs: RunsTestResult | None


class Ensemble:
    def __init__(
        self,
        alpha: float,
        min_edge: float,
        min_edge_sigma_multiple: float,
        min_models_agreeing: int,
        min_markov_state_count: float,
        ljung_box_lags: int = 10,
        arma_ar_order: int = 3,
        arma_ma_order: int = 1,
        arma_min_n: int = 150,
        recency_half_life_ticks: float | None = None,
    ) -> None:
        self.alpha = alpha
        self.min_edge = min_edge
        self.min_edge_sigma_multiple = min_edge_sigma_multiple
        self.min_models_agreeing = min_models_agreeing
        self.min_markov_state_count = min_markov_state_count
        self.ljung_box_lags = ljung_box_lags
        self.arma_ar_order = arma_ar_order
        self.arma_ma_order = arma_ma_order
        self.arma_min_n = arma_min_n
        # See digit_multinomial.py's module docstring -- None reproduces
        # the original equal-weight behavior exactly.
        self.recency_half_life_ticks = recency_half_life_ticks

    def _evaluate_claim(
        self,
        lane: Lane,
        symbol: str,
        digits_window: list[int],
        group: tuple[int, ...],
        markov: MarkovLayer,
        model_weights: dict[str, float],
        digit_mn: DigitMultinomialEstimate | None,
        picked_digit: int | None = None,
    ) -> ClaimResult:
        n = len(digits_window)
        reasons: list[str] = []
        p_fair = len(group) / 10.0
        group_set = set(group)
        indicator = [1 if d in group_set else -1 for d in digits_window]

        gtest = group_proportion_test(digits_window, group, self.alpha)
        markov_orders = markov.predict_per_order(digits_window, self.min_markov_state_count)
        ljung_box = joint_autocorrelation_test(indicator, self.ljung_box_lags, self.alpha)
        runs = runs_test(indicator, self.alpha)
        arma_result = arma.evaluate(
            [float(x) for x in indicator], self.arma_ar_order, self.arma_ma_order, p_fair, self.arma_min_n
        )

        votes: list[ModelVote] = []

        if gtest is not None:
            votes.append(
                ModelVote(
                    name="group_test",
                    available=True,
                    edge=gtest.edge,
                    se=gtest.se,
                    significant=gtest.significant,
                    weight=model_weights.get("group_test", 1.0),
                )
            )
        else:
            votes.append(ModelVote(name="group_test", available=False))

        if arma_result is not None:
            # arma_result.edge is p_hat - p_fair (positive => model forecasts
            # MORE likely to land in the group next); flip sign so positive
            # here means the same thing every other vote's edge means:
            # "favors the trade" (i.e. forecasts the group staying cold).
            votes.append(
                ModelVote(
                    name="arma",
                    available=True,
                    edge=-arma_result.edge,
                    se=arma_result.se,
                    significant=arma_result.significant,
                    weight=model_weights.get("arma", 1.0),
                )
            )
        else:
            votes.append(ModelVote(name="arma", available=False))

        for order in sorted(markov_orders.keys()):
            est = markov_orders[order]
            name = f"markov_order_{order}"
            if est is None:
                votes.append(ModelVote(name=name, available=False))
                continue
            p_hat = sum(est.probs[d] for d in group)
            se = max((p_hat * (1 - p_hat) / max(est.state_count, 1.0)) ** 0.5, 1e-6)
            edge = p_fair - p_hat
            significant = abs(edge) >= 2.0 * se
            votes.append(
                ModelVote(
                    name=name, available=True, edge=edge, se=se, significant=significant,
                    weight=model_weights.get(name, 1.0),
                )
            )

        quant_votes = [v for v in votes if v.available and v.edge is not None and v.se]
        if quant_votes:
            precision_sum = sum(v.weight / (v.se**2) for v in quant_votes)
            combined_edge = sum(v.weight * v.edge / (v.se**2) for v in quant_votes) / precision_sum
            combined_se = (1.0 / precision_sum) ** 0.5
        else:
            combined_edge = None
            combined_se = None

        # Every lane trades in exactly one direction (cold group favors the
        # trade) -- so "agrees" just means "positive edge and significant,"
        # no direction-sign bookkeeping needed the way the bidirectional
        # even/odd ensemble required.
        chi2_vote_agrees = False
        if digit_mn is not None and digit_mn.joint_significant:
            mean_group_residual = sum(digit_mn.residuals[d] for d in group) / len(group)
            chi2_vote_agrees = mean_group_residual < 0  # cold

        lb_vote_agrees = False
        if ljung_box is not None and ljung_box.significant:
            ref_idx = -ljung_box.dominant_lag
            if abs(ref_idx) <= len(indicator):
                ref_in_group = indicator[ref_idx] == 1
                predicted_in_group = ref_in_group if ljung_box.dominant_direction > 0 else not ref_in_group
                lb_vote_agrees = not predicted_in_group  # predicts a miss -> favors the trade

        runs_vote_agrees = False
        if runs is not None:
            runs_vote_agrees = runs.significant and not runs.predicted_positive

        agreement_count = 0
        votes_available = 0
        for v in votes:
            if not v.available or v.edge is None:
                continue
            votes_available += 1
            if v.edge > 0 and v.significant:
                agreement_count += 1
        for gate_present, gate_agrees in (
            (digit_mn is not None, chi2_vote_agrees),
            (ljung_box is not None, lb_vote_agrees),
            (runs is not None, runs_vote_agrees),
        ):
            if gate_present:
                votes_available += 1
                if gate_agrees:
                    agreement_count += 1

        should_trade = False
        abs_edge = abs(combined_edge) if combined_edge is not None else None
        if combined_edge is None or combined_se is None or abs_edge is None:
            reasons.append("insufficient data for a combined estimate")
        elif combined_edge <= 0:
            reasons.append(f"combined edge {combined_edge:+.4f} does not favor the trade (group running hot/fair)")
        elif abs_edge < self.min_edge:
            reasons.append(f"edge {abs_edge:.4f} below floor {self.min_edge:.4f}")
        elif abs_edge < self.min_edge_sigma_multiple * combined_se:
            reasons.append(
                f"edge {abs_edge:.4f} doesn't clear {self.min_edge_sigma_multiple:g}x its own SE ({combined_se:.4f})"
            )
        elif agreement_count < self.min_models_agreeing:
            reasons.append(
                f"only {agreement_count}/{votes_available} independent models agree (need {self.min_models_agreeing})"
            )
        else:
            should_trade = True
            reasons.append(
                f"{agreement_count}/{votes_available} models agree, edge={combined_edge:+.4f} "
                f"({combined_edge / combined_se:+.1f} SE)"
            )

        return ClaimResult(
            lane=lane,
            symbol=symbol,
            n=n,
            group=group,
            p_fair=p_fair,
            picked_digit=picked_digit,
            votes=votes,
            combined_edge=combined_edge,
            combined_se=combined_se,
            agreement_count=agreement_count,
            votes_available=votes_available,
            should_trade=should_trade,
            reasons=reasons,
            digit_multinomial=digit_mn,
            group_test=gtest,
            ljung_box=ljung_box,
            runs=runs,
        )

    def evaluate_over(
        self, symbol: str, digits_window: list[int], over_group: tuple[int, ...],
        markov: MarkovLayer, model_weights: dict[str, float],
    ) -> ClaimResult:
        digit_mn = digit_multinomial_estimate(digits_window, self.alpha, self.recency_half_life_ticks)
        return self._evaluate_claim(Lane.OVER, symbol, digits_window, over_group, markov, model_weights, digit_mn)

    def evaluate_under(
        self, symbol: str, digits_window: list[int], under_group: tuple[int, ...],
        markov: MarkovLayer, model_weights: dict[str, float],
    ) -> ClaimResult:
        digit_mn = digit_multinomial_estimate(digits_window, self.alpha, self.recency_half_life_ticks)
        return self._evaluate_claim(Lane.UNDER, symbol, digits_window, under_group, markov, model_weights, digit_mn)

    def evaluate_differs(
        self, symbol: str, digits_window: list[int], markov: MarkovLayer, model_weights: dict[str, float],
    ) -> ClaimResult:
        digit_mn = digit_multinomial_estimate(digits_window, self.alpha, self.recency_half_life_ticks)
        if digit_mn is None or not digit_mn.joint_significant:
            # Thread-A gate: refuse to even nominate a "coldest digit"
            # candidate unless the whole 10-cell distribution has already
            # cleared the joint test -- otherwise the argmin below is just
            # picking out sampling noise, not real structure.
            return ClaimResult(
                lane=Lane.DIFFERS, symbol=symbol, n=len(digits_window), group=(), p_fair=0.1, picked_digit=None,
                votes=[], combined_edge=None, combined_se=None, agreement_count=0, votes_available=0,
                should_trade=False,
                reasons=["joint 10-cell chi-square not significant -- no digit trusted as a real cold outlier"],
                digit_multinomial=digit_mn, group_test=None, ljung_box=None, runs=None,
            )
        picked_digit = min(range(10), key=lambda d: digit_mn.probs[d])
        return self._evaluate_claim(
            Lane.DIFFERS, symbol, digits_window, (picked_digit,), markov, model_weights, digit_mn, picked_digit
        )


def describe(result: ClaimResult) -> str:
    parts = []
    for v in result.votes:
        if not v.available:
            parts.append(f"{v.name}=n/a")
            continue
        sig = "*" if v.significant else " "
        parts.append(f"{v.name}={v.edge:+.4f}{sig}(se={v.se:.4f},w={v.weight:.2f})")
    votes_str = " ".join(parts)

    mn = result.digit_multinomial
    mn_str = "chi2=n/a"
    if mn is not None:
        sig = "*" if mn.joint_significant else " "
        mn_str = f"chi2=p{mn.chi2_p_value:.3f}{sig}"

    lb = result.ljung_box
    lb_str = "lb=n/a" if lb is None else f"lb=p{lb.p_value:.3f}{'*' if lb.significant else ' '}(lag{lb.dominant_lag})"

    runs = result.runs
    runs_str = "runs=n/a" if runs is None else f"runs=z{runs.z:+.2f}{'*' if runs.significant else ' '}"

    combined_str = "combined=n/a"
    if result.combined_edge is not None and result.combined_se is not None:
        sigma_mult = result.combined_edge / result.combined_se if result.combined_se else 0.0
        combined_str = f"combined={result.combined_edge:+.4f}(se={result.combined_se:.4f}, {sigma_mult:+.1f}SE)"

    label = result.lane.value
    if result.lane == Lane.DIFFERS:
        label = f"DIFFERS(d={result.picked_digit})" if result.picked_digit is not None else "DIFFERS(no pick)"

    verdict = f"TRADE {label}" if result.should_trade else "skip"
    reason = result.reasons[-1] if result.reasons else ""
    return (
        f"{result.symbol} {label} n={result.n} | {votes_str} {mn_str} {lb_str} {runs_str} | {combined_str} "
        f"| agree={result.agreement_count}/{result.votes_available} | {verdict}: {reason}"
    )

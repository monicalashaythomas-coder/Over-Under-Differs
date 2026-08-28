"""
Grouped-digit proportion test -- the statistical basis for Over 2 and
Under 7.

Earlier in this design discussion, computing Over 2/Under 7's standard
error was framed as needing the multinomial covariance between three
individual per-digit cells (Var(sum) = sum(Var) + 2*sum(Cov), with
Cov(p_i,p_j) = -p_i*p_j/n for a multinomial). That's not wrong, but it's
solving a harder problem than the one actually in front of us: grouping
several multinomial categories into "in the group" vs "not in the group"
collapses them into an EXACT two-outcome binomial. P(digit in {0,1,2}) is
just a binomial proportion over n trials with true rate p = 0.3 -- the
same math z-score.py already used for even/odd (which is itself a
grouped-binomial test: "even" vs "odd" IS a two-group split of the same
10-category multinomial, just with a 5/5 split instead of 3/7). No
covariance term needed; the group membership function does all the work.

Over 2 fires when the LOW group {0,1,2} is running colder than its fair
0.3 share (edge favors betting the actual digit exceeds 2). Under 7 fires
when the HIGH group {7,8,9} is running colder than its fair 0.3 share
(edge favors betting the actual digit stays below 7). Both directions
share this one function -- only the group membership and its fair
probability differ.
"""
from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass
class GroupProportionResult:
    n: int
    group: tuple[int, ...]
    p_fair: float  # len(group)/10
    p_hat: float  # observed proportion of digits landing IN the group
    z: float
    p_value: float
    edge: float  # p_fair - p_hat: positive => group running COLD => favors trading away from it
    se: float
    significant: bool


def _normal_sf_two_sided(z: float) -> float:
    return 2.0 * (1.0 - 0.5 * (1.0 + math.erf(abs(z) / math.sqrt(2.0))))


def group_proportion_test(digits: list[int], group: tuple[int, ...], alpha: float) -> GroupProportionResult | None:
    n = len(digits)
    if n < 30:
        # Same n<30 floor as zscore.py's even/odd version -- expected count
        # in the smaller side gets too thin below this to trust a normal
        # approximation to the binomial.
        return None

    p_fair = len(group) / 10.0
    group_set = set(group)
    count_in_group = sum(1 for d in digits if d in group_set)
    p_hat = count_in_group / n

    se = math.sqrt(p_fair * (1 - p_fair) / n)
    if se == 0:
        return None
    z = (p_hat - p_fair) / se
    p_value = _normal_sf_two_sided(z)
    edge = p_fair - p_hat

    return GroupProportionResult(
        n=n,
        group=group,
        p_fair=p_fair,
        p_hat=p_hat,
        z=z,
        p_value=p_value,
        edge=edge,
        se=se,
        significant=p_value < alpha,
    )

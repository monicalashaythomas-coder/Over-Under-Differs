"""
Turns a ClaimResult "should_trade" into an actual Deriv contract purchase.

Same EV-conservative discipline as the even/odd and over/under bots: the
live quoted payout is checked against a conservative probability one
standard error worse than the point estimate, never the raw point
estimate. The one difference across the three lanes is the contract_type
and barrier sent to Deriv:

- Over 2:   DIGITOVER,  barrier=2
- Under 7:  DIGITUNDER, barrier=7
- Differs:  DIGITDIFF,  barrier=<picked digit>
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

from src.deriv_client import DerivClient
from src.ensemble import ClaimResult, Lane

logger = logging.getLogger("executor")

CONTRACT_TYPE = {
    Lane.OVER: "DIGITOVER",
    Lane.UNDER: "DIGITUNDER",
    Lane.DIFFERS: "DIGITDIFF",
}


@dataclass
class TradeAttempt:
    executed: bool
    reason: str
    contract_id: int | None = None
    stake: float | None = None
    payout: float | None = None
    conservative_p: float | None = None
    expected_value: float | None = None
    duration_ticks: int | None = None
    lane: Lane | None = None
    barrier: int | None = None


class Executor:
    def __init__(
        self,
        client: DerivClient,
        stake: float,
        currency: str,
        duration_ticks: int,
        max_price_slippage_pct: float,
        min_ev_margin: float = 0.0,
    ) -> None:
        self.client = client
        self.stake = stake
        self.currency = currency
        self.duration_ticks = duration_ticks
        self.max_price_slippage_pct = max_price_slippage_pct
        self.min_ev_margin = min_ev_margin

    def _barrier_for(self, result: ClaimResult) -> int | None:
        if result.lane == Lane.OVER:
            return max(result.group) if result.group else None  # over_group is {0..k}; barrier = k
        if result.lane == Lane.UNDER:
            return min(result.group) if result.group else None  # under_group is {k..9}; barrier = k
        if result.lane == Lane.DIFFERS:
            return result.picked_digit
        return None

    async def try_execute(
        self, result: ClaimResult, duration_ticks: int | None = None, stake: float | None = None
    ) -> TradeAttempt:
        if result.combined_edge is None or result.combined_se is None:
            return TradeAttempt(executed=False, reason="no combined estimate", lane=result.lane)

        barrier = self._barrier_for(result)
        if barrier is None:
            return TradeAttempt(executed=False, reason="no barrier resolved for this lane", lane=result.lane)

        duration = duration_ticks if duration_ticks is not None else self.duration_ticks
        trade_stake = stake if stake is not None else self.stake

        # IMPORTANT: result.p_fair is the GROUP's fair probability (0.3 for
        # Over/Under, 0.1 for Differs), not the trade's own win probability
        # -- the trade wins on the COMPLEMENT of the group. Win probability
        # = 1 - group probability, and a positive combined_edge (group
        # running colder than fair) increases win probability by that same
        # amount, since the two are complementary. Using result.p_fair
        # directly here (as the even/odd bot's symmetric 0.5 case could)
        # would silently price every trade against its own group
        # probability instead of its win probability -- caught by the
        # smoke test showing zero trades ever firing despite a strong edge.
        p_fair_win = 1.0 - result.p_fair
        conservative_p = max(p_fair_win, p_fair_win + result.combined_edge - result.combined_se)
        contract_type = CONTRACT_TYPE[result.lane]

        try:
            proposal = await self.client.proposal(
                symbol=result.symbol,
                contract_type=contract_type,
                amount=trade_stake,
                currency=self.currency,
                duration_ticks=duration,
                barrier=barrier,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("%s %s: proposal failed: %s", result.symbol, contract_type, exc)
            return TradeAttempt(
                executed=False, reason=f"proposal failed: {exc}", duration_ticks=duration,
                lane=result.lane, barrier=barrier,
            )

        payout = float(proposal["payout"])
        ask_price = float(proposal["ask_price"])
        proposal_id = proposal["id"]

        expected_value = conservative_p * payout - ask_price
        if expected_value <= self.min_ev_margin * ask_price:
            return TradeAttempt(
                executed=False,
                reason=(
                    f"EV {expected_value:.4f} (conservative p={conservative_p:.3f}, "
                    f"payout={payout:.2f}, stake={ask_price:.2f}) does not clear margin"
                ),
                payout=payout, conservative_p=conservative_p, expected_value=expected_value,
                duration_ticks=duration, lane=result.lane, barrier=barrier,
            )

        try:
            # Deriv's buy endpoint rejects any price with more than 2 decimal
            # places ("InvalidPrice"). Applying the slippage percentage to
            # ask_price almost never lands on a clean cent value (e.g.
            # 1.00 * 1.005 = 1.005), so the result must be rounded before
            # being sent -- unrounded, every slippage-adjusted buy fails.
            max_price = round(ask_price * (1 + self.max_price_slippage_pct / 100), 2)
            buy_resp = await self.client.buy(proposal_id, price=max_price)
        except Exception as exc:  # noqa: BLE001
            logger.warning("%s %s: buy failed: %s", result.symbol, contract_type, exc)
            return TradeAttempt(
                executed=False, reason=f"buy failed: {exc}", duration_ticks=duration,
                lane=result.lane, barrier=barrier,
            )

        contract_id = int(buy_resp["contract_id"])
        logger.info(
            "%s: BOUGHT %s barrier=%s duration=%dt contract_id=%s stake=%.2f payout=%.2f "
            "conservative_p=%.3f EV=%.4f",
            result.symbol, contract_type, barrier, duration, contract_id, ask_price, payout,
            conservative_p, expected_value,
        )
        return TradeAttempt(
            executed=True, reason="executed", contract_id=contract_id, stake=ask_price, payout=payout,
            conservative_p=conservative_p, expected_value=expected_value, duration_ticks=duration,
            lane=result.lane, barrier=barrier,
        )

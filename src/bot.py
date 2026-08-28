"""
Multi-lane orchestrator: for each symbol, three lanes (Over N, Under N,
Digit Differs) evaluate and fire completely independently every tick --
on a single tick the bot can place zero, one, two, or all three trades
simultaneously, each with its own stake, risk tracking, and martingale
state (keyed "SYMBOL:LANE" internally, reusing risk.py/martingale.py
unmodified since they're already just string-keyed).

All three lanes share ONE underlying digit stream per symbol -- the same
RollingDigitBuffer and the same MarkovLayer feed all three, since the raw
last-digit sequence doesn't depend on which contract type is reading it
(same sharing principle already used for digit_markov_state in the
earlier even/odd and over/under bots).
"""
from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from typing import Any

from src.config import Settings
from src.deriv_client import DerivClient
from src.digit_buffer import RollingDigitBuffer
from src.duration_selector import select_duration
from src.ensemble import ClaimResult, Ensemble, Lane, describe
from src.executor import Executor, TradeAttempt
from src.learner import Learner
from src.martingale import MartingaleStaking
from src.pnl_ledger import PnLLedger
from src.risk import RiskManager
from src.stats.markov import MarkovLayer
from src.storage.supabase_client import SupabaseStore

logger = logging.getLogger("bot")

LOG_EVERY_N_EVALUATIONS = 20
MARKOV_SAVE_INTERVAL_S = 60


def last_digit(quote: float | str) -> int:
    return int(f"{quote}"[-1])


def lane_key(symbol: str, lane: Lane) -> str:
    return f"{symbol}:{lane.value}"


@dataclass
class PendingPrediction:
    per_model_p_win: dict[str, float | None]
    p_fair_win: float
    combined_p_win: float | None
    result: ClaimResult


class DigitMultinomialBot:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        t = settings.trading
        self.client = DerivClient(settings.deriv.app_id, settings.deriv.api_token, settings.deriv.endpoint)
        self.store = SupabaseStore(settings.supabase.url, settings.supabase.service_key, settings.supabase.enabled)

        self.lanes: list[Lane] = [Lane(name) for name in t.lanes_enabled]
        self.over_group = tuple(range(0, t.over_barrier + 1))
        self.under_group = tuple(range(t.under_barrier, 10))

        self.ensemble = Ensemble(
            alpha=t.alpha,
            min_edge=t.min_edge,
            min_edge_sigma_multiple=t.min_edge_sigma_multiple,
            min_models_agreeing=t.min_models_agreeing,
            min_markov_state_count=t.min_markov_state_count,
            ljung_box_lags=t.ljung_box_lags,
            arma_ar_order=t.arma_ar_order,
            arma_ma_order=t.arma_ma_order,
            arma_min_n=t.arma_min_n,
            recency_half_life_ticks=t.recency_half_life_ticks,
        )
        self.executor = Executor(
            client=self.client, stake=t.stake, currency=t.currency, duration_ticks=t.duration_ticks,
            max_price_slippage_pct=t.max_price_slippage_pct,
        )
        self.risk = RiskManager(
            starting_balance=100.0,
            max_daily_loss_pct=t.max_daily_loss_pct,
            max_consecutive_losses=t.max_consecutive_losses,
            max_concurrent_open=t.max_concurrent_open,
            cooldown_after_trade_s=t.cooldown_after_trade_s,
        )
        self.martingale = MartingaleStaking(
            base_stake=t.stake, factor=t.martingale_factor, max_steps=t.martingale_max_steps,
            enabled=t.martingale_enabled,
        )
        self.pnl = PnLLedger(starting_balance=100.0)

        self.buffers: dict[str, RollingDigitBuffer] = {}
        self.markov_layers: dict[str, MarkovLayer] = {}
        self.learners: dict[str, Learner] = {}  # keyed by lane_key
        self.pending: dict[str, PendingPrediction | None] = {}  # keyed by lane_key
        self._eval_counter: dict[str, int] = {}

        model_names = ["group_test", "arma"] + [f"markov_order_{o}" for o in t.markov_orders]
        for symbol in t.symbols:
            self.buffers[symbol] = RollingDigitBuffer(t.buffer_size)
            self.markov_layers[symbol] = MarkovLayer(orders=tuple(t.markov_orders))
            for lane in self.lanes:
                key = lane_key(symbol, lane)
                self.learners[key] = Learner(
                    model_names, learning_rate=t.weight_learning_rate,
                    calibration_window=t.calibration_window,
                    calibration_pause_threshold=t.calibration_pause_threshold,
                )
                self.pending[key] = None
                self._eval_counter[key] = 0

        self._markov_save_task: asyncio.Task | None = None

    async def start(self) -> None:
        await self.client.connect()
        if self.client.initial_balance:
            self.risk.state.starting_balance = self.client.initial_balance
            self.risk.state.balance = self.client.initial_balance
            self.pnl.starting_balance = self.client.initial_balance
        for symbol in self.settings.trading.symbols:
            await self.client.subscribe_ticks(symbol, self._tick_handler(symbol))
        logger.info(
            "subscribed to: %s | lanes: %s (over_group=%s, under_group=%s)",
            ", ".join(self.settings.trading.symbols), [l.value for l in self.lanes],
            self.over_group, self.under_group,
        )
        asyncio.create_task(self._load_or_seed_all_markov_state(), name="markov_load_seed")

    async def _load_or_seed_all_markov_state(self) -> None:
        for symbol in self.settings.trading.symbols:
            try:
                had_persisted_state = await self._load_markov_state(symbol)
                if not had_persisted_state:
                    await self._seed_markov_state(symbol)
            except Exception:
                logger.exception("%s: markov load/seed failed, continuing without it", symbol)
            await asyncio.sleep(1.0)

    async def _load_markov_state(self, symbol: str) -> bool:
        """Reuses the SAME digit_markov_state table as the even/odd and
        over/under bots -- the raw last-digit Markov chain doesn't depend
        on contract type, so sharing a Supabase project across bots lets
        all of them warm up orders 2/3 from combined history."""
        rows = await self.store.select("digit_markov_state", {"symbol": symbol})
        if not rows:
            logger.info("%s: no persisted markov state found (fresh start)", symbol)
            return False
        state = {row["order_"]: row["counts"] for row in rows}
        self.markov_layers[symbol].import_state(state)
        logger.info("%s: restored markov state for orders %s", symbol, sorted(state.keys()))
        return True

    async def _seed_markov_state(self, symbol: str, history_count: int = 5000) -> None:
        try:
            prices = await self.client.ticks_history(symbol, count=history_count)
        except Exception:
            logger.exception("%s: markov seed failed, continuing without it", symbol)
            return
        markov = self.markov_layers[symbol]
        buffer = self.buffers[symbol]
        for price in prices:
            digit = last_digit(price)
            markov.observe(buffer.window(), digit)
            buffer.push(digit)
        logger.info("%s: seeded markov state from %d historical ticks", symbol, len(prices))

    async def _save_markov_state(self, symbol: str) -> None:
        state = self.markov_layers[symbol].export_state()
        saved_orders = []
        for order, counts in state.items():
            if not counts:
                continue
            await self.store.upsert(
                "digit_markov_state", {"symbol": symbol, "order_": order, "counts": counts},
                on_conflict="symbol,order_",
            )
            saved_orders.append(order)
        logger.info("%s: markov save cycle -- wrote orders %s", symbol, saved_orders)

    async def _markov_save_loop(self) -> None:
        while True:
            await asyncio.sleep(MARKOV_SAVE_INTERVAL_S)
            for symbol in self.settings.trading.symbols:
                await self._save_markov_state(symbol)

    def _tick_handler(self, symbol: str):
        async def handler(tick: dict[str, Any]) -> None:
            try:
                await self._on_tick(symbol, tick)
            except Exception:
                logger.exception("%s: tick handler error", symbol)
        return handler

    def _outcome_win(self, lane: Lane, digit: int, picked_digit: int | None) -> bool | None:
        if lane == Lane.OVER:
            return digit not in self.over_group
        if lane == Lane.UNDER:
            return digit not in self.under_group
        if lane == Lane.DIFFERS:
            if picked_digit is None:
                return None
            return digit != picked_digit
        return None

    def _hit_fn(self, lane: Lane, picked_digit: int | None):
        if lane == Lane.OVER:
            return lambda d: d not in self.over_group
        if lane == Lane.UNDER:
            return lambda d: d not in self.under_group
        return lambda d: d != picked_digit

    async def _on_tick(self, symbol: str, tick: dict[str, Any]) -> None:
        quote = tick.get("quote")
        digit = last_digit(quote)
        buffer = self.buffers[symbol]
        markov = self.markov_layers[symbol]

        # (1) Score each lane's PREVIOUS prediction against the digit that
        # just arrived, before updating anything with the new digit.
        for lane in self.lanes:
            key = lane_key(symbol, lane)
            pending = self.pending.get(key)
            if pending is None:
                continue
            outcome_win = self._outcome_win(lane, digit, pending.result.picked_digit)
            if outcome_win is None:
                continue  # Differs made no pick last tick -- nothing to score
            learner = self.learners[key]
            learner.observe_tick(pending.per_model_p_win, pending.p_fair_win, outcome_win)
            learner.observe_ensemble(pending.combined_p_win, outcome_win)

        # (2) Update Markov with the state as it was BEFORE this digit, then
        # push the new digit into the shared rolling window.
        history_before = buffer.window()
        markov.observe(history_before, digit)
        buffer.push(digit)
        digits_window = buffer.window()

        # (3) Evaluate every enabled lane fresh, independently.
        for lane in self.lanes:
            await self._evaluate_and_maybe_trade(symbol, lane, digits_window, markov, tick)

    async def _evaluate_and_maybe_trade(
        self, symbol: str, lane: Lane, digits_window: list[int], markov: MarkovLayer, tick: dict[str, Any]
    ) -> None:
        key = lane_key(symbol, lane)
        learner = self.learners[key]
        weights = learner.weights_snapshot()

        if lane == Lane.OVER:
            result = self.ensemble.evaluate_over(symbol, digits_window, self.over_group, markov, weights)
        elif lane == Lane.UNDER:
            result = self.ensemble.evaluate_under(symbol, digits_window, self.under_group, markov, weights)
        else:
            result = self.ensemble.evaluate_differs(symbol, digits_window, markov, weights)

        self._eval_counter[key] += 1
        if result.should_trade or self._eval_counter[key] % LOG_EVERY_N_EVALUATIONS == 0:
            asyncio.create_task(self._log_evaluation(result))
        if self.settings.log_every_evaluation or result.should_trade:
            logger.info(describe(result))

        p_fair_win = 1.0 - result.p_fair
        per_model_p_win: dict[str, float | None] = {}
        for v in result.votes:
            per_model_p_win[v.name] = (p_fair_win + v.edge) if (v.available and v.edge is not None) else None
        combined_p_win = (p_fair_win + result.combined_edge) if result.combined_edge is not None else None
        self.pending[key] = PendingPrediction(per_model_p_win, p_fair_win, combined_p_win, result)

        paused, pause_reason = learner.should_pause()
        if paused:
            logger.warning("%s: %s trading paused -- %s", symbol, lane.value, pause_reason)
            return

        if not result.should_trade:
            return

        can_trade, why_not = self.risk.can_trade(key)
        if not can_trade:
            logger.info("%s %s: signal fired but risk manager blocked it: %s", symbol, lane.value, why_not)
            return

        t = self.settings.trading
        hit_fn = self._hit_fn(lane, result.picked_digit)
        duration_choice = select_duration(
            digits_window, t.duration_candidates, hit_fn,
            n_samples=t.duration_mc_samples, block_size=t.duration_mc_block_size,
        )
        chosen_duration = duration_choice.duration_ticks if duration_choice is not None else None
        if duration_choice is not None:
            logger.info(
                "%s %s: MC duration select -> %dt (p_win=%.3f)",
                symbol, lane.value, duration_choice.duration_ticks, duration_choice.win_prob,
            )

        attempt = await self.executor.try_execute(
            result, duration_ticks=chosen_duration, stake=self.martingale.stake_for(key)
        )
        if not attempt.executed:
            logger.info("%s %s: signal fired but did not execute: %s", symbol, lane.value, attempt.reason)
            return

        if self.martingale.enabled and self.martingale.step_for(key) > 0:
            logger.info("%s %s: martingale step=%d stake=%.2f", symbol, lane.value, self.martingale.step_for(key), attempt.stake or 0.0)

        self.risk.record_open(key)
        await self.store.insert(
            "digit_multinomial_trades",
            {
                "symbol": symbol, "lane": lane.value, "barrier": attempt.barrier,
                "contract_id": attempt.contract_id, "stake": attempt.stake, "payout": attempt.payout,
                "p_estimate": attempt.conservative_p, "combined_edge": result.combined_edge,
                "agreement_count": result.agreement_count, "votes_available": result.votes_available,
                "reasons": "; ".join(result.reasons), "opened_epoch": tick.get("epoch"),
                "duration_ticks": attempt.duration_ticks,
            },
        )
        await self.client.subscribe_contract(attempt.contract_id, self._settlement_handler(key, symbol, lane, attempt))

    def _settlement_handler(self, key: str, symbol: str, lane: Lane, attempt: TradeAttempt):
        contract_id = attempt.contract_id

        async def handler(poc: dict[str, Any]) -> None:
            if not poc.get("is_sold"):
                return
            profit = float(poc.get("profit", 0.0))
            self.risk.record_settlement(key, profit)
            self.martingale.record_result(key, win=profit > 0)
            self.client.unsubscribe_contract(contract_id)
            await self.store.update(
                "digit_multinomial_trades", match={"contract_id": contract_id},
                patch={"profit": profit, "win": profit > 0, "closed_epoch": poc.get("date_expiry") or poc.get("sell_time")},
            )
            logger.info(
                "%s %s: contract %s settled, profit=%.2f, balance=%.2f",
                symbol, lane.value, contract_id, profit, self.risk.state.balance,
            )
            self.pnl.record(
                symbol=f"{symbol}:{lane.value}", contract_id=contract_id, stake=attempt.stake or 0.0,
                payout=attempt.payout or 0.0, profit=profit, balance_after=self.risk.state.balance,
            )
            logger.info("P&L\n%s", self.pnl.render())
        return handler

    async def _log_evaluation(self, result: ClaimResult) -> None:
        vote_by_name = {v.name: v for v in result.votes}
        markov_edges = {
            o: vote_by_name[f"markov_order_{o}"].edge
            for o in (1, 2, 3) if f"markov_order_{o}" in vote_by_name and vote_by_name[f"markov_order_{o}"].available
        }
        group_test_vote = vote_by_name.get("group_test")
        arma_vote = vote_by_name.get("arma")
        await self.store.insert(
            "digit_multinomial_ensemble_log",
            {
                "symbol": result.symbol, "lane": result.lane.value,
                "picked_digit": result.picked_digit, "n": result.n, "p_fair": result.p_fair,
                "combined_edge": result.combined_edge, "combined_se": result.combined_se,
                "agreement_count": result.agreement_count, "votes_available": result.votes_available,
                "should_trade": result.should_trade,
                "chi2_stat": result.digit_multinomial.chi2_stat if result.digit_multinomial else None,
                "chi2_p": result.digit_multinomial.chi2_p_value if result.digit_multinomial else None,
                "group_test_z": result.group_test.z if result.group_test else None,
                "group_test_p": result.group_test.p_value if result.group_test else None,
                "markov1_edge": markov_edges.get(1), "markov2_edge": markov_edges.get(2), "markov3_edge": markov_edges.get(3),
                "ljungbox_q": result.ljung_box.q_stat if result.ljung_box else None,
                "ljungbox_p": result.ljung_box.p_value if result.ljung_box else None,
                "runs_z": result.runs.z if result.runs else None,
                "runs_p": result.runs.p_value if result.runs else None,
                "arma_edge": arma_vote.edge if arma_vote and arma_vote.available else None,
                "arma_se": arma_vote.se if arma_vote and arma_vote.available else None,
                "reasons": "; ".join(result.reasons),
            },
        )

    async def run_forever(self) -> None:
        try:
            await self.start()
            self._markov_save_task = asyncio.create_task(self._markov_save_loop())
            while True:
                await asyncio.sleep(3600)
        finally:
            if self._markov_save_task is not None:
                self._markov_save_task.cancel()
            for symbol in self.settings.trading.symbols:
                await self._save_markov_state(symbol)
            await self.client.close()
            await self.store.close()

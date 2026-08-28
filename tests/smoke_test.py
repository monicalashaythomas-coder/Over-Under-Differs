"""
Drives DigitMultinomialBot._on_tick directly over a synthetic tick stream
with the low group {0,1,2} running cold, with a fake Deriv client standing
in for the real websocket -- no network access required or used.

Run with: python3 -m tests.smoke_test
"""
from __future__ import annotations

import asyncio
import itertools
import os
import random

os.environ.setdefault("DERIV_APP_ID", "test")
os.environ.setdefault("DERIV_API_TOKEN", "test")
os.environ.setdefault("SUPABASE_ENABLED", "false")
os.environ.setdefault("SYMBOLS", "TEST_SYM")
os.environ.setdefault("MIN_MODELS_AGREEING", "3")
os.environ.setdefault("LANES_ENABLED", "OVER,UNDER,DIFFERS")

from src.bot import DigitMultinomialBot, lane_key  # noqa: E402
from src.config import SETTINGS  # noqa: E402
from src.ensemble import Lane  # noqa: E402


class FakeDerivClient:
    """Stands in for src.deriv_client.DerivClient -- no real websocket."""

    def __init__(self) -> None:
        self.contract_ids = itertools.count(1000)
        self.bought = []  # list of (contract_type, barrier)
        self.subscribed_contracts = {}

    async def proposal(self, symbol, contract_type, amount, currency, duration_ticks, barrier=None):
        # Rough payout tiers by contract type -- close enough to real Deriv
        # pricing for the EV check to pass on a real edge, not exact pricing.
        payout_mult = {"DIGITOVER": 1.35, "DIGITUNDER": 1.35, "DIGITDIFF": 1.08}[contract_type]
        return {"id": f"proposal-{contract_type}", "ask_price": amount, "payout": amount * payout_mult}

    async def buy(self, proposal_id, price):
        cid = next(self.contract_ids)
        self.bought.append(proposal_id)
        return {"contract_id": cid}

    async def subscribe_contract(self, contract_id, handler):
        self.subscribed_contracts[contract_id] = handler
        await handler({"is_sold": True, "profit": 0.5, "date_expiry": 12345})

    def unsubscribe_contract(self, contract_id):
        self.subscribed_contracts.pop(contract_id, None)

    async def close(self):
        pass


async def main() -> None:
    bot = DigitMultinomialBot(SETTINGS)
    fake_client = FakeDerivClient()
    bot.client = fake_client
    bot.executor.client = fake_client

    symbol = SETTINGS.trading.symbols[0]
    rng = random.Random(11)
    ticks_processed = 0
    # Low group {0,1,2} runs cold (3% combined instead of fair 30%); digit 9
    # separately runs even colder (near-zero) to also exercise Differs.
    for i in range(6000):
        r = rng.random()
        if r < 0.01:
            digit = rng.choice([0, 1, 2])
        elif r < 0.02:
            digit = 9  # rare on purpose -> Differs should eventually pick it
        else:
            digit = rng.choice([3, 4, 5, 6, 7, 8])
        quote = f"1000.{digit}"
        await bot._on_tick(symbol, {"quote": quote, "epoch": 1_800_000_000 + i})
        ticks_processed += 1

    print(f"Ticks processed: {ticks_processed}")
    print(f"Trades executed: {len(fake_client.bought)}")
    by_type: dict[str, int] = {}
    for p in fake_client.bought:
        by_type[p] = by_type.get(p, 0) + 1
    print(f"By contract: {by_type}")
    print(f"Final balance:    {bot.risk.state.balance:.2f}")
    for lane in bot.lanes:
        key = lane_key(symbol, lane)
        print(f"Learner weights [{lane.value}]: {bot.learners[key].weights_snapshot()}")

    assert ticks_processed == 6000
    assert len(fake_client.bought) > 0, "expected at least one trade across the three lanes"
    print("\nPIPELINE RAN WITHOUT ERRORS \u2705")


if __name__ == "__main__":
    asyncio.run(main())

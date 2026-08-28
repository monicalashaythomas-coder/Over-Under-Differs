# digit_multinomial_bot

Three independently-firing lanes on Deriv's digit contracts, all reading
one shared per-digit probability engine:

- **Over 2** (`DIGITOVER`, barrier 2) -- fires when the low group
  `{0,1,2}` is running colder than its fair 30% share.
- **Under 7** (`DIGITUNDER`, barrier 7) -- fires when the high group
  `{7,8,9}` is running colder than its fair 30% share.
- **Digit Differs** (`DIGITDIFF`) -- fires against whichever single digit
  is currently the coldest, betting it stays cold.

No Even/Odd lane -- deliberately removed from this design.

## The core idea: one claim, three group sizes

Over 2, Under 7, and Digit Differs all ask the exact same statistical
question -- **"is this specific digit subset running colder than its fair
share?"** -- just for a different subset: a 3-digit group, another 3-digit
group, or a 1-digit group. `src/ensemble.py` is built around that: one
`_evaluate_claim` core handles all three, and `src/stats/group_test.py`'s
exact grouped-binomial test needs no special-casing for group size 1 --
it's already a fully general answer.

This came out of discussion before any code was written, in particular
around two questions that turned out to have cleaner answers than they
first looked:

1. **Digit Differs' direction.** Differs pays out unless your picked
   digit occurs -- so the edge comes from picking the digit *least* likely
   to occur (a colder-than-fair digit means your real win rate is *higher*
   than the payout was priced for), not the most likely one. Worth stating
   plainly since it's easy to get backwards, and getting it backwards
   means the bot loses by design, not by bad luck.
2. **Over 2 / Under 7's standard error.** It's tempting to reach for the
   multinomial covariance formula (`Var(sum) = sum(Var) + 2*sum(Cov)`,
   `Cov(p_i,p_j) = -p_i*p_j/n`) to combine three digit-cells' variances.
   That's solving a harder problem than the one in front of us: grouping
   several multinomial cells into "in the group" vs "not" collapses them
   into an EXACT two-outcome binomial, so `p_hat_group`'s standard error
   is just `sqrt(p_fair*(1-p_fair)/n)` -- no covariance term needed. This
   is also, in hindsight, exactly what the even/odd bot's `zscore.py`
   already was: "even vs odd" IS a grouped-binomial split of the same
   10-category multinomial, just a 5/5 split instead of 3/7 or 1/9.

## Digit Differs' anchor-then-corroborate design

Fitting ARMA, Ljung-Box, and the runs test on all 10 digits every tick
would be a real 10x cost multiplier over a single group lane. Instead,
Differs picks its candidate digit FIRST from cheap raw frequency counting
(`argmin` over `digit_multinomial.estimate().probs`), then runs every
other layer -- Markov, ARMA, Ljung-Box, runs test -- on just THAT one
digit's indicator series. This keeps Differs' per-tick cost in line with a
single Over/Under lane instead of multiplying it by 10, while still
bringing every intelligence layer to bear on the actual candidate.

## Resolving the multiple-comparisons problem (the "Thread A" question)

Testing all 10 digits for "is this one significantly cold" every tick
means roughly a 1-in-10 chance that *some* digit clears a per-digit alpha
purely from multiple looks, even under perfect fairness -- worse than any
single cell's own alpha suggests. Two fixes were on the table: a flat
Bonferroni split (alpha/10 per digit) or gating on the joint 10-cell
chi-square first. Bonferroni treats the 10 tests as independent; they're
not (they're 10 draws from one multinomial that sums to 1), so the joint
gate is the more statistically honest choice, and it's what's
implemented: `digit_multinomial.estimate().joint_significant` must be
true before ANY lane trusts an individual digit's or group's residual.
Digit Differs goes further and refuses to even nominate a candidate digit
until this gate passes (see `Ensemble.evaluate_differs`).

This mattered enough to be worth naming explicitly when picking between
it and the other open design question at the time (the Over/Under SE
question above): a wrong multiple-comparisons correction actively lets
losing trades in (false-positive "cold digit" calls are -EV, full stop,
since they're not real edge), where an overly conservative SE just costs
missed trade frequency -- a real cost, but a much safer failure mode. That
asymmetry is why the joint gate got built first.

## What's shared with the even/odd bot's design, and what's new

Reused as-is (same math, same reasoning, ported over): `src/stats/markov.py`
(already computes a full 10-digit distribution, `MarkovEstimate.probs[d]`
needed no changes at all), `src/digit_buffer.py`, `src/deriv_client.py`,
`src/risk.py`, `src/martingale.py`, `src/pnl_ledger.py`, `src/learner.py`,
`src/storage/supabase_client.py`.

Rebuilt as GENERIC (operate on any series/group, not locked to parity):
`src/stats/ljung_box.py`, `src/stats/runs_test.py`, `src/stats/arma.py` all
take a plain `list[float]`/`list[int]` series now, so every lane can point
them at its own indicator series (Over 2's hit/miss series, Under 7's,
or Differs' picked digit's) instead of the parity-only series the even/odd
bot's versions were locked to.

New for this bot: `src/stats/digit_multinomial.py` (the joint 10-cell
gate), `src/stats/group_test.py` (the exact grouped-binomial test),
`src/ensemble.py`'s unified claim evaluator, `src/executor.py` (barrier +
three contract types), `src/duration_selector.py` (generalized with a
`hit_fn` callback instead of a hardcoded even/odd/over/under check).

## A bug the smoke test caught before this shipped

`src/executor.py`'s EV check originally computed `conservative_p` straight
from `result.p_fair` the way the even/odd bot did -- valid there because
its `p_fair` (0.5) genuinely WAS the trade's own win probability. Here,
`result.p_fair` is the GROUP's fair probability (0.3 for Over/Under, 0.1
for Differs) -- the trade actually wins on the group's *complement*. Left
as ported, every EV check compared a ~30% "win" chance against a ~1.35x
payout, which never clears, so the bug silently blocked every trade
regardless of how strong the underlying edge was. The smoke test's
assertion (`len(fake_client.bought) > 0` against a strongly biased
stream) caught this immediately -- zero trades executed on data biased
strongly enough that dozens should have fired. Fixed by computing
`p_fair_win = 1 - result.p_fair` explicitly in the executor, matching what
`src/bot.py`'s own pending-prediction bookkeeping was already doing
correctly. Worth knowing about specifically because it's the kind of bug
that doesn't throw an exception or fail a type check -- it just quietly
trades nothing, forever, unless something is actively watching for zero
trade volume on a clearly-biased stream.

## A second bug, caught from live logs after deployment

Once live, `arma` was showing up on Digit Differs evaluations with an
absurdly tight standard error (`se=0.0001`) and combined-edge confidence
readings like `+1006 SE` -- not a real confidence level. Cause: when the
picked (coldest) digit had zero occurrences anywhere in the current
window, its +1/-1 indicator series was numerically constant. Yule-Walker
"fits" a constant series without error (`phi=0`, `resid_var=0` exactly),
and `forecast()`'s `se = max(resid_var**0.5/2, 1e-4)` floor then turned a
literally unprecedented event into the single most confident vote in the
whole ensemble -- backwards, since zero occurrences deserves more caution,
not less. `runs_test.py` already had the right instinct here (it refuses
outright when one outcome never occurred in the window, which is why
`runs=n/a` shows up on exactly the same log lines) -- `arma.fit()` now has
the equivalent guard: it returns `None` whenever the input series has
(numerically) zero variance, generalizing that same "can't test something
that never happened" refusal from a +1/-1 occurrence count to any
real-valued series. Re-running the exact scenario from the live log after
the fix: `combined=+0.1000(se=0.0222, +4.5SE)` instead of
`combined=+0.0999(se=0.0001, +1006.0SE)` -- same underlying edge, honestly
priced uncertainty instead of an artifact.

## Independent firing, independent risk state

Over 2, Under 7, and Digit Differs evaluate and fire completely
independently every tick -- a single tick can produce zero, one, two, or
all three trades simultaneously. Each lane gets its own `Learner`
(weight-calibration state) and its own consecutive-loss/concurrent-open/
cooldown tracking in `RiskManager` (keyed internally as `"SYMBOL:LANE"`,
which required no changes to `risk.py`/`martingale.py` since they were
already just string-keyed). The one thing that ISN'T split per lane:
`MAX_DAILY_LOSS_PCT` and the account balance are global across the whole
bot, all lanes and symbols combined -- that's the correct semantics for an
account-level circuit breaker, not an oversight.

## Key config knobs

See `.env.example` for the full list. `LANES_ENABLED` (default
`OVER,UNDER,DIFFERS`) lets you run a subset if you want to stage the
rollout -- e.g. start with `LANES_ENABLED=OVER` alone. `OVER_BARRIER` and
`UNDER_BARRIER` (2 and 7 by default) set each group's size.
`MIN_MODELS_AGREEING` defaults to 6 out of a possible 8 slots per lane
(group_test, arma, markov orders 1-3, plus chi2/ljung_box/runs as gates)
-- the same ~75% agreement bar the even/odd bot converged on, treated here
as a starting point to backtest against, not a validated number for this
specific design.

## Supabase

Run `schema.sql` once. `digit_markov_state` is intentionally shared with
any other digit bot pointed at the same Supabase project -- the raw
last-digit Markov chain doesn't depend on contract type, so sharing lets
every bot's orders 2/3 warm up faster from combined history.

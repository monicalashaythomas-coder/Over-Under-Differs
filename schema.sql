-- Run this once against your Supabase project (SQL editor) before starting the bot.
--
-- digit_markov_state is SHARED with the even/odd and over/under bots' schemas
-- -- same table, same shape (symbol/order_/counts). The raw last-digit
-- Markov chain is contract-agnostic, so pointing this bot at the same
-- Supabase project as an existing digit bot lets all of them warm up
-- orders 2/3 faster from combined history. `create table if not exists`
-- is a no-op if another bot already created it -- safe to run in any order.

create table if not exists digit_multinomial_trades (
    id bigint generated always as identity primary key,
    symbol text not null,
    lane text not null,          -- 'OVER', 'UNDER', or 'DIFFERS'
    barrier int,                 -- the barrier/digit actually sent to Deriv for this trade
    contract_id bigint,
    duration_ticks int,
    stake numeric not null,
    payout numeric,
    profit numeric,
    win boolean,
    p_estimate numeric,
    combined_edge numeric,
    agreement_count int,
    votes_available int,
    reasons text,
    opened_epoch bigint,
    closed_epoch bigint,
    created_at timestamptz not null default now()
);

create table if not exists digit_multinomial_ensemble_log (
    id bigint generated always as identity primary key,
    symbol text not null,
    lane text not null,
    picked_digit int,            -- only set for DIFFERS -- which digit was evaluated this tick
    n int,
    p_fair numeric,               -- fair probability of the GROUP (0.3 for Over/Under, 0.1 for Differs)
    combined_edge numeric,
    combined_se numeric,
    agreement_count int,
    votes_available int,
    should_trade boolean,
    chi2_stat numeric,            -- joint 10-cell chi-square (Thread-A gate)
    chi2_p numeric,
    group_test_z numeric,         -- exact grouped-binomial test (see src/stats/group_test.py)
    group_test_p numeric,
    markov1_edge numeric,
    markov2_edge numeric,
    markov3_edge numeric,
    ljungbox_q numeric,
    ljungbox_p numeric,
    runs_z numeric,
    runs_p numeric,
    arma_edge numeric,
    arma_se numeric,
    reasons text,
    created_at timestamptz not null default now()
);

create table if not exists digit_markov_state (
    symbol text not null,
    order_ int not null,
    counts jsonb not null,
    updated_at timestamptz not null default now(),
    primary key (symbol, order_)
);

create index if not exists idx_digit_multinomial_trades_symbol_lane
    on digit_multinomial_trades (symbol, lane, created_at desc);
create index if not exists idx_digit_multinomial_ensemble_log_symbol_lane
    on digit_multinomial_ensemble_log (symbol, lane, created_at desc);

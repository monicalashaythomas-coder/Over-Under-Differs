"""
Central configuration for the digit multinomial bot.

Three independently-firing lanes read the SAME per-digit multinomial
estimate (src/stats/digit_multinomial.py) every tick: Over N (bets the
digit exceeds OVER_BARRIER, fires when the low group 0..OVER_BARRIER is
running cold), Under N (bets the digit stays below UNDER_BARRIER, fires
when the high group UNDER_BARRIER..9 is running cold), and Digit Differs
(bets against whichever single digit is currently coldest). Each lane has
its own significance gates, its own Learner, its own martingale/risk
tracking (keyed as "SYMBOL:LANE" internally) -- see src/bot.py.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field


def _env_list(name: str, default: str) -> list[str]:
    raw = os.getenv(name, default)
    return [s.strip() for s in raw.split(",") if s.strip()]


def _env_float(name: str, default: float) -> float:
    return float(os.getenv(name, str(default)))


def _env_int(name: str, default: int) -> int:
    return int(os.getenv(name, str(default)))


def _env_int_list(name: str, default: str) -> list[int]:
    raw = os.getenv(name, default)
    return [int(s.strip()) for s in raw.split(",") if s.strip()]


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class DerivConfig:
    app_id: str = field(default_factory=lambda: os.getenv("DERIV_APP_ID", ""))
    api_token: str = field(default_factory=lambda: os.getenv("DERIV_API_TOKEN", ""))
    endpoint: str = field(
        default_factory=lambda: os.getenv("DERIV_WS_ENDPOINT", "wss://ws.derivws.com/websockets/v3")
    )


@dataclass(frozen=True)
class SupabaseConfig:
    url: str = field(default_factory=lambda: os.getenv("SUPABASE_URL", ""))
    service_key: str = field(default_factory=lambda: os.getenv("SUPABASE_SERVICE_KEY", ""))
    enabled: bool = field(default_factory=lambda: _env_bool("SUPABASE_ENABLED", True))


@dataclass(frozen=True)
class TradingConfig:
    symbols: list[str] = field(default_factory=lambda: _env_list("SYMBOLS", "R_10,R_25,R_50,R_75,R_100"))

    # Lane group definitions. OVER_BARRIER=2 => low group {0,1,2} (fair 0.3);
    # UNDER_BARRIER=7 => high group {7,8,9} (fair 0.3). Digit Differs has no
    # barrier setting -- its group is a single digit, chosen fresh each tick.
    over_barrier: int = field(default_factory=lambda: _env_int("OVER_BARRIER", 2))
    under_barrier: int = field(default_factory=lambda: _env_int("UNDER_BARRIER", 7))
    lanes_enabled: list[str] = field(default_factory=lambda: _env_list("LANES_ENABLED", "OVER,UNDER,DIFFERS"))

    stake: float = field(default_factory=lambda: _env_float("STAKE", 1.0))
    currency: str = field(default_factory=lambda: os.getenv("CURRENCY", "USD"))
    duration_ticks: int = field(default_factory=lambda: _env_int("DURATION_TICKS", 1))
    max_price_slippage_pct: float = field(default_factory=lambda: _env_float("MAX_PRICE_SLIPPAGE_PCT", 5.0))

    duration_candidates: list[int] = field(default_factory=lambda: _env_int_list("DURATION_CANDIDATES", "1,3,5"))
    duration_mc_samples: int = field(default_factory=lambda: _env_int("DURATION_MC_SAMPLES", 500))
    duration_mc_block_size: int = field(default_factory=lambda: _env_int("DURATION_MC_BLOCK_SIZE", 10))

    buffer_size: int = field(default_factory=lambda: _env_int("BUFFER_SIZE", 1000))
    markov_orders: list[int] = field(default_factory=lambda: [1, 2, 3])

    # Recency weighting for the per-digit multinomial estimate (see
    # src/stats/digit_multinomial.py's module docstring): each tick's
    # contribution to a digit's count decays by half every this-many-ticks
    # further back, so the Digit Differs "coldest digit" pick (and the
    # Over/Under group estimate) reacts to a real recent run instead of
    # needing ~100+ ticks to move against a 1000-tick equal-weight
    # average. 0 (or unset) disables weighting and reproduces the
    # original equal-weight behavior exactly.
    recency_half_life_ticks: float = field(default_factory=lambda: _env_float("RECENCY_HALF_LIFE_TICKS", 300.0))

    # Statistical gating -- see src/ensemble.py for how these combine.
    # MIN_MODELS_AGREEING default of 6 mirrors the same reasoning as the
    # even/odd bot: 8 possible slots per lane (group_test, arma, markov x3,
    # chi2, ljung_box, runs), and 6/8=75% preserves that project's ~80%
    # agreement bar rather than silently loosening it. Retune from a
    # backtest, not by assumption.
    alpha: float = field(default_factory=lambda: _env_float("ALPHA", 0.01))
    min_edge: float = field(default_factory=lambda: _env_float("MIN_EDGE", 0.03))
    min_edge_sigma_multiple: float = field(default_factory=lambda: _env_float("MIN_EDGE_SIGMA_MULTIPLE", 2.0))
    min_models_agreeing: int = field(default_factory=lambda: _env_int("MIN_MODELS_AGREEING", 6))
    min_markov_state_count: int = field(default_factory=lambda: _env_int("MIN_MARKOV_STATE_COUNT", 30))

    ljung_box_lags: int = field(default_factory=lambda: _env_int("LJUNG_BOX_LAGS", 10))
    arma_ar_order: int = field(default_factory=lambda: _env_int("ARMA_AR_ORDER", 3))
    arma_ma_order: int = field(default_factory=lambda: _env_int("ARMA_MA_ORDER", 1))
    arma_min_n: int = field(default_factory=lambda: _env_int("ARMA_MIN_N", 150))

    # Risk / circuit breakers -- applied PER LANE (a symbol running all
    # three lanes has three independent risk states, keyed "SYMBOL:LANE").
    max_daily_loss_pct: float = field(default_factory=lambda: _env_float("MAX_DAILY_LOSS_PCT", 10.0))
    max_consecutive_losses: int = field(default_factory=lambda: _env_int("MAX_CONSECUTIVE_LOSSES", 6))
    max_concurrent_open: int = field(default_factory=lambda: _env_int("MAX_CONCURRENT_OPEN", 1))
    cooldown_after_trade_s: float = field(default_factory=lambda: _env_float("COOLDOWN_AFTER_TRADE_S", 0.0))

    weight_learning_rate: float = field(default_factory=lambda: _env_float("WEIGHT_LEARNING_RATE", 0.1))
    calibration_window: int = field(default_factory=lambda: _env_int("CALIBRATION_WINDOW", 200))
    calibration_pause_threshold: float = field(
        default_factory=lambda: _env_float("CALIBRATION_PAUSE_THRESHOLD", 0.08)
    )

    martingale_enabled: bool = field(default_factory=lambda: _env_bool("MARTINGALE_ENABLED", False))
    martingale_factor: float = field(default_factory=lambda: _env_float("MARTINGALE_FACTOR", 2.5))
    martingale_max_steps: int = field(default_factory=lambda: _env_int("MARTINGALE_MAX_STEPS", 3))


@dataclass(frozen=True)
class Settings:
    deriv: DerivConfig = field(default_factory=DerivConfig)
    supabase: SupabaseConfig = field(default_factory=SupabaseConfig)
    trading: TradingConfig = field(default_factory=TradingConfig)
    log_level: str = field(default_factory=lambda: os.getenv("LOG_LEVEL", "INFO"))
    dry_run: bool = field(default_factory=lambda: _env_bool("DRY_RUN", False))
    log_every_evaluation: bool = field(default_factory=lambda: _env_bool("LOG_EVERY_EVALUATION", True))


SETTINGS = Settings()

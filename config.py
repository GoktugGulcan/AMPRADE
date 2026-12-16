import os
from dotenv import load_dotenv

load_dotenv()


def _secret(vault_key: str, env_var: str, default: str = "") -> str:
    """Vault-first secret lookup. The dashboard writes user-supplied keys to
    the encrypted vault; .env remains an optional escape hatch. Imported
    lazily to avoid a hard dependency cycle if cryptography is missing
    during a fresh checkout."""
    try:
        from utils.settings_vault import resolve_secret
        return resolve_secret(vault_key, env_var, default)
    except Exception:
        return os.getenv(env_var, default)


# =========================================================
# ASSET CONFIGURATION & LIVE INTEGRATION
# =========================================================
PAPER_TRADING = os.getenv("PAPER_TRADING", "True").strip().lower() != "false"
BINANCE_API_KEY = _secret("binance_api_key", "BINANCE_API_KEY")
BINANCE_API_SECRET = _secret("binance_api_secret", "BINANCE_API_SECRET")

# Live trading safety bar: PAPER_TRADING=False alone is not enough — the
# operator must also set I_CONFIRM_I_UNDERSTAND_RISK=YES in the environment.
# This guards against an accidental .env edit putting real funds at risk.
LIVE_RISK_ACK = os.getenv("I_CONFIRM_I_UNDERSTAND_RISK", "").strip().upper()

# Optional alerting (Telegram). All fields blank → alerts disabled.
TELEGRAM_BOT_TOKEN = _secret("telegram_bot_token", "TELEGRAM_BOT_TOKEN")
TELEGRAM_CHAT_ID   = _secret("telegram_chat_id", "TELEGRAM_CHAT_ID")

EXCHANGE_ID = "binance"
PRIMARY_ASSET = "SOL/USDT"      # default primary, also used as PriceLoader alias
SYMBOL = PRIMARY_ASSET          # alias for PriceLoader compatibility
MACRO_ANCHOR = "BTC/USDT"       # macro context (used by feature engineer for sma200_dist etc.)
SUPPORTED_ASSETS = ["SOL/USDT", "BTC/USDT", "ETH/USDT", "BNB/USDT"]

# Multi-asset trading: which assets are actively scanned for entry signals.
# Can be mutated at runtime via state_controller / API.
# MACRO_ANCHOR (BTC) is always loaded for macro context regardless of this list.
ACTIVE_ASSETS = ["SOL/USDT", "BNB/USDT"]

# Multi-Timeframe definitions
TF_ENTRY = "5m"      # Shock detection & execution precision
TF_SIGNAL = "15m"    # Signal generation (Exhaustion Core)
TF_REGIME = "1h"     # Regime classification
TF_MACRO = "4h"      # Long-term macro trend filtering
TIMEFRAME = TF_SIGNAL  # alias for PriceLoader compatibility

# Capital & Trade Baseline
STARTING_BALANCE = 1000.0
BASE_RISK_PCT = 0.01
RISK_PER_TRADE_PCT = BASE_RISK_PCT  # alias for BacktestEngine compatibility

# =========================================================
# ENTERPRISE RESILIENCE THRESHOLDS (The 7 Rules)
# =========================================================

# 1. P2 Shock Detection Logic (Microstructure)
SHOCK_BTC_5M_DROP_PCT = -0.012      # -1.2% in 5m
SHOCK_SOL_5M_DROP_PCT = -0.018      # -1.8% in 5m
SHOCK_VOL_MULTIPLIER = 2.0          # Volume spike threshold vs rolling mean
SHOCK_ATR_MULTIPLIER = 2.5          # ATR expansion threshold vs baseline

# 2. Latency Budgets (milliseconds)
LATENCY_MARKET_LOOP_MS = 300
LATENCY_ML_INFERENCE_MS = 50
LATENCY_NEWS_PARSE_MS = 500

# 3. News Impact Decay
NEWS_DECAY_LAMBDA = 0.0231          # Halves impact every ~30 mins: e^(-0.0231 * 30) ≈ 0.5

# 4. BTC Correlation Switch
CORRELATION_THRESHOLD = 0.4         # Under 40%, BTC macro influence is cut from ML

# 5. Model Health & Drift Severity
HEALTH_SCORE_THRESHOLD = 50.0       # Auto-raise threshold / reduce risk if drops below
DRIFT_SEVERE_THRESHOLD = 0.25       # Distribution shift distance tracking

# 6. P1 Risk Governance & Kill-Switch
KILL_SWITCH_DD_PCT = 0.15           # 15% Max Portfolio DD
MAX_DAILY_LOSS_PCT = 0.02           # 2% Max Daily Loss
MAX_CONSECUTIVE_SL = 5              # Halts system on 5 straight stop losses
MAX_CONCURRENT_POSITIONS = 4        # Hard limit (1 per asset across ACTIVE_ASSETS)

# Capital Efficiency Limits
MAX_LEVERAGE = 3.0
MAX_POS_SIZE_MULTIPLIER = 1.5       # Position size cap = BASE_RISK * 1.5x (max confidence)
FUNDING_RATE_PER_8H = 0.0001        # Example per 8-hour perp funding rate assumption

# =========================================================
# EXHAUSTION CORE LOGIC (SOL/USDT defaults)
# =========================================================
# These defaults are the result of walk-forward optimization on 6 months
# of SOL/USDT 15m data (sweep_walkforward.py). Profitable in BOTH the
# in-sample (3.5mo) and out-of-sample (2.5mo) windows: combined +10.6%
# return, max DD 5.5%, profit factor 1.46/2.70 (IS/OOS).
#
# CRITICAL: backtest_multi_asset.py shows these params overfit SOL —
# applied unchanged to BTC/ETH/BNB they hit the 15% DD kill-switch.
# Each new asset MUST have its own walk-forward sweep; results stored
# in PER_ASSET_PARAMS below. Until an asset is validated, the API
# refuses to add it to ACTIVE_ASSETS.
SL_ATR_MULTIPLIER  = 0.75      # tight stop
TP_ATR_MULTIPLIER  = 3.5       # large target → 4.7:1 R:R
MAX_HOLDING_CANDLES = 20
Z_THRESHOLD        = 3.0       # selective panic threshold
RSI_THRESHOLD      = 30.0
SMA200Z_THRESHOLD  = 1.5
ADX_MAX            = 45
EXHAUSTION_LOOKBACK = 3        # short window catches fresh panic

# Per-asset tuned parameter overrides (populated by sweep_walkforward.py).
# Schema per asset:
#   {sl, tp, max_hold, z, rsi, sma200z, adx_max, lookback,
#    is_return_pct, oos_return_pct, validated_at_iso}
# An asset NOT in this dict cannot be activated for live trading.
#
# Sweep results (sweep_walkforward.py --asset <SYMBOL>, 162 combos × IS+OOS):
#   SOL/USDT → robust combo found, +9.49% / 6mo backtest.
#   BNB/USDT → 3 robust combos, modest but real edge (+1.0% IS / +1.0% OOS).
#   BTC/USDT → NO ROBUST COMBINATIONS (2026-04-26). BTC's 15m microstructure
#              does not exhibit the panic/euphoria pattern the strategy keys on.
#              Do NOT trade BTC with this strategy.
#   ETH/USDT → NO ROBUST COMBINATIONS (2026-04-26). Same as BTC.
PER_ASSET_PARAMS: dict[str, dict] = {
    "SOL/USDT": {
        "sl": SL_ATR_MULTIPLIER,
        "tp": TP_ATR_MULTIPLIER,
        "max_hold": MAX_HOLDING_CANDLES,
        "z": Z_THRESHOLD,
        "rsi": RSI_THRESHOLD,
        "sma200z": SMA200Z_THRESHOLD,
        "adx_max": ADX_MAX,
        "lookback": EXHAUSTION_LOOKBACK,
        "is_return_pct": 1.46,
        "oos_return_pct": 2.70,
        "validated_at_iso": "2026-04-25",
    },
    "BNB/USDT": {
        # Top combo from sweep_walkforward_BNB_USDT_merged.csv (most consistent
        # min(IS, OOS) return). 8 total trades / 6mo, both windows positive.
        "sl": 1.0,
        "tp": 3.5,
        "max_hold": MAX_HOLDING_CANDLES,
        "z": 3.25,
        "rsi": 30.0,
        "sma200z": SMA200Z_THRESHOLD,  # not swept; at default
        "adx_max": ADX_MAX,            # not swept; at default
        "lookback": 3,
        "is_return_pct":  1.145,
        "oos_return_pct": 1.003,
        "validated_at_iso": "2026-04-26",
    },
}

# Minimum candles needed for feature engineering (largest rolling window = 252)
MIN_CANDLES_REQUIRED = 300

# =========================================================
# ML GATE (Adaptive Base)
# =========================================================
# DISABLED: Walk-forward optimization showed MLGate hurts performance with
# strict ExhaustionStrategy params (Z=3.0, lookback=3). Strict strategy is
# itself the edge — additional ML filtering produces only 2 trades / 6mo,
# both losses. Re-enable after retraining ML model on the new strict signal
# set (currently insufficient samples per fold).
ML_GATE_ENABLED = False
ML_BASE_REJECT_THRESHOLD = 0.45     # Adapts dynamically based on regime/health
MODEL_SEED = 42

# =========================================================
# LSTM CONFIGURATION
# =========================================================
LSTM_LOOKBACK = 60                  # 60 × 15m = 15 hours of context
LSTM_HIDDEN_SIZE = 128
LSTM_NUM_LAYERS = 2
LSTM_DROPOUT = 0.3
LSTM_PRICE_FEATURES = 8             # close,volume,atr,rsi,adx,close_z_score,bb_width_pct,atr_percentile
LSTM_SENTIMENT_FEATURES = 4         # agg_nis, velocity, momentum, polarity
LSTM_INPUT_SIZE = LSTM_PRICE_FEATURES + LSTM_SENTIMENT_FEATURES   # 12

# Sentiment window: how far back to aggregate news for each candle
SENTIMENT_LOOKBACK_HOURS = 4
SENTIMENT_DECAY_LAMBDA = NEWS_DECAY_LAMBDA

# Signal confidence threshold for LSTM predictions
LSTM_CONFIDENCE_THRESHOLD = 0.55

# LSTM engine: ON by default. With ~200+ articles in the news store the
# model produces usable probabilities; below the threshold the agent
# automatically falls back to the rule-based ExhaustionStrategy.
LSTM_ENABLED = os.getenv("LSTM_ENABLED", "True").strip().lower() != "false"

# Minimum articles required before the LSTM model can produce trustworthy
# predictions. Below this, the agent reports a "WAITING FOR NEWS DATA" state
# and falls back to the rule-based ExhaustionStrategy. Used by API /state and
# the LiveScanPanel progress bar so the user can SEE data being collected.
#
# 500 is the realistic threshold for RSS-only operation (~1-2 weeks of
# polling 6 free feeds). The original 2000 target assumed paid CryptoPanic
# access, which we no longer require for product viability.
LSTM_MIN_ARTICLES = int(os.getenv("LSTM_MIN_ARTICLES", "200"))

# =========================================================
# NEWS INFRASTRUCTURE
# =========================================================
# CryptoPanic free tier: max 40 articles/page, ~10 req/min
CRYPTOPANIC_RATE_LIMIT_DELAY = 7    # seconds between requests
NEWS_POLL_INTERVAL_SEC = 300        # check for new news every 5 minutes

# NewsAPI (newsapi.org) — free tier: 100 req/day, 30-day lookback
NEWS_API_KEY = _secret("news_api_key", "NEWS_API_KEY")
CRYPTOPANIC_API_KEY = _secret("cryptopanic_api_key", "CRYPTOPANIC_API_KEY")

# RSS feed sources (no API key required)
RSS_FEEDS = [
    "https://www.coindesk.com/arc/outboundfeeds/rss/",
    "https://cointelegraph.com/rss",
    "https://decrypt.co/feed",
    "https://cryptoslate.com/feed/",
    "https://ambcrypto.com/feed/",
    "https://www.theblock.co/rss.xml",
]

# Source credibility weights for NIS scoring
SOURCE_WEIGHTS = {
    "coindesk.com":         1.0,
    "cointelegraph.com":    0.9,
    "decrypt.co":           0.85,
    "theblock.co":          0.85,
    "cryptoslate.com":      0.75,
    "ambcrypto.com":        0.7,
    "cryptopanic.com":      0.75,
    "default":              0.6,
}

# =========================================================
# FEES & EXECUTION
# =========================================================
FEE_TAKER = 0.0005                  # 0.05% Exchange taker fee
FEE_MAKER = 0.0002                  # 0.02% Exchange maker fee
FEE_ENTRY = FEE_TAKER               # alias used by run_backtest.py
FEE_EXIT  = FEE_TAKER               # alias used by run_backtest.py
SLIPPAGE = 0.0005                   # 0.05% Synthetic slippage

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data_cache")
MODEL_DIR = os.path.join(BASE_DIR, "saved_models")
LOG_DIR = os.path.join(BASE_DIR, "logs")

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)


def validate_config() -> dict:
    """
    Fail-fast config check. Call this at process startup (agent + API).
    Returns a status dict with mode + warnings; raises RuntimeError on
    fatal misconfiguration (e.g. live trading without API keys).
    """
    warnings: list[str] = []

    if not PAPER_TRADING:
        if not BINANCE_API_KEY or not BINANCE_API_SECRET:
            raise RuntimeError(
                "PAPER_TRADING=False but BINANCE_API_KEY/SECRET are not set. "
                "Either set the secrets in .env or flip PAPER_TRADING=True."
            )
        if LIVE_RISK_ACK != "YES":
            raise RuntimeError(
                "Refusing to start in LIVE mode without explicit risk "
                "acknowledgement. Set I_CONFIRM_I_UNDERSTAND_RISK=YES in your "
                ".env to confirm you accept full responsibility for live trades. "
                "If you did not mean to enable live mode, set PAPER_TRADING=True."
            )

    if not ACTIVE_ASSETS:
        warnings.append("ACTIVE_ASSETS is empty — no signals will be scanned.")

    for a in ACTIVE_ASSETS:
        if a not in PER_ASSET_PARAMS:
            warnings.append(
                f"ACTIVE_ASSETS contains '{a}' but it has no PER_ASSET_PARAMS entry — "
                f"the agent will skip it."
            )
        if a not in SUPPORTED_ASSETS:
            warnings.append(
                f"ACTIVE_ASSETS contains '{a}' which is NOT in SUPPORTED_ASSETS."
            )

    if NEWS_API_KEY == "":
        warnings.append("NEWS_API_KEY is empty — NewsAPI fallback disabled (RSS still works).")

    if CRYPTOPANIC_API_KEY == "":
        # No-op informational note. RSS-only is the default, supported path —
        # CryptoPanic is an optional boost, not a requirement for the product
        # to function. The user adds it from Settings if they want it.
        warnings.append(
            "CryptoPanic API key not set — running in RSS-only news mode "
            "(supported, recommended default). Add a key from Settings to "
            "increase article volume."
        )

    return {
        "mode": "paper" if PAPER_TRADING else "live",
        "active_assets": list(ACTIVE_ASSETS),
        "validated_assets": list(PER_ASSET_PARAMS.keys()),
        "ml_gate_enabled": ML_GATE_ENABLED,
        "lstm_enabled": LSTM_ENABLED,
        "lstm_min_articles": LSTM_MIN_ARTICLES,
        "telegram_alerts": bool(TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID),
        "warnings": warnings,
    }

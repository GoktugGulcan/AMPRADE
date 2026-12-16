import os
from dotenv import load_dotenv

load_dotenv()


# vault first, then .env
def _secret(vault_key: str, env_var: str, default: str = "") -> str:
    try:
        from utils.settings_vault import resolve_secret
        return resolve_secret(vault_key, env_var, default)
    except Exception:
        return os.getenv(env_var, default)


PAPER_TRADING = os.getenv("PAPER_TRADING", "True").strip().lower() != "false"
BINANCE_API_KEY = _secret("binance_api_key", "BINANCE_API_KEY")
BINANCE_API_SECRET = _secret("binance_api_secret", "BINANCE_API_SECRET")

# live trading also needs I_CONFIRM_I_UNDERSTAND_RISK=YES
LIVE_RISK_ACK = os.getenv("I_CONFIRM_I_UNDERSTAND_RISK", "").strip().upper()

# telegram alerts, leave blank to disable
TELEGRAM_BOT_TOKEN = _secret("telegram_bot_token", "TELEGRAM_BOT_TOKEN")
TELEGRAM_CHAT_ID   = _secret("telegram_chat_id", "TELEGRAM_CHAT_ID")

EXCHANGE_ID = "binance"
PRIMARY_ASSET = "SOL/USDT"
SYMBOL = PRIMARY_ASSET
MACRO_ANCHOR = "BTC/USDT"  # used for macro context
SUPPORTED_ASSETS = ["SOL/USDT", "BTC/USDT", "ETH/USDT", "BNB/USDT"]

# assets scanned for signals, can change at runtime
ACTIVE_ASSETS = ["SOL/USDT", "BNB/USDT"]

TF_ENTRY = "5m"
TF_SIGNAL = "15m"
TF_REGIME = "1h"
TF_MACRO = "4h"
TIMEFRAME = TF_SIGNAL

STARTING_BALANCE = 1000.0
BASE_RISK_PCT = 0.01
RISK_PER_TRADE_PCT = BASE_RISK_PCT

SHOCK_BTC_5M_DROP_PCT = -0.012  # -1.2% in 5m
SHOCK_SOL_5M_DROP_PCT = -0.018  # -1.8% in 5m
SHOCK_VOL_MULTIPLIER = 2.0
SHOCK_ATR_MULTIPLIER = 2.5

# latency limits (ms)
LATENCY_MARKET_LOOP_MS = 300
LATENCY_ML_INFERENCE_MS = 50
LATENCY_NEWS_PARSE_MS = 500

NEWS_DECAY_LAMBDA = 0.0231  # halves every ~30 min

CORRELATION_THRESHOLD = 0.4  # below this BTC is ignored

HEALTH_SCORE_THRESHOLD = 50.0
DRIFT_SEVERE_THRESHOLD = 0.25

KILL_SWITCH_DD_PCT = 0.15  # max drawdown
MAX_DAILY_LOSS_PCT = 0.02  # max daily loss
MAX_CONSECUTIVE_SL = 5  # stop after 5 losses in a row
MAX_CONCURRENT_POSITIONS = 4

MAX_LEVERAGE = 3.0
MAX_POS_SIZE_MULTIPLIER = 1.5
FUNDING_RATE_PER_8H = 0.0001

# tuned on 6 months of SOL/USDT 15m data, don't reuse for other assets
SL_ATR_MULTIPLIER  = 0.75
TP_ATR_MULTIPLIER  = 3.5
MAX_HOLDING_CANDLES = 20
Z_THRESHOLD        = 3.0
RSI_THRESHOLD      = 30.0
SMA200Z_THRESHOLD  = 1.5
ADX_MAX            = 45
EXHAUSTION_LOOKBACK = 3

# only assets listed here can be traded
# BTC and ETH failed validation (2026-04-26), don't add them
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
        "sl": 1.0,
        "tp": 3.5,
        "max_hold": MAX_HOLDING_CANDLES,
        "z": 3.25,
        "rsi": 30.0,
        "sma200z": SMA200Z_THRESHOLD,  # not swept
        "adx_max": ADX_MAX,  # not swept
        "lookback": 3,
        "is_return_pct":  1.145,
        "oos_return_pct": 1.003,
        "validated_at_iso": "2026-04-26",
    },
}

# longest rolling window is 252
MIN_CANDLES_REQUIRED = 300

# off because it made backtest results worse
ML_GATE_ENABLED = False
ML_BASE_REJECT_THRESHOLD = 0.45
MODEL_SEED = 42

LSTM_LOOKBACK = 60  # 15 hours on 15m
LSTM_HIDDEN_SIZE = 128
LSTM_NUM_LAYERS = 2
LSTM_DROPOUT = 0.3
LSTM_PRICE_FEATURES = 8
LSTM_SENTIMENT_FEATURES = 4
LSTM_INPUT_SIZE = LSTM_PRICE_FEATURES + LSTM_SENTIMENT_FEATURES

SENTIMENT_LOOKBACK_HOURS = 4
SENTIMENT_DECAY_LAMBDA = NEWS_DECAY_LAMBDA

LSTM_CONFIDENCE_THRESHOLD = 0.55

LSTM_ENABLED = os.getenv("LSTM_ENABLED", "True").strip().lower() != "false"

# below this the agent uses the rule-based strategy
LSTM_MIN_ARTICLES = int(os.getenv("LSTM_MIN_ARTICLES", "200"))

# CryptoPanic free tier: ~10 req/min
CRYPTOPANIC_RATE_LIMIT_DELAY = 7
NEWS_POLL_INTERVAL_SEC = 300  # 5 min

# free tier: 100 req/day
NEWS_API_KEY = _secret("news_api_key", "NEWS_API_KEY")
CRYPTOPANIC_API_KEY = _secret("cryptopanic_api_key", "CRYPTOPANIC_API_KEY")

# no API key needed
RSS_FEEDS = [
    "https://www.coindesk.com/arc/outboundfeeds/rss/",
    "https://cointelegraph.com/rss",
    "https://decrypt.co/feed",
    "https://cryptoslate.com/feed/",
    "https://ambcrypto.com/feed/",
    "https://www.theblock.co/rss.xml",
]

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

FEE_TAKER = 0.0005  # 0.05%
FEE_MAKER = 0.0002  # 0.02%
FEE_ENTRY = FEE_TAKER
FEE_EXIT  = FEE_TAKER
SLIPPAGE = 0.0005  # 0.05%

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data_cache")
MODEL_DIR = os.path.join(BASE_DIR, "saved_models")
LOG_DIR = os.path.join(BASE_DIR, "logs")

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)


def validate_config() -> dict:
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

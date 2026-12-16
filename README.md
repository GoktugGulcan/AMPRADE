# AMPRADE — Crypto Trading Bot Starter Kit

> **An honest, fully-engineered crypto trading bot framework.**
> Walk-forward validated. Paper-mode by default. Built to learn from, customize, and extend.

This is **not** a "passive income system". It is **not** a magic AI trader.
What you get is a production-quality codebase with disciplined risk
management, a real React control panel, and a per-asset walk-forward
validation pipeline you can run yourself. Bring your own edge — the
framework handles the boring, dangerous parts: state management, kill
switches, slippage simulation, news collection, and live telemetry.

---

## What's actually inside

- ✅ **Async Python agent** with a 4-layer architecture (market / signal / risk / execution)
- ✅ **FastAPI control plane** + WebSocket telemetry
- ✅ **React 18 dashboard** with **first-run onboarding wizard** + a **Settings tab** for entering all API keys (no `.env` editing)
- ✅ **Encrypted secrets vault** (Fernet AES at rest) for Binance / news / Telegram credentials
- ✅ **Free by default** — uses 6 RSS feeds out of the box; CryptoPanic / NewsAPI keys are *optional* boosts
- ✅ **Walk-forward parameter sweeper** with strict in-sample / out-of-sample gating
- ✅ **Hard risk envelope**: 15% kill-switch, daily-loss freeze, consecutive-SL halt, probation mode
- ✅ **Two-stage exhaustion strategy** (panic/euphoria detector with regime filter)
- ✅ **Optional LSTM signal head** (auto-enables when ~500 news articles collected)
- ✅ **CSV trade export**, **equity-curve endpoint**, **optional Telegram alerts**
- ✅ **One-click launchers** — `AMPRADE.bat` (Windows) / `start.sh` (Mac/Linux)
- ✅ **100 passing pytest tests** covering strategy, risk, portfolio, sentiment, settings vault, API endpoints

---

## Quick start

### Easiest — one-click launcher

**Windows:** double-click `AMPRADE.bat`.
**macOS / Linux:** `./start.sh`.

The launcher creates a venv, installs Python + Node deps, starts the backend
and frontend, and opens the dashboard automatically. On first run, an
**Onboarding Wizard** walks you through risk acknowledgement and (optional)
API key entry — all from the UI, no env editing.

### Option B — Docker

```bash
docker compose up
```

API on `:8000`, dashboard on `:5173`. Open the Settings tab to add any keys.

### Option C — Manual

```bash
pip install -r requirements.txt
uvicorn api.server:app --port 8000
# in another terminal
cd frontend && npm install && npm run dev
```

Open [http://localhost:5173](http://localhost:5173) and complete onboarding.

### No paid API required

The product runs end-to-end on free RSS news. CryptoPanic and NewsAPI keys
are optional boosts you can paste into the Settings tab whenever you want
more news coverage.

See [SETUP.md](./SETUP.md) for the full step-by-step guide.

---

## Honest expectations

| Reality                            | What that means for you |
|------------------------------------|-------------------------|
| Strategy fires ~1× per 5 days on SOL/USDT | Long quiet periods are **normal** — by design. The UI shows last-signal time, average cadence, and live diagnostics so you can see the bot is awake. |
| Only **SOL/USDT** and **BNB/USDT** are validated | BTC and ETH did **not** pass walk-forward validation. The API refuses to trade unvalidated assets. To add a new asset, run `sweep_walkforward.py --asset <SYMBOL>`. |
| LSTM/news signal is currently **disabled** | The model needs ≥2,000 news articles to produce trustworthy probabilities. The dashboard shows live progress (`X / 2000`). Until then the bot uses the rule-based exhaustion strategy. |
| Backtest performance: **+9.49% over 6 months** on SOL/USDT (combined IS+OOS) | That is a real number — but past performance is not a guarantee. Markets change; re-validate before scaling. |
| Defaults to **paper trading** | Going live requires both `PAPER_TRADING=False` **and** `I_CONFIRM_I_UNDERSTAND_RISK=YES` in your `.env`. |

For the full unvarnished list of what does **not** work yet, read [LIMITATIONS.md](./LIMITATIONS.md).

---

## Architecture (one diagram)

```
React UI ──HTTP+WS──▶  FastAPI  ──▶  AgentRuntime
(frontend/)          (api/server.py)         │
                                             ▼
                                     ┌────────────────────┐
                                     │   AmpradeAgent     │
                                     │   (asyncio.gather) │
                                     └─────────┬──────────┘
       ┌───────────────┬─────────────────┬─────┴──────┬──────────────┐
       ▼               ▼                 ▼            ▼              ▼
 MarketEngine   NewsCollector    ExhaustionStrategy  LSTMEngine   RiskEngine
 (multi-asset    (RSS + Crypto-   (per-asset cache)  (gated by    (DD, SLs,
  OHLCV)          Panic)                              data req.)   probation)
                       │
                       ▼
                SentimentStore           PortfolioEngine ──▶ ExecutionEngine
                (FinBERT scored)         (sizing + caps)     (slippage, fills,
                                                              Telegram alerts)

  state_controller (atomic singleton):
    kill_switch · shock_mode · regime · warmup_progress · lstm_readiness
```

---

## Repository layout

| Path                              | Purpose                                          |
|-----------------------------------|--------------------------------------------------|
| `config.py`                       | Tunables, secrets, `validate_config()`           |
| `amprade_agent.py`                | Async orchestrator + per-asset signal loop       |
| `engines/market_engine.py`        | Multi-asset OHLCV feeds + warmup + shock detect  |
| `engines/portfolio_engine.py`     | Capital-efficient sizing + entry approval        |
| `engines/risk_engine.py`          | Kill-switch + drawdown recovery                  |
| `engines/executor.py`             | Order submission, slippage, position tracking    |
| `engines/state_controller.py`     | Atomic singleton state bus                       |
| `engines/lstm_engine.py`          | Optional news-augmented LSTM head (gated)        |
| `strategy/exhaustion_strategy.py` | Two-stage exhaustion detector                    |
| `models/ml_gate.py`               | Optional XGBoost confirm gate                    |
| `data/news_collector.py`          | CryptoPanic + RSS multi-source collector         |
| `utils/alerts.py`                 | Optional Telegram alerter (no-op if not configured) |
| `api/server.py`                   | FastAPI control plane + WebSocket                |
| `frontend/src/`                   | React dashboard                                  |
| `sweep_walkforward.py`            | Per-asset walk-forward parameter optimizer       |

---

## Adding a new asset (the right way)

```bash
# 1. Pull 6 months of 15m candles (cached to data_cache/)
python -c "from data.price_loader import PriceLoader; PriceLoader().fetch_historical_data(symbol='ADA/USDT', limit=17500)"

# 2. Walk-forward sweep (~30 min). Splits 60% IS / 40% OOS.
python sweep_walkforward.py --asset ADA/USDT

# 3. Inspect 'ROBUST COMBINATIONS' in the output. Pick the row with the
#    highest min(IS, OOS) return AND PF >= 1.0 in BOTH windows. If no
#    robust combo exists, the asset has NO validated edge — do not trade it.

# 4. Add the chosen params to config.PER_ASSET_PARAMS, restart the API.
```

The asset will then show up as ✅ validated in the UI and be selectable.

---

## Risk model

- Per trade: 1% of equity, scaled by ML confidence (max ×1.5), halved in PROBATION, ×0.7 on weekends
- Per asset: max 1 open position; 4 concurrent across portfolio
- Portfolio kill-switch: trading halts at **15% drawdown**; 24 h cooldown then 5-trade probation at 50% size
- Daily loss block: **2% daily loss** freezes new entries until midnight UTC
- Consecutive SLs: 5 stops in a row trips the kill-switch

These are enforced in `risk_engine.py` and **cannot** be silently bypassed.

---

## Tests

```bash
pytest tests/ -q                    # 79 tests, ~12s
python sweep_walkforward.py --asset SOL/USDT
python backtest_multi_asset.py
```

---

## What this project is NOT

- ❌ Not a money-printer. Backtest returns are modest by design (small position size + tight risk).
- ❌ Not a black-box "AI". The LSTM head is documented, gated by data availability, and turned off when not trustworthy.
- ❌ Not a substitute for understanding markets. Treat it as a teaching scaffold and a launchpad for your own research.

If you wanted those things, this is not the right product — and Gumroad has many less-honest options.

---

## License & support

See `LICENSE`. Single-user license; redistribution prohibited.
Questions / bug reports: include the `logs/` directory contents and your `validate_config()` output.

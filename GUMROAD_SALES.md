# Gumroad Sales Page — copy/paste ready

## Product title
**AMPRADE — Crypto Trading Bot Starter Kit (Python + React)**

## Subtitle / tagline
A real, walk-forward-validated crypto bot framework with a live control panel — built for traders who want to learn, customize, and ship.

## Price
**$49** (single user, source-available)

## Cover hero (4 bullets, large)

- **One-click install.** Double-click `AMPRADE.bat` (Windows) or `./start.sh` (Mac/Linux). The launcher handles venv, deps, and opens the dashboard. No env files. No CLI gymnastics.
- **No paid APIs required.** Runs on free RSS news out of the box. CryptoPanic / NewsAPI keys are optional boosts you paste into the Settings tab.
- **Walk-forward validated.** SOL/USDT and BNB/USDT pre-tuned. Run `sweep_walkforward.py` to validate any new pair.
- **Honest about its limits.** No magic AI claims. Paper mode by default. Live mode requires both an in-UI Binance key and an explicit risk-acknowledgement env var.

## Long-form description

> If you've ever opened a "trading bot" and found 200 lines of `if RSI < 30: buy` — this isn't that.

AMPRADE is a complete, production-quality crypto trading framework. Not a money-printer, not a black-box AI: a **clean codebase you can actually read, extend, and trust** — wrapped in a real dashboard your non-coder friend could also run.

### What you get

- Async Python agent (4 layers: market / signal / risk / execution)
- FastAPI control plane + WebSocket telemetry
- React 18 dashboard with **first-run onboarding wizard** + a **Settings tab** — paste API keys in the UI, never edit `.env` again
- **Encrypted secrets vault** (Fernet AES at rest) for Binance, CryptoPanic, NewsAPI, Telegram credentials
- **Built-in connection tests** — one-click "Test Binance / CryptoPanic / Telegram" buttons surface real errors instantly
- Two-stage exhaustion strategy (panic / euphoria detector with regime filter)
- Walk-forward parameter sweeper (in-sample / out-of-sample, robust-combo gating)
- Hard risk envelope: 15% kill-switch, 2% daily-loss freeze, 5-consecutive-SL halt, probation mode
- Multi-source news collector — **6 free RSS feeds work out of the box**, paid sources optional
- Optional LSTM news head (auto-enables once ~500 articles are collected)
- CSV trade export · equity-curve endpoint · optional Telegram alerts
- One-click launchers + Docker Compose
- **100 passing pytest tests**

### Backtest performance (SOL/USDT, 6 months, 15m bars)

```
Total return:      +9.49%
Max drawdown:      ~5.5%
Profit factor:      1.46 (IS) / 2.70 (OOS)
Trades:             8–11 / 6 months  ← yes, low. By design.
```

The strategy fires only when |Z|>3.0, RSI extreme, and momentum reverses.
This is not a high-frequency bot — it is a high-precision one.

### What it is NOT

- ❌ Not a passive income system
- ❌ Not a guaranteed-profit AI
- ❌ Not a substitute for understanding markets

If you want one of those, please buy something else. There are many less honest products on this site.

### Who this is for

- Quant-curious developers who want a real codebase to learn from
- Traders comfortable with Python who want to plug in their own edge
- Anyone tired of "$1,000 AI bot" scams and wants to see what disciplined engineering actually looks like

### What you'll need

- 5 minutes for `docker compose up`
- Python 3.11+ or Docker
- (Optional) a Binance account if you ever want to leave paper mode

### Technical highlights

- Walk-forward validation refuses to trade unvalidated assets — the API literally rejects them
- Strategy params hot-reload from the UI without restarting the agent
- Atomic state controller keeps kill-switch / shock-mode / regime consistent across all engines
- 79 unit + integration tests covering strategy, risk, portfolio, sentiment, state controller

### Honest limitations

- LSTM/news head is OFF until the local news store reaches 2,000 articles (~4–6 weeks of collection)
- ML Gate is OFF — backtests showed it hurts the current strict signal set
- Only SOL/USDT and BNB/USDT have pre-validated parameters; BTC/ETH did NOT pass walk-forward
- Live trading is not stress-tested under exchange-side rate limiting

Full list in `LIMITATIONS.md` inside the package.

### What's included

- Full source code (Python backend + React frontend)
- `Dockerfile` + `docker-compose.yml`
- `SETUP.md` (5-minute install)
- `LIMITATIONS.md` (the honest list)
- All 79 tests
- A walk-forward sweep script you can point at any USDT pair

### License

Single-user. Source-available. No redistribution. You may modify freely for personal use.

---

## "Why $49?" block

Because that's what the engineering is worth — not the trading edge.

Comparable open-source frameworks (Freqtrade, Jesse, Hummingbot) are free
but require weeks of integration work to reach this state. Closed "AI bots"
sell for $200–$2,000 and are usually wrappers around the same indicators.

AMPRADE is a pre-integrated, pre-tested, **honest** middle ground.
You're paying for **time saved**, not future profits.

---

## FAQ

**Will this make me money?**
No promises. The strategy has a real walk-forward-validated edge on SOL/USDT, but past performance is not predictive. Always start in paper mode and stay there until you've watched it for weeks.

**Do I need API keys?**
Not for paper mode. Live mode needs Binance keys + an explicit risk env var.

**Is the AI / LSTM real?**
The model is real and trained on news embeddings. But it is **disabled** by default because the local news store is below the data threshold needed for trustworthy predictions. The dashboard shows live progress. We will not pretend an undertrained model is "AI".

**Can I change the strategy?**
Yes — that's the point. `strategy/exhaustion_strategy.py` is the reference implementation. Drop in your own that follows the same interface and the rest of the framework picks it up.

**Refund policy?**
Per Gumroad's standard 30-day refund policy.

**Support?**
Best-effort over email. Bug reports welcome with logs.

---

## Suggested Gumroad metadata

- **Category:** Software & Plugins → Developer Tools
- **Tags:** crypto, trading, python, react, fastapi, lstm, quant, bot, framework, open-source
- **Cover image idea:** Screenshot of the React dashboard with the system-state pill, warmup progress bars, and live diagnostics table all visible. Caption: *"What an honest bot dashboard looks like."*
- **Preview video idea (60 s):** Walk through `docker compose up` → dashboard load → start agent → watch warmup bars fill → show last-signal time and cadence panel.

---

## One-line elevator pitch (for X / threads)

> "I shipped my crypto bot as a $49 starter kit instead of a $999 'AI signal service'. Walk-forward validated, paper mode by default, full source code, no fake claims. Either it teaches you something or it doesn't — but it won't lie to you."

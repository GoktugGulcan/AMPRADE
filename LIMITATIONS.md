# Known Limitations — read before buying or going live

This document is here so you don't feel misled later. If anything below is
a deal-breaker for you, please do **not** purchase.

---

## 1. The strategy edge is narrow

- The validated edge is on **SOL/USDT** and **BNB/USDT** only.
- Walk-forward backtest (6 months, 17,500 × 15m bars) on SOL/USDT:
  combined **+9.49% return**, max DD ~5.5%, profit factor 1.46/2.70.
- BTC and ETH did **not** pass walk-forward gating — the cross-asset
  spot check hit the 15% drawdown kill-switch. The codebase **refuses
  to trade unvalidated assets**, but you should know the edge does not
  generalize for free.
- Trade frequency on SOL/USDT averages **~1 signal per 5 days**.
  Long quiet periods are normal and expected. The dashboard shows
  last-signal time and average cadence to make this visible.

## 2. The "AI / news / LSTM" piece is currently OFF

- The LSTM news-augmented model (`models/lstm_news_model.py`) exists
  and is fully wired, but it is **disabled** by default.
- Reason: the news store needs ≥ **2,000** scored articles to produce
  trustworthy predictions. With < ~500 articles backtests showed the
  model never crosses the confidence threshold — so it would emit
  noise, not signal.
- Enabling it before the data threshold is reached is dishonest.
  The dashboard shows live progress (`X / 2,000`) so you can see when
  it is actually ready.
- When you do flip it on, retrain with `python train_lstm_news.py` first.

## 3. The ML Gate (XGBoost) is also OFF by default

- Walk-forward optimization showed the gate **hurts** performance on the
  current strict signal set: 2 trades / 6 months, both losses.
- The rule-based exhaustion strategy IS the edge today.
- Re-enable only after retraining on a fresh signal sample.

## 4. Live trading caveats

- Live mode uses Binance via `ccxt`. We simulate slippage, partial fills
  and fees, but **real markets are messier**.
- We have **not** stress-tested live mode against:
  - WebSocket disconnects mid-fill
  - Exchange-side rate limiting under news shocks
  - Funding rate edge cases on perpetual contracts
- Defaults block live trading until you set BOTH:
  - `PAPER_TRADING=False`
  - `I_CONFIRM_I_UNDERSTAND_RISK=YES`
- **Use small size first.** This codebase has not been audited and is
  not a substitute for your own due diligence.

## 5. Walk-forward sweep is not bullet-proof

- 162 parameter combinations × IS/OOS = multiple-testing problem.
- We do **not** apply Bonferroni correction or Probabilistic Sharpe Ratio.
- Treat the SOL/USDT result as "real edge OR lucky" — the only way to be
  sure is to keep the bot in paper mode and watch it run forward.

## 6. Frontend coverage

- All 79 automated tests target the **backend**.
- The React UI has no Playwright/E2E tests yet.
- It is small (≈10 components) and visually testable, but you should
  expect occasional minor UI glitches in edge states.

## 7. Single-user license

- Source-available, redistribution prohibited. See `LICENSE`.
- No SLA. Bug reports are welcome but support is best-effort.

---

## What this product IS

- A clean, well-tested **trading bot framework**
- A working **walk-forward validation pipeline** you can run on your own data
- A real-time **React control panel** with live diagnostics
- A reasonable **risk model** that will not nuke your account on a bad day

## What this product IS NOT

- Not a money-printer
- Not a guaranteed-profit AI
- Not financial advice
- Not a substitute for understanding what you are doing

If those distinctions matter to you (they should), AMPRADE is built for
you. If they don't — please buy something else.

# AMPRADE — Setup Guide (5 minutes)

## 0. Prerequisites

- **Easiest path**: just Python 3.12+ and Node 20+ — the launcher handles the rest.
- **Docker path**: Docker Desktop (or Docker Engine + Compose plugin).

That's it. No GPU required. **No paid API keys required to use the product.**

---

## 1. Run it

### Option A — One-click launcher (recommended)

| Platform | Command |
|----------|---------|
| Windows  | Double-click `AMPRADE.bat` |
| macOS / Linux | `./start.sh` |

The launcher will:

1. Verify Python + Node are installed.
2. Create a venv and install dependencies (only on first run).
3. Install frontend deps (only on first run).
4. Start the backend (`:8000`) and frontend (`:5173`).
5. Open the dashboard in your browser.

If port 8000 is already in use, the launcher kills the squatting process so
you don't have to.

### Option B — Docker

```bash
docker compose up
```

API on `:8000`, dashboard on `:5173`. Same outcome, takes longer the first
time because images have to build. Keys and collected news are kept in a
Docker volume, separate from the launcher's data. `docker compose down -v`
deletes them.

After changing the code, run `docker compose up --build`.

### Option C — Manual

```bash
pip install -r requirements.txt
uvicorn api.server:app --port 8000
# in another terminal
cd frontend && npm install && npm run dev
```

Open <http://localhost:5173>.

---

## 2. First-run wizard

On the very first launch, an **Onboarding Wizard** appears. It walks you
through:

1. **Welcome** — what the product does and what it doesn't.
2. **Risk Acknowledgement** — required checkbox before continuing.
3. **Connections** — *all optional*. Paste any keys you have:
   - **CryptoPanic / NewsAPI** — boosts news volume; the bot works fine without them on RSS only.
   - **Telegram bot token + chat id** — push alerts on entries/exits.
   - **Binance API key/secret** — only needed for **live trading**. Paper mode does not need them.
4. **Default Strategy** — confirms you'll start with the validated SOL/USDT exhaustion strategy.

Anything you skip can be added later from the **Settings** tab. Keys are
encrypted at rest in `data/secrets.enc` (Fernet AES-128-CBC + HMAC-SHA256)
using a per-machine key in `data/.vault_key`. **They never appear in `.env`,
in logs, or in any API response.**

---

## 3. Settings tab

Open the **Settings** tab in the dashboard for:

- **Connections** — view which secrets are set, paste new values, or **clear** stored ones.
- **Connection Tests** — one-click "Test Binance / CryptoPanic / NewsAPI / Telegram" buttons that hit the real services and surface success or the exact error.
- **Risk &amp; Mode** — paper/live indicator, base risk %, max concurrent positions, kill-switch DD, max daily loss. All editable from the UI.

> **Live trading** requires both a stored Binance key/secret **and** the
> environment variable `I_CONFIRM_I_UNDERSTAND_RISK=YES` set on the host.
> The UI refuses to flip to live mode without that bar in place.

---

## 4. Start the agent

The agent does **not** start automatically. From the dashboard click **START**, or:

```bash
curl -X POST http://localhost:8000/agent/start
```

You'll see in the UI:

1. **System state pill** — `WARMING_UP` while the market buffer fills.
2. **Warmup progress bars** per active asset (`have / need`).
3. **News data progress** — `X / 500` until the LSTM head can come online.
4. **Per-asset live diagnostics** explaining why no signal is firing yet.

When a setup fires, the state flips to `SIGNAL_TRIGGERED` and (if Telegram is
configured) a push goes out.

---

## 5. Verify

```bash
pytest tests/ -q                          # 100 passed
curl http://localhost:8000/health         # {"ok": true, ...}
curl http://localhost:8000/state          # full state snapshot
curl http://localhost:8000/settings       # redacted secrets view
curl -X POST http://localhost:8000/settings/test/cryptopanic
curl http://localhost:8000/trades.csv > trades.csv
```

---

## 6. Add a second asset (optional)

```bash
python sweep_walkforward.py --asset BTC/USDT
# inspect "ROBUST COMBINATIONS", paste params into config.PER_ASSET_PARAMS, restart
```

The dashboard will then list the asset as `validated`.

---

## Troubleshooting

| Symptom | Cause | Fix |
|---------|-------|-----|
| UI shows `reconnecting` forever | Backend crashed or wrong port | Check the backend window / `docker compose logs api` |
| `WARMING_UP` for hours | First boot, no cached candles | Run `python -c "from data.price_loader import PriceLoader; PriceLoader().fetch_historical_data(symbol='SOL/USDT', limit=17500)"` once |
| `WAITING_FOR_NEWS` is stuck at low count | RSS-only collection is gradual (~1-2 weeks to 500) | Add a free CryptoPanic key under Settings to speed it up |
| Live mode won't enable | `I_CONFIRM_I_UNDERSTAND_RISK=YES` not in environment | Set the env var, restart the launcher, retry |
| Connection test for Binance fails | Wrong key, IP not whitelisted, or testnet/mainnet mismatch | Click *Test Binance* — the exact ccxt error is displayed |
| Encoding errors on Windows | Non-ASCII path (e.g. `Masaüstü/`) | Move the project to a plain-ASCII path **or** run via Docker |

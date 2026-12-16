import asyncio
import collections
import pandas as pd
import numpy as np
from datetime import datetime
import ccxt.async_support as ccxt

from config import (
    PRIMARY_ASSET, MACRO_ANCHOR, ACTIVE_ASSETS, TF_ENTRY, TF_SIGNAL, TF_REGIME, TF_MACRO,
    SHOCK_BTC_5M_DROP_PCT, SHOCK_SOL_5M_DROP_PCT, SHOCK_VOL_MULTIPLIER,
    ADX_MAX, MIN_CANDLES_REQUIRED
)
from engines.state_controller import state_controller
from utils.logger import get_logger

logger = get_logger("market_engine")

# How many recent candles to keep per asset/tf
# Must be > MIN_CANDLES_REQUIRED (300) + warmup headroom
TICK_BUFFER_SIZE = 600


class MarketRegimeClassifier:
    """True Regime Transition Logic with Hysteresis."""

    def __init__(self):
        self.current_regime = "TREND"
        self.regime_duration = 0
        self.min_duration = 3

    def classify(self, adx: float, vol_percentile: float, funding_momentum: float) -> str:
        proposed_regime = self.current_regime

        if vol_percentile > 0.90 and funding_momentum < -0.05:
            proposed_regime = "PANIC"
        elif adx < 20 and vol_percentile < 0.50:
            proposed_regime = "RANGE"
        elif adx > 25:
            proposed_regime = "TREND"
        elif self.current_regime == "PANIC" and vol_percentile < 0.70 and funding_momentum > 0:
            proposed_regime = "RECOVERY"

        if proposed_regime != self.current_regime:
            if self.regime_duration >= self.min_duration:
                self.current_regime = proposed_regime
                self.regime_duration = 0
            else:
                self.regime_duration += 1
        else:
            self.regime_duration += 1

        return self.current_regime


class MarketEngine:
    """
    Layer 1 Market Microstructure Engine.
    Handles Multi-TF data, Liquidity Features, True Regime Classification, and Shock Detection.

    OHLCV buffers store recent candles for each asset/tf pair so downstream
    engines can build feature sets without an extra fetch.
    """

    def __init__(self, event_queue: asyncio.Queue):
        self.event_queue = event_queue
        self.regime_classifier = MarketRegimeClassifier()
        self.running = False

        self.exchange = ccxt.binance({'enableRateLimit': True})

        # Latest single tick per asset/tf
        self.latest_data: dict = {}

        # Rolling OHLCV buffers: key = "ASSET_tf", value = deque of tick dicts
        self.ohlcv_buffers: dict[str, collections.deque] = {}

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _get_buffer(self, asset: str, tf: str) -> collections.deque:
        key = f"{asset}_{tf}"
        if key not in self.ohlcv_buffers:
            self.ohlcv_buffers[key] = collections.deque(maxlen=TICK_BUFFER_SIZE)
        return self.ohlcv_buffers[key]

    def get_ohlcv_dataframe(self, asset: str, tf: str) -> pd.DataFrame:
        """Returns the buffered candles as a DataFrame ready for FeatureEngineer."""
        buf = self._get_buffer(asset, tf)
        if len(buf) < 2:
            return pd.DataFrame()
        df = pd.DataFrame(list(buf))
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        df.set_index("timestamp", inplace=True)
        df = df[["open", "high", "low", "close", "volume"]]
        df = df[~df.index.duplicated(keep="last")]
        return df

    # ------------------------------------------------------------------
    # Live feeds
    # ------------------------------------------------------------------

    async def _live_ohlcv_feed(self, asset: str, tf: str, interval: int):
        """Fetches recent OHLCV candles from Binance and maintains the buffer."""
        buf = self._get_buffer(asset, tf)

        while self.running:
            try:
                await asyncio.sleep(interval)

                candles = await self.exchange.fetch_ohlcv(asset, tf, limit=5)
                if not candles:
                    continue

                latest_ts = buf[-1]["timestamp"] if buf else ""
                for c in candles:
                    ts = datetime.utcfromtimestamp(c[0] / 1000).isoformat()
                    if ts <= latest_ts:
                        continue  # skip candles already in buffer
                    tick = {
                        "timestamp": ts,
                        "open":   c[1],
                        "high":   c[2],
                        "low":    c[3],
                        "close":  c[4],
                        "volume": c[5],
                        "asset":  asset,
                        "tf":     tf,
                        "oi_delta":     0.0,
                        "funding_rate": 0.0001,
                    }
                    buf.append(tick)
                    latest_ts = ts
                    key = f"{asset}_{tf}"
                    self.latest_data[key] = tick

                if tf == TF_ENTRY and asset == PRIMARY_ASSET:
                    current_price = candles[-1][4]
                    logger.info(f"[LIVE MARKET] {asset} Price: ${current_price:.2f}")

            except Exception as e:
                logger.error(f"OHLCV Feed Error for {asset}/{tf}: {e}")
                await asyncio.sleep(5)

    # ------------------------------------------------------------------
    # Shock detection (Faz 5: real price deltas from buffer)
    # ------------------------------------------------------------------

    async def _microstructure_shock_detector(self):
        """
        Deep Microstructure Shock Detector.
        Triggered when BTC drops AND any active asset drops simultaneously
        with abnormal volume. Runs every 30s.
        """
        while self.running:
            await asyncio.sleep(30)

            btc_buf = self._get_buffer(MACRO_ANCHOR, TF_ENTRY)
            if len(btc_buf) < 3:
                continue

            btc_closes = [t["close"] for t in btc_buf]
            btc_ret = (btc_closes[-1] - btc_closes[-2]) / btc_closes[-2] if btc_closes[-2] else 0.0
            btc_shock = btc_ret < SHOCK_BTC_5M_DROP_PCT

            active_assets = await state_controller.get_flag("active_assets") or []

            asset_shock_count = 0
            asset_vol_spike_count = 0
            for asset in active_assets:
                if asset == MACRO_ANCHOR:
                    continue
                buf = self._get_buffer(asset, TF_ENTRY)
                if len(buf) < 3:
                    continue
                closes = [t["close"] for t in buf]
                volumes = [t["volume"] for t in buf]
                ret = (closes[-1] - closes[-2]) / closes[-2] if closes[-2] else 0.0
                if ret < SHOCK_SOL_5M_DROP_PCT:
                    asset_shock_count += 1
                vol_window = volumes[-20:] if len(volumes) >= 20 else volumes
                vol_mean = np.mean(vol_window) if vol_window else 1.0
                if volumes[-1] > (vol_mean * SHOCK_VOL_MULTIPLIER):
                    asset_vol_spike_count += 1

            shock_conditions_met = sum([
                btc_shock,
                asset_shock_count > 0,
                asset_vol_spike_count > 0,
            ])

            current_shock = await state_controller.get_flag("shock_mode_active")

            if shock_conditions_met >= 2:
                if not current_shock:
                    await state_controller.update_state("shock_mode_active", True, source="market_engine")
                    logger.critical(
                        f"MICROSTRUCTURE SHOCK! btc_ret={btc_ret:.3%} "
                        f"asset_shocks={asset_shock_count} vol_spikes={asset_vol_spike_count}"
                    )
            else:
                if current_shock:
                    await state_controller.update_state("shock_mode_active", False, source="market_engine")
                    logger.info("Shock conditions normalized. Panic mode lifted.")

    # ------------------------------------------------------------------
    # Regime classification (Faz 5: real ADX from buffer)
    # ------------------------------------------------------------------

    async def _regime_update_loop(self):
        """
        Periodic True Regime assessment.
        ADX is computed from real buffered candles of the macro anchor (BTC).
        """
        while self.running:
            await asyncio.sleep(60)

            anchor_buf = self._get_buffer(MACRO_ANCHOR, TF_SIGNAL)

            if len(anchor_buf) >= 30:
                try:
                    import pandas_ta as ta
                    df_buf = self.get_ohlcv_dataframe(MACRO_ANCHOR, TF_SIGNAL)
                    adx_df = ta.adx(df_buf["high"], df_buf["low"], df_buf["close"], length=14)
                    if adx_df is not None and not adx_df.empty:
                        adx_val = float(adx_df.iloc[-1]["ADX_14"])
                    else:
                        adx_val = 25.0
                    vol_pct = float(np.clip(np.random.normal(0.5, 0.15), 0.0, 1.0))
                    funding_mom = 0.0
                except Exception:
                    adx_val = 25.0
                    vol_pct = 0.5
                    funding_mom = 0.0
            else:
                adx_val = 25.0
                vol_pct = 0.5
                funding_mom = 0.0

            new_regime = self.regime_classifier.classify(adx_val, vol_pct, funding_mom)

            current_regime = await state_controller.get_flag("current_regime")
            if new_regime != current_regime:
                await state_controller.update_state("current_regime", new_regime, source="regime_classifier")

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def _warmup_buffer(self, asset: str, tf: str, limit: int = 500) -> None:
        """Pre-fills the OHLCV buffer with historical candles so downstream
        engines have enough data immediately on startup. Retries up to 3 times."""
        buf = self._get_buffer(asset, tf)
        for attempt in range(1, 4):
            try:
                await asyncio.sleep(attempt - 1)  # 0s, 1s, 2s backoff
                candles = await self.exchange.fetch_ohlcv(asset, tf, limit=limit)
                if not candles:
                    logger.warning(f"[WARMUP] {asset}/{tf}: empty response (attempt {attempt})")
                    continue
                for c in candles:
                    tick = {
                        "timestamp": datetime.utcfromtimestamp(c[0] / 1000).isoformat(),
                        "open":   c[1],
                        "high":   c[2],
                        "low":    c[3],
                        "close":  c[4],
                        "volume": c[5],
                        "asset":  asset,
                        "tf":     tf,
                        "oi_delta":     0.0,
                        "funding_rate": 0.0001,
                    }
                    buf.append(tick)
                    self.latest_data[f"{asset}_{tf}"] = tick
                logger.info(f"[WARMUP] {asset}/{tf}: {len(buf)} candles loaded.")
                return
            except Exception as e:
                logger.error(f"[WARMUP] {asset}/{tf} attempt {attempt}/3 failed: {e}")
        logger.critical(f"[WARMUP] {asset}/{tf}: all attempts failed. Buffer empty — signals delayed.")

    def _assets_to_track(self) -> list[str]:
        """Union of ACTIVE_ASSETS + MACRO_ANCHOR (so BTC context always loaded)."""
        from config import ACTIVE_ASSETS
        return list({MACRO_ANCHOR, *ACTIVE_ASSETS})

    async def run(self):
        self.running = True
        assets = self._assets_to_track()
        logger.info(
            f"Starting Layer 1 Market Engine with LIVE Binance Connection... "
            f"Tracking {assets}"
        )

        # Pre-fill buffers with historical data so signals can fire immediately
        # Run sequentially to avoid Binance rate-limit on concurrent requests
        for asset in assets:
            await self._warmup_buffer(asset, TF_SIGNAL)
            await self._warmup_buffer(asset, TF_ENTRY)

        tasks = [
            asyncio.create_task(self._microstructure_shock_detector()),
            asyncio.create_task(self._regime_update_loop()),
        ]
        for asset in assets:
            tasks.append(asyncio.create_task(self._live_ohlcv_feed(asset, TF_ENTRY, 5)))
            tasks.append(asyncio.create_task(self._live_ohlcv_feed(asset, TF_SIGNAL, 15)))

        await asyncio.gather(*tasks)

    async def ensure_asset_tracked(self, asset: str) -> None:
        """Warm up buffers and start live feeds for a newly-activated asset.

        Used when ACTIVE_ASSETS is mutated at runtime via the API/UI.
        Idempotent: skips if already tracked.
        """
        if any(k.startswith(f"{asset}_") for k in self.ohlcv_buffers):
            return
        await self._warmup_buffer(asset, TF_SIGNAL)
        await self._warmup_buffer(asset, TF_ENTRY)
        asyncio.create_task(self._live_ohlcv_feed(asset, TF_ENTRY, 5))
        asyncio.create_task(self._live_ohlcv_feed(asset, TF_SIGNAL, 15))
        logger.info(f"[MARKET] Started tracking new asset: {asset}")

    async def stop(self):
        self.running = False
        await self.exchange.close()

"""
AMPRADE — Multi-asset validation backtest

Runs the tuned ExhaustionStrategy (no MLGate) on every asset specified
on the command line (or a default basket) and prints a single comparison
table.

This is the cross-asset generalization check for Faz 2 multi-asset:
if the edge truly comes from microstructure (Z-score panic + RSI extremes)
and not from SOL-specific noise, the same params should produce a positive
expectancy on BTC, ETH, BNB, etc.

Usage:
    python backtest_multi_asset.py
    python backtest_multi_asset.py --assets SOL/USDT BTC/USDT ETH/USDT
    python backtest_multi_asset.py --candles 17500 --assets SOL/USDT BTC/USDT
"""

import argparse
import sys
from typing import Optional

import pandas as pd

from config import (
    MACRO_ANCHOR, TIMEFRAME, STARTING_BALANCE,
    FEE_ENTRY, FEE_EXIT, SLIPPAGE, PER_ASSET_PARAMS,
)
from data.price_loader import PriceLoader
from models.ml_gate import MLGate
from strategy.exhaustion_strategy import ExhaustionStrategy
from utils.features import FeatureEngineer
from backtest.portfolio import Portfolio
from backtest.engine import BacktestEngine
from backtest.metrics import calculate_metrics
from utils.logger import get_logger

logger = get_logger("backtest_multi_asset")

DEFAULT_ASSETS = ["SOL/USDT", "BTC/USDT", "ETH/USDT", "BNB/USDT"]


def _bt_one(asset: str, candles: int, btc_df: Optional[pd.DataFrame],
            loader: PriceLoader, engineer: FeatureEngineer) -> dict:
    """Run one full backtest for one asset and return its metrics dict."""
    df = loader.fetch_historical_data(symbol=asset, limit=candles, use_cache=True)
    if len(df) < 1000:
        logger.error(f"{asset}: only {len(df)} candles available — skipping.")
        return {}

    featured = engineer.apply_features(df)

    # If we're not backtesting the macro anchor itself, attach BTC context.
    if asset != MACRO_ANCHOR and btc_df is not None:
        btc_context = MLGate.compute_btc_context(btc_df, featured.index)
        featured = featured.join(btc_context)

    portfolio = Portfolio(
        initial_balance=STARTING_BALANCE,
        fee_entry=FEE_ENTRY,
        fee_exit=FEE_EXIT,
        slippage=SLIPPAGE,
    )
    # Use per-asset validated params when available; otherwise fall back to
    # SOL defaults (will likely hit kill-switch — that's the intended signal).
    strategy = ExhaustionStrategy(asset=asset) if asset in PER_ASSET_PARAMS else ExhaustionStrategy()
    engine = BacktestEngine(portfolio, strategy, ml_gate=None)
    engine.run(featured)
    metrics = calculate_metrics(portfolio.trades, portfolio.initial_balance, portfolio.balance)
    metrics["Final_Balance"] = portfolio.balance
    metrics["Asset"] = asset
    metrics["Bars"] = len(featured)

    logger.info(
        f"{asset}: trades={metrics.get('Total_Trades', 0)} "
        f"return={metrics.get('Total_Return_Pct', 0):.2f}% "
        f"PF={metrics.get('Profit_Factor', 0):.2f} "
        f"DD={metrics.get('Max_Drawdown_Pct', 0):.2f}%"
    )
    return metrics


def _print_table(rows: list[dict]) -> None:
    if not rows:
        print("\nNo results.")
        return

    headers = ["Asset", "Trades", "Return%", "Win%", "PF", "Sharpe", "DD%", "FinalBal"]
    bar = "=" * 78
    print(f"\n{bar}")
    print("  MULTI-ASSET VALIDATION (tuned ExhaustionStrategy, no MLGate)")
    print(bar)
    print(
        f"  {headers[0]:<12} {headers[1]:>7} {headers[2]:>9} {headers[3]:>7} "
        f"{headers[4]:>7} {headers[5]:>8} {headers[6]:>7} {headers[7]:>10}"
    )
    print(f"  {'-' * 76}")

    profitable = 0
    total_return = 0.0
    for r in rows:
        if not r:
            continue
        total_trades = r.get("Total_Trades", 0)
        ret_pct      = r.get("Total_Return_Pct", 0.0)
        wr           = r.get("Win_Rate", 0.0)
        pf           = r.get("Profit_Factor", 0.0)
        sharpe       = r.get("Sharpe_Ratio", 0.0)
        dd           = r.get("Max_Drawdown_Pct", 0.0)
        bal          = r.get("Final_Balance", 0.0)
        if ret_pct > 0:
            profitable += 1
        total_return += ret_pct

        print(
            f"  {r['Asset']:<12} {total_trades:>7} {ret_pct:>+8.2f}% {wr:>6.1f}% "
            f"{pf:>7.2f} {sharpe:>8.2f} {dd:>6.2f}% {bal:>10.2f}"
        )

    n = len([r for r in rows if r])
    print(f"  {'-' * 76}")
    print(
        f"  AGGREGATE: {profitable}/{n} profitable | "
        f"avg return={total_return / n:+.2f}% (equal-weight)" if n else ""
    )
    print(bar)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candles", type=int, default=17500,
                        help="15m candles per asset (~6 months at 17500)")
    parser.add_argument("--assets", nargs="+", default=DEFAULT_ASSETS,
                        help="Symbols to test (e.g. SOL/USDT BTC/USDT)")
    args = parser.parse_args()

    logger.info(f"Multi-asset backtest: {args.assets} | {args.candles} candles each")

    loader = PriceLoader()
    engineer = FeatureEngineer()

    # Pre-load BTC for macro context (used for non-BTC assets)
    btc_df = None
    try:
        btc_df = loader.fetch_historical_data(
            symbol=MACRO_ANCHOR, limit=args.candles, use_cache=True
        )
        logger.info(f"BTC macro context: {len(btc_df)} bars")
    except Exception as exc:
        logger.warning(f"Could not load BTC macro context: {exc}")

    rows: list[dict] = []
    for asset in args.assets:
        try:
            rows.append(_bt_one(asset, args.candles, btc_df, loader, engineer))
        except Exception as exc:
            logger.error(f"Backtest failed for {asset}: {exc}", exc_info=True)
            rows.append({})

    _print_table(rows)

    # Persist results
    df = pd.DataFrame([r for r in rows if r])
    if not df.empty:
        out = "multi_asset_results.csv"
        df.to_csv(out, index=False)
        logger.info(f"Saved per-asset metrics to {out}")


if __name__ == "__main__":
    sys.exit(main())

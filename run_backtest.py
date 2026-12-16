"""
AMPRADE — ML-Gated Exhaustion Backtest

HOW TO RUN:
    python run_backtest.py [--candles N]

What it does:
  1. Loads SOL/USDT 15m + BTC/USDT 15m price history
  2. Computes technical features + BTC macro context
  3. Runs Exhaustion-only baseline (full history)
  4. Trains MLGate on first 60% / tests on last 40% (walk-forward)
  5. Compares baseline vs ML-gated on the SAME test window

Note: This backtests the rule-based ExhaustionStrategy + MLGate path only.
The LSTM (lstm_news_model) signal path is backtested separately —
see backtest_lstm.py (TODO).
"""

import sys
import argparse
import pandas as pd

from config import (
    PRIMARY_ASSET, MACRO_ANCHOR, TIMEFRAME,
    STARTING_BALANCE, FEE_ENTRY, FEE_EXIT, SLIPPAGE,
    ML_GATE_ENABLED,
)
from data.price_loader import PriceLoader
from models.ml_gate import MLGate
from strategy.exhaustion_strategy import ExhaustionStrategy
from utils.features import FeatureEngineer
from backtest.portfolio import Portfolio
from backtest.engine import BacktestEngine
from backtest.metrics import calculate_metrics
from utils.logger import get_logger

logger = get_logger("run_backtest")


def _print_metrics(label: str, metrics: dict, final_balance: float) -> None:
    bar = "=" * 55
    print(f"\n{bar}")
    print(f"  {label}")
    print(bar)
    for k, v in metrics.items():
        if "Pct" in k or k == "Win_Rate":
            print(f"  {k:<20} {v:>10.2f}%")
        elif k == "Total_Trades":
            print(f"  {k:<20} {v:>10}")
        else:
            print(f"  {k:<20} {v:>10.4f}")
    print(f"  Final Balance:        ${final_balance:>10.2f}")
    print(bar)


def _print_trade_log(trades: list) -> None:
    if not trades:
        print("  (no trades)")
        return
    print(f"\n  Trade Log (showing last 20 of {len(trades)}):")
    print(f"  {'#':>4} {'Date':<12} {'Type':<6} {'Entry':>10} {'Exit':>10} "
          f"{'PnL':>10} {'Reason':<12} {'Balance':>10}")
    print(f"  {'-' * 86}")
    for i, t in enumerate(trades[-20:], start=len(trades) - 19):
        d = t["entry_time"].strftime("%Y-%m-%d") if hasattr(t["entry_time"], "strftime") else str(t["entry_time"])[:10]
        print(f"  {i:>4} {d:<12} {t['type']:<6} {t['entry_price']:>10.2f} "
              f"{t['exit_price']:>10.2f} {t['pnl']:>+10.2f} {t['reason']:<12} "
              f"{t['balance_after']:>10.2f}")


def _run_one(test_df: pd.DataFrame, strategy, ml_gate, label: str) -> tuple:
    portfolio = Portfolio(
        initial_balance=STARTING_BALANCE,
        fee_entry=FEE_ENTRY,
        fee_exit=FEE_EXIT,
        slippage=SLIPPAGE,
    )
    engine = BacktestEngine(portfolio, strategy, ml_gate=ml_gate)
    engine.run(test_df)
    metrics = calculate_metrics(portfolio.trades, portfolio.initial_balance, portfolio.balance)
    _print_metrics(label, metrics, portfolio.balance)
    _print_trade_log(portfolio.trades)
    return metrics, portfolio


def _print_comparison(no_gate: dict, with_gate: dict) -> None:
    bar = "=" * 65
    print(f"\n{bar}")
    print(f"  COMPARISON (Same Test Window)")
    print(bar)
    print(f"  {'Metric':<22} {'No Gate':>14} {'ML Gate':>14} {'Better':>10}")
    print(f"  {'-' * 65}")

    higher_is_better = {
        "Total_Return_Pct", "Win_Rate", "Profit_Factor",
        "Avg_Win", "Expectancy", "Sharpe_Ratio", "Total_Trades",
    }
    lower_is_better = {"Max_Drawdown_Pct", "Avg_Loss"}

    for k in no_gate:
        b, g = no_gate[k], with_gate[k]
        if k in higher_is_better:
            tag = "ML Gate" if g > b else "No Gate" if g < b else "tie"
        elif k in lower_is_better:
            tag = "ML Gate" if g < b else "No Gate" if g > b else "tie"
        else:
            tag = "tie"

        if k == "Total_Trades":
            print(f"  {k:<22} {b:>14} {g:>14} {tag:>10}")
        elif "Pct" in k or k == "Win_Rate":
            print(f"  {k:<22} {b:>13.2f}% {g:>13.2f}% {tag:>10}")
        else:
            print(f"  {k:<22} {b:>14.4f} {g:>14.4f} {tag:>10}")
    print(bar)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candles", type=int, default=10_000,
                        help="Number of 15m candles to backtest (default: 10000 ~ 104 days)")
    args = parser.parse_args()

    logger.info("Starting AMPRADE Exhaustion + MLGate Backtest")
    logger.info(f"Asset: {PRIMARY_ASSET}  Macro anchor: {MACRO_ANCHOR}  TF: {TIMEFRAME}")

    loader   = PriceLoader()
    engineer = FeatureEngineer()

    logger.info(f"Fetching {args.candles} candles for {PRIMARY_ASSET}...")
    df_sol = loader.fetch_historical_data(limit=args.candles, use_cache=True)

    logger.info(f"Fetching {args.candles} candles for {MACRO_ANCHOR}...")
    df_btc = loader.fetch_historical_data(
        symbol=MACRO_ANCHOR, limit=args.candles, use_cache=True
    )

    if len(df_sol) < 1000:
        logger.error(f"Not enough SOL data ({len(df_sol)} candles). Aborting.")
        sys.exit(1)

    logger.info(f"SOL: {len(df_sol)} candles  {df_sol.index[0]} to {df_sol.index[-1]}")
    logger.info(f"BTC: {len(df_btc)} candles  {df_btc.index[0]} to {df_btc.index[-1]}")

    logger.info("Computing technical features for SOL...")
    featured = engineer.apply_features(df_sol)
    logger.info(f"After feature engineering: {len(featured)} bars")

    logger.info("Computing BTC macro context...")
    btc_context = MLGate.compute_btc_context(df_btc, featured.index)
    featured = featured.join(btc_context)
    logger.info(f"Combined SOL features + BTC context: {len(featured)} bars")

    strategy = ExhaustionStrategy()

    # ----- Run 1: Exhaustion-only baseline (full history) -----
    logger.info("Running Exhaustion-only baseline on full dataset...")
    _run_one(featured, strategy, ml_gate=None,
             label="EXHAUSTION-ONLY (Baseline, Full History)")

    # ----- Run 2: Walk-forward MLGate -----
    if not ML_GATE_ENABLED:
        logger.info("ML_GATE_ENABLED=False — skipping ML Gate run.")
        return

    cutoff   = int(len(featured) * 0.60)
    train_df = featured.iloc[:cutoff]
    test_df  = featured.iloc[cutoff:]

    logger.info(f"Walk-forward split — train: {len(train_df)} bars, test: {len(test_df)} bars")
    logger.info("Training ML Gate on training window...")

    ml_gate = MLGate()
    ml_gate.train(train_df)

    if ml_gate.model is None:
        logger.warning("MLGate produced no model — falling back to baseline-only output.")
        return

    logger.info("Running Exhaustion + ML Gate on test window...")
    gated_metrics, _ = _run_one(
        test_df, strategy, ml_gate=ml_gate,
        label="EXHAUSTION + ML GATE (Walk-Forward Test)",
    )

    logger.info("Running Exhaustion-only on same test window for comparison...")
    baseline_metrics, _ = _run_one(
        test_df, strategy, ml_gate=None,
        label="EXHAUSTION-ONLY (Same Test Window)",
    )

    _print_comparison(baseline_metrics, gated_metrics)


if __name__ == "__main__":
    main()

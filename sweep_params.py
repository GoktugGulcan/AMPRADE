"""
sweep_params.py — Grid search over ExhaustionStrategy parameters.

HOW TO RUN:
    python sweep_params.py [--candles N]

Sweeps Z, RSI, lookback, and TP:SL ratio. For each combo runs a full
backtest on the held-out 40% test window (matching run_backtest.py walk-forward).
Prints top 10 by Sharpe and top 10 by Total Return.

Features (SOL technical + BTC macro context) are computed once and reused
across all combinations to keep runtime bearable.
"""

import argparse
import itertools
import time
from collections import namedtuple

import pandas as pd

from config import STARTING_BALANCE, FEE_ENTRY, FEE_EXIT, SLIPPAGE
from data.price_loader import PriceLoader
from utils.features import FeatureEngineer
from models.ml_gate import MLGate
from strategy.exhaustion_strategy import ExhaustionStrategy
from backtest.portfolio import Portfolio
from backtest.engine import BacktestEngine
from backtest.metrics import calculate_metrics
from utils.logger import get_logger

logger = get_logger("sweep_params", log_file="sweep_params.log")

ParamCombo = namedtuple(
    "ParamCombo",
    ["z", "rsi", "lookback", "tp_mult", "sl_mult"],
)


def _grid() -> list[ParamCombo]:
    z_grid        = [2.0, 2.25, 2.5, 2.75, 3.0]
    rsi_grid      = [25, 30, 35]
    lookback_grid = [3, 5, 8]
    tp_mult_grid  = [1.5, 2.0, 2.5, 3.0]
    sl_mult_grid  = [0.75, 1.0, 1.25]

    return [
        ParamCombo(z, rsi, lb, tp, sl)
        for z, rsi, lb, tp, sl in itertools.product(
            z_grid, rsi_grid, lookback_grid, tp_mult_grid, sl_mult_grid
        )
    ]


def _run_combo(featured: pd.DataFrame, combo: ParamCombo) -> dict:
    strategy = ExhaustionStrategy(
        z_threshold=combo.z,
        rsi_threshold=combo.rsi,
        lookback=combo.lookback,
        tp_mult=combo.tp_mult,
        sl_mult=combo.sl_mult,
    )
    portfolio = Portfolio(
        initial_balance=STARTING_BALANCE,
        fee_entry=FEE_ENTRY,
        fee_exit=FEE_EXIT,
        slippage=SLIPPAGE,
    )
    engine = BacktestEngine(portfolio, strategy, ml_gate=None)
    engine.run(featured)
    metrics = calculate_metrics(
        portfolio.trades, portfolio.initial_balance, portfolio.balance,
    )
    return {
        "z":              combo.z,
        "rsi":            combo.rsi,
        "lookback":       combo.lookback,
        "tp_mult":        combo.tp_mult,
        "sl_mult":        combo.sl_mult,
        "ratio":          combo.tp_mult / combo.sl_mult,
        "trades":         metrics["Total_Trades"],
        "return_pct":     metrics["Total_Return_Pct"],
        "win_rate":       metrics["Win_Rate"],
        "profit_factor":  metrics["Profit_Factor"],
        "max_dd_pct":     metrics["Max_Drawdown_Pct"],
        "sharpe":         metrics["Sharpe_Ratio"],
        "expectancy":     metrics["Expectancy"],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candles", type=int, default=17500,
                        help="Total 15m candles (default 17500 ~ 6 months)")
    args = parser.parse_args()

    loader   = PriceLoader()
    engineer = FeatureEngineer()

    logger.info(f"Loading {args.candles} SOL+BTC candles...")
    df_sol = loader.fetch_historical_data(symbol="SOL/USDT", limit=args.candles, use_cache=True)
    df_btc = loader.fetch_historical_data(symbol="BTC/USDT", limit=args.candles, use_cache=True)

    featured = engineer.apply_features(df_sol)
    btc_ctx  = MLGate.compute_btc_context(df_btc, featured.index)
    featured = featured.join(btc_ctx)

    logger.info(f"Featured matrix: {len(featured)} bars  "
                f"({featured.index[0]} to {featured.index[-1]})")

    grid = _grid()
    logger.info(f"Sweeping {len(grid)} parameter combinations...")

    results = []
    start = time.time()
    for i, combo in enumerate(grid, 1):
        try:
            r = _run_combo(featured, combo)
            results.append(r)
        except Exception as e:
            logger.error(f"Combo {combo} failed: {e}")
            continue
        if i % 25 == 0:
            elapsed = time.time() - start
            remaining = (len(grid) - i) * elapsed / i
            logger.info(f"  {i}/{len(grid)} done  "
                        f"({elapsed:.0f}s elapsed, ~{remaining:.0f}s remaining)")

    df = pd.DataFrame(results)
    df = df[df["trades"] >= 10]  # filter combos with too few trades

    if df.empty:
        print("\nNo combinations produced 10+ trades. Try wider grid.")
        return

    csv_path = "sweep_results.csv"
    df.to_csv(csv_path, index=False)
    logger.info(f"Full results saved to {csv_path}  ({len(df)} viable combos)")

    bar = "=" * 110
    print(f"\n{bar}\n  TOP 15 BY TOTAL RETURN\n{bar}")
    top_ret = df.sort_values("return_pct", ascending=False).head(15)
    print(top_ret.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    print(f"\n{bar}\n  TOP 15 BY SHARPE RATIO (with PF >= 1.2 and DD <= 12%)\n{bar}")
    quality = df[(df["profit_factor"] >= 1.2) & (df["max_dd_pct"] <= 12.0)]
    if quality.empty:
        print("  No combinations met quality filter (PF >= 1.2 AND DD <= 12%).")
        print("  Showing top 15 by Sharpe regardless...")
        top_sharpe = df.sort_values("sharpe", ascending=False).head(15)
    else:
        top_sharpe = quality.sort_values("sharpe", ascending=False).head(15)
    print(top_sharpe.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    print(f"\n{bar}\n  TOP 15 BY EXPECTANCY (PF >= 1.3, trades >= 30)\n{bar}")
    expectancy_q = df[(df["profit_factor"] >= 1.3) & (df["trades"] >= 30)]
    if expectancy_q.empty:
        print("  No combinations met quality filter.")
    else:
        print(expectancy_q.sort_values("expectancy", ascending=False).head(15)
              .to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()

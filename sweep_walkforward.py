"""
sweep_walkforward.py — Walk-forward parameter optimization (per asset).

HOW TO RUN:
    python sweep_walkforward.py [--candles N] [--asset SYMBOL]

Examples:
    python sweep_walkforward.py                           # SOL/USDT default
    python sweep_walkforward.py --asset BTC/USDT
    python sweep_walkforward.py --asset ETH/USDT --candles 17500

Splits the chosen asset's 6mo data 60/40:
  - In-sample (IS, first 60%):  sweep all combinations, measure performance.
  - Out-of-sample (OOS, last 40%): re-test the same combinations.
A combination is "robust" if it is profitable in BOTH windows.

Output CSVs are namespaced per asset:
    sweep_walkforward_<asset_safe>_is.csv
    sweep_walkforward_<asset_safe>_oos.csv
    sweep_walkforward_<asset_safe>_merged.csv

Why this matters: a single-pass sweep (sweep_params.py) finds the best
combination for the WHOLE history, but that's "winner's curse" — the best
of N random outcomes. Walk-forward proves the edge persists in unseen data.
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

logger = get_logger("sweep_walkforward", log_file="sweep_walkforward.log")

ParamCombo = namedtuple(
    "ParamCombo",
    ["z", "rsi", "lookback", "tp_mult", "sl_mult"],
)


def _grid() -> list[ParamCombo]:
    """Tightened grid focused on the winning region from sweep_params.py."""
    z_grid        = [2.75, 3.0, 3.25]
    rsi_grid      = [25, 28, 30]
    lookback_grid = [3, 5]
    tp_mult_grid  = [2.5, 3.0, 3.5]
    sl_mult_grid  = [0.5, 0.75, 1.0]

    return [
        ParamCombo(z, rsi, lb, tp, sl)
        for z, rsi, lb, tp, sl in itertools.product(
            z_grid, rsi_grid, lookback_grid, tp_mult_grid, sl_mult_grid
        )
    ]


def _backtest(featured: pd.DataFrame, combo: ParamCombo) -> dict:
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
    BacktestEngine(portfolio, strategy, ml_gate=None).run(featured)
    return calculate_metrics(
        portfolio.trades, portfolio.initial_balance, portfolio.balance,
    )


def _sweep_window(featured: pd.DataFrame, label: str, combos: list[ParamCombo]) -> pd.DataFrame:
    logger.info(f"[{label}] Running {len(combos)} combos on {len(featured)} bars...")
    rows = []
    start = time.time()
    for i, c in enumerate(combos, 1):
        try:
            m = _backtest(featured, c)
            rows.append({
                "z":             c.z,
                "rsi":           c.rsi,
                "lookback":      c.lookback,
                "tp_mult":       c.tp_mult,
                "sl_mult":       c.sl_mult,
                "ratio":         c.tp_mult / c.sl_mult,
                "trades":        m["Total_Trades"],
                "return_pct":    m["Total_Return_Pct"],
                "win_rate":      m["Win_Rate"],
                "profit_factor": m["Profit_Factor"],
                "max_dd_pct":    m["Max_Drawdown_Pct"],
                "sharpe":        m["Sharpe_Ratio"],
                "expectancy":    m["Expectancy"],
            })
        except Exception as e:
            logger.error(f"  combo {c} failed: {e}")
        if i % 25 == 0:
            elapsed = time.time() - start
            eta = (len(combos) - i) * elapsed / i
            logger.info(f"  [{label}] {i}/{len(combos)} done ({elapsed:.0f}s, ~{eta:.0f}s remaining)")
    return pd.DataFrame(rows)


def _print_top(label: str, df: pd.DataFrame, sort_by: str, n: int = 15) -> None:
    bar = "=" * 110
    print(f"\n{bar}\n  {label}\n{bar}")
    print(df.sort_values(sort_by, ascending=False).head(n).to_string(
        index=False, float_format=lambda x: f"{x:.3f}"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candles", type=int, default=17500)
    parser.add_argument("--asset", type=str, default="SOL/USDT",
                        help="Symbol to sweep (e.g. BTC/USDT, ETH/USDT). "
                             "Macro context is always BTC/USDT.")
    parser.add_argument("--split", type=float, default=0.60,
                        help="In-sample fraction (default 0.60)")
    args = parser.parse_args()

    loader = PriceLoader()
    fe     = FeatureEngineer()

    asset_safe = args.asset.replace("/", "_")
    logger.info(f"Loading {args.candles} candles for {args.asset} + BTC/USDT (macro context)...")
    df_target = loader.fetch_historical_data(
        symbol=args.asset, limit=args.candles, use_cache=True
    )
    df_btc = loader.fetch_historical_data(
        symbol="BTC/USDT", limit=args.candles, use_cache=True
    )

    if len(df_target) < 1000:
        logger.error(f"Not enough data for {args.asset} ({len(df_target)} candles). Aborting.")
        return

    featured = fe.apply_features(df_target)
    featured = featured.join(MLGate.compute_btc_context(df_btc, featured.index))

    cutoff       = int(len(featured) * args.split)
    in_sample    = featured.iloc[:cutoff]
    out_sample   = featured.iloc[cutoff:]

    logger.info(
        f"Featured matrix: {len(featured)} bars\n"
        f"  In-sample  ({args.split*100:.0f}%): {len(in_sample)} bars  "
        f"({in_sample.index[0]} to {in_sample.index[-1]})\n"
        f"  Out-of-sample ({(1-args.split)*100:.0f}%): {len(out_sample)} bars  "
        f"({out_sample.index[0]} to {out_sample.index[-1]})"
    )

    combos   = _grid()
    is_df    = _sweep_window(in_sample,  "IS",  combos)
    oos_df   = _sweep_window(out_sample, "OOS", combos)

    is_csv  = f"sweep_walkforward_{asset_safe}_is.csv"
    oos_csv = f"sweep_walkforward_{asset_safe}_oos.csv"
    is_df.to_csv(is_csv, index=False)
    oos_df.to_csv(oos_csv, index=False)
    logger.info(f"Saved {is_csv} and {oos_csv}")

    # Join on parameter columns
    keys = ["z", "rsi", "lookback", "tp_mult", "sl_mult"]
    merged = is_df.merge(oos_df, on=keys, suffixes=("_is", "_oos"))

    if merged.empty:
        print("\nNo overlapping combinations.")
        return

    merged["combined_return"] = merged["return_pct_is"] + merged["return_pct_oos"]
    merged["min_return"]      = merged[["return_pct_is", "return_pct_oos"]].min(axis=1)
    merged["min_pf"]          = merged[["profit_factor_is", "profit_factor_oos"]].min(axis=1)
    merged["max_dd"]          = merged[["max_dd_pct_is", "max_dd_pct_oos"]].max(axis=1)

    merged.to_csv(f"sweep_walkforward_{asset_safe}_merged.csv", index=False)

    # Robust = profitable IS AND profitable OOS AND PF >= 1.0 in both
    robust = merged[
        (merged["return_pct_is"]   >  0) &
        (merged["return_pct_oos"]  >  0) &
        (merged["profit_factor_is"]  >= 1.0) &
        (merged["profit_factor_oos"] >= 1.0) &
        (merged["trades_is"]  >= 5) &
        (merged["trades_oos"] >= 3)
    ]

    bar = "=" * 110

    if robust.empty:
        print(f"\n{bar}\n  NO ROBUST COMBINATIONS\n{bar}")
        print("No combo was profitable in BOTH in-sample AND out-of-sample windows.")
        print("This means the parameters are overfit. Strategy may not have a real edge.")
        print(f"\n{bar}\n  Top 10 by IS return (overfit warning):\n{bar}")
        print(merged.sort_values("return_pct_is", ascending=False)
              .head(10)[keys + ["return_pct_is", "return_pct_oos",
                                "profit_factor_is", "profit_factor_oos",
                                "max_dd_pct_is", "max_dd_pct_oos",
                                "trades_is", "trades_oos"]]
              .to_string(index=False, float_format=lambda x: f"{x:.3f}"))
        return

    print(f"\n{bar}\n  ROBUST COMBINATIONS  ({len(robust)} found)\n{bar}")
    print("Profitable in BOTH in-sample AND out-of-sample.")
    print(f"\n{bar}\n  TOP 10 BY MIN(IS, OOS) RETURN — most consistent\n{bar}")
    cols = keys + [
        "trades_is", "return_pct_is", "profit_factor_is", "max_dd_pct_is",
        "trades_oos", "return_pct_oos", "profit_factor_oos", "max_dd_pct_oos",
        "min_return", "combined_return",
    ]
    print(robust.sort_values("min_return", ascending=False).head(10)[cols]
          .to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    print(f"\n{bar}\n  TOP 10 BY COMBINED RETURN\n{bar}")
    print(robust.sort_values("combined_return", ascending=False).head(10)[cols]
          .to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()

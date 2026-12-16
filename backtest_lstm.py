"""
AMPRADE — NewsAugmentedLSTM Backtest

HOW TO RUN:
    python backtest_lstm.py [--candles N] [--threshold T]

What it does:
  1. Loads SOL/USDT 15m candles + technical features + sentiment features
  2. Loads the trained NewsAugmentedLSTM (saved_models/lstm_news.pth)
  3. Slices the held-out test window (last 12% — not seen during training)
  4. Walks forward bar-by-bar:
       - Build LSTM_LOOKBACK window
       - Predict [P_flat, P_long, P_short]
       - If max(P_long, P_short) >= threshold → simulate trade
  5. Reuses backtest.portfolio.Portfolio for sizing/SL/TP/funding accounting
  6. Reports metrics + comparison to ExhaustionStrategy on the same window

Note: The model was trained on the FIRST 88% of data via train_lstm_news.py.
This script tests on the LAST 12% — clean held-out evaluation.
"""

import sys
import argparse
import numpy as np
import pandas as pd

from config import (
    PRIMARY_ASSET, MACRO_ANCHOR, TIMEFRAME,
    STARTING_BALANCE, FEE_ENTRY, FEE_EXIT, SLIPPAGE,
    LSTM_LOOKBACK, LSTM_CONFIDENCE_THRESHOLD,
    MAX_HOLDING_CANDLES, TP_ATR_MULTIPLIER, SL_ATR_MULTIPLIER,
)
from data.price_loader import PriceLoader
from data.sentiment_store import SentimentStore
from utils.features import FeatureEngineer
from utils.sentiment_features import (
    SentimentFeatureBuilder,
    SENTIMENT_COLS as SENTIMENT_FEATURE_COLS,
)
from models.lstm_news_model import (
    NewsAugmentedLSTMModel,
    PRICE_FEATURE_COLS,
)
from models.ml_gate import MLGate
from strategy.exhaustion_strategy import ExhaustionStrategy
from backtest.portfolio import Portfolio
from backtest.metrics import calculate_metrics
from utils.logger import get_logger

logger = get_logger("backtest_lstm")


def _print_metrics(label: str, metrics: dict, final_balance: float) -> None:
    bar = "=" * 55
    print(f"\n{bar}\n  {label}\n{bar}")
    for k, v in metrics.items():
        if "Pct" in k or k == "Win_Rate":
            print(f"  {k:<22} {v:>10.2f}%")
        elif k == "Total_Trades":
            print(f"  {k:<22} {v:>10}")
        else:
            print(f"  {k:<22} {v:>10.4f}")
    print(f"  Final Balance:         ${final_balance:>10.2f}")
    print(bar)


def _print_trade_log(trades: list, n: int = 20) -> None:
    if not trades:
        print("  (no trades)")
        return
    print(f"\n  Trade Log (last {min(n, len(trades))} of {len(trades)}):")
    print(f"  {'#':>4} {'Date':<12} {'Type':<6} {'Entry':>10} {'Exit':>10} "
          f"{'PnL':>10} {'Reason':<12} {'Balance':>10}")
    print(f"  {'-' * 86}")
    for i, t in enumerate(trades[-n:], start=len(trades) - n + 1):
        d = t["entry_time"].strftime("%Y-%m-%d") if hasattr(t["entry_time"], "strftime") else str(t["entry_time"])[:10]
        print(f"  {i:>4} {d:<12} {t['type']:<6} {t['entry_price']:>10.2f} "
              f"{t['exit_price']:>10.2f} {t['pnl']:>+10.2f} {t['reason']:<12} "
              f"{t['balance_after']:>10.2f}")


def _print_comparison(lstm_metrics: dict, exh_metrics: dict) -> None:
    bar = "=" * 70
    print(f"\n{bar}\n  COMPARISON (Same Held-Out Window)\n{bar}")
    print(f"  {'Metric':<22} {'LSTM':>14} {'Exhaustion':>14} {'Better':>10}")
    print(f"  {'-' * 70}")

    higher_is_better = {
        "Total_Return_Pct", "Win_Rate", "Profit_Factor",
        "Avg_Win", "Expectancy", "Sharpe_Ratio", "Total_Trades",
    }
    lower_is_better = {"Max_Drawdown_Pct", "Avg_Loss"}

    for k in lstm_metrics:
        l, e = lstm_metrics[k], exh_metrics.get(k, 0)
        if k in higher_is_better:
            tag = "LSTM" if l > e else "Exhaust" if l < e else "tie"
        elif k in lower_is_better:
            tag = "LSTM" if l < e else "Exhaust" if l > e else "tie"
        else:
            tag = "tie"

        if k == "Total_Trades":
            print(f"  {k:<22} {l:>14} {e:>14} {tag:>10}")
        elif "Pct" in k or k == "Win_Rate":
            print(f"  {k:<22} {l:>13.2f}% {e:>13.2f}% {tag:>10}")
        else:
            print(f"  {k:<22} {l:>14.4f} {e:>14.4f} {tag:>10}")
    print(bar)


def _build_combined(df_sol_raw: pd.DataFrame) -> pd.DataFrame:
    """Apply features + load sentiment, return combined DataFrame indexed by timestamp."""
    fe = FeatureEngineer()
    df_feat = fe.apply_features(df_sol_raw)

    store   = SentimentStore()
    builder = SentimentFeatureBuilder(store)

    n_articles = store.article_count()
    n_scored   = store.scored_count()
    logger.info(f"Sentiment store: {n_articles} articles, {n_scored} scored")

    logger.info("Building per-bar sentiment features...")
    df_sent = builder.build_for_index(df_feat.index)

    df = pd.concat([df_feat, df_sent], axis=1)
    df.dropna(subset=PRICE_FEATURE_COLS, inplace=True)
    df[SENTIMENT_FEATURE_COLS] = df[SENTIMENT_FEATURE_COLS].fillna(0.0)
    return df


def _run_lstm_window(
    test_df: pd.DataFrame,
    model: NewsAugmentedLSTMModel,
    threshold: float,
) -> Portfolio:
    """Bar-by-bar LSTM inference. Opens trades when confidence >= threshold."""
    portfolio = Portfolio(
        initial_balance=STARTING_BALANCE,
        fee_entry=FEE_ENTRY,
        fee_exit=FEE_EXIT,
        slippage=SLIPPAGE,
    )

    n = len(test_df)
    if n < LSTM_LOOKBACK + MAX_HOLDING_CANDLES:
        logger.warning(f"Test window too small: {n} bars")
        return portfolio

    inferences = 0
    long_sigs  = 0
    short_sigs = 0

    for i in range(LSTM_LOOKBACK, n):
        idx = test_df.index[i]
        bar = test_df.iloc[i]

        # Position management first (matching backtest.engine logic)
        pos = portfolio.position
        if pos:
            portfolio.apply_funding_cost(candles_per_8h=32)
            portfolio.increment_holding()

            high, low = bar["high"], bar["low"]
            is_long = (pos["type"] == "long")
            exit_reason, exit_price = None, None

            if is_long:
                if low <= pos["sl"]:
                    exit_reason, exit_price = "SL_HIT", pos["sl"]
                elif high >= pos["tp"]:
                    exit_reason, exit_price = "TP_HIT", pos["tp"]
            else:
                if high >= pos["sl"]:
                    exit_reason, exit_price = "SL_HIT", pos["sl"]
                elif low <= pos["tp"]:
                    exit_reason, exit_price = "TP_HIT", pos["tp"]

            if not exit_reason and pos["holding_candles"] >= pos["max_holding"]:
                exit_reason, exit_price = "TIME_LIMIT", float(bar["close"])

            if exit_reason:
                portfolio.close_position(exit_price, idx, exit_reason)
            continue  # never enter on the same bar we just exited

        # No position → check LSTM signal
        window = test_df.iloc[i - LSTM_LOOKBACK: i]
        probs = model.predict(window)
        inferences += 1
        p_flat, p_long, p_short = probs

        best_dir  = "long" if p_long >= p_short else "short"
        best_prob = p_long if best_dir == "long" else p_short

        if best_prob < threshold:
            continue

        if best_dir == "long":
            long_sigs += 1
        else:
            short_sigs += 1

        price = float(bar["close"])
        atr   = float(bar["atr"])
        sl_d  = atr * SL_ATR_MULTIPLIER
        tp_d  = atr * TP_ATR_MULTIPLIER

        if best_dir == "long":
            sl, tp = price - sl_d, price + tp_d
        else:
            sl, tp = price + sl_d, price - tp_d

        risk_amount = portfolio.balance * 0.01  # base 1% risk
        portfolio.open_position(
            action=best_dir,
            price=price,
            risk_amount=risk_amount,
            sl=sl,
            tp=tp,
            max_holding=MAX_HOLDING_CANDLES,
            timestamp=idx,
            confidence=best_prob,
        )

    logger.info(
        f"LSTM backtest done. Inferences: {inferences} | "
        f"Long signals: {long_sigs} | Short signals: {short_sigs} | "
        f"Trades opened: {len(portfolio.trades)}"
    )
    return portfolio


def _run_exhaustion_window(test_df: pd.DataFrame) -> Portfolio:
    """Run ExhaustionStrategy on the same window for comparison."""
    from backtest.engine import BacktestEngine
    portfolio = Portfolio(
        initial_balance=STARTING_BALANCE,
        fee_entry=FEE_ENTRY,
        fee_exit=FEE_EXIT,
        slippage=SLIPPAGE,
    )
    BacktestEngine(portfolio, ExhaustionStrategy(), ml_gate=None).run(test_df)
    return portfolio


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candles", type=int, default=10_000,
                        help="Total 15m candles to load (default 10000 ~ 104 days)")
    parser.add_argument("--threshold", type=float, default=LSTM_CONFIDENCE_THRESHOLD,
                        help=f"LSTM confidence threshold (default {LSTM_CONFIDENCE_THRESHOLD})")
    args = parser.parse_args()

    logger.info("Starting NewsAugmentedLSTM Backtest")
    logger.info(f"Asset: {PRIMARY_ASSET}  TF: {TIMEFRAME}  Threshold: {args.threshold}")

    loader = PriceLoader()
    logger.info(f"Loading {args.candles} candles for {PRIMARY_ASSET}...")
    df_sol = loader.fetch_historical_data(limit=args.candles, use_cache=True)

    if len(df_sol) < 5000:
        logger.error(f"Not enough data ({len(df_sol)} candles).")
        sys.exit(1)

    logger.info("Building combined feature matrix...")
    combined = _build_combined(df_sol)
    logger.info(f"Combined matrix: {len(combined)} rows × {len(combined.columns)} cols")
    logger.info(f"Range: {combined.index[0]} to {combined.index[-1]}")

    # Load the trained model
    logger.info("Loading trained NewsAugmentedLSTM...")
    model = NewsAugmentedLSTMModel()
    try:
        model.load()
    except FileNotFoundError as e:
        logger.error(f"{e}\nRun: python train_lstm_news.py first.")
        sys.exit(1)

    # Slice held-out test window (last 12% — not seen during training)
    cutoff   = int(len(combined) * 0.88)
    test_df  = combined.iloc[cutoff:]
    logger.info(f"Held-out test window: {len(test_df)} bars  "
                f"({test_df.index[0]} to {test_df.index[-1]})")

    # Need BTC context for ExhaustionStrategy comparison? No — uses SOL only.
    logger.info("Running LSTM backtest...")
    lstm_portfolio = _run_lstm_window(test_df, model, args.threshold)
    lstm_metrics = calculate_metrics(
        lstm_portfolio.trades, lstm_portfolio.initial_balance, lstm_portfolio.balance
    )
    _print_metrics(
        f"NewsAugmentedLSTM (threshold={args.threshold})",
        lstm_metrics,
        lstm_portfolio.balance,
    )
    _print_trade_log(lstm_portfolio.trades)

    logger.info("Running ExhaustionStrategy on same window for comparison...")
    exh_portfolio = _run_exhaustion_window(test_df)
    exh_metrics = calculate_metrics(
        exh_portfolio.trades, exh_portfolio.initial_balance, exh_portfolio.balance
    )
    _print_metrics(
        "ExhaustionStrategy (same window, no MLGate)",
        exh_metrics,
        exh_portfolio.balance,
    )

    _print_comparison(lstm_metrics, exh_metrics)


if __name__ == "__main__":
    main()

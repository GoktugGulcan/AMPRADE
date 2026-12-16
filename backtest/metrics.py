import pandas as pd
import numpy as np
from typing import List, Dict

def calculate_metrics(trades: List[Dict], initial_balance: float, final_balance: float) -> Dict[str, float]:
    """Calculates summary performance metrics for a backtest run."""
    
    total_return_pct = ((final_balance / initial_balance) - 1.0) * 100.0
    
    if not trades:
        return {
            "Total_Return_Pct": total_return_pct,
            "Win_Rate": 0.0,
            "Profit_Factor": 0.0,
            "Avg_Win": 0.0,
            "Avg_Loss": 0.0,
            "Expectancy": 0.0,
            "Max_Drawdown_Pct": 0.0,
            "Sharpe_Ratio": 0.0,
            "Total_Trades": 0
        }
        
    df = pd.DataFrame(trades)
    
    wins = df[df['pnl'] > 0]
    losses = df[df['pnl'] <= 0]
    
    win_rate = len(wins) / len(df)
    loss_rate = 1.0 - win_rate
    
    gross_profit = wins['pnl'].sum() if not wins.empty else 0.0
    gross_loss = abs(losses['pnl'].sum()) if not losses.empty else 0.0
    
    profit_factor = (gross_profit / gross_loss) if gross_loss > 0 else float('inf')
    
    avg_win = wins['pnl'].mean() if not wins.empty else 0.0
    avg_loss = abs(losses['pnl'].mean()) if not losses.empty else 0.0
    
    expectancy = (win_rate * avg_win) - (loss_rate * avg_loss)
    
    # Calculate Max Drawdown
    if 'balance_after' in df.columns:
        equity_curve = pd.Series([initial_balance] + df['balance_after'].tolist())
        rolling_max = equity_curve.cummax()
        drawdown = equity_curve / rolling_max - 1.0
        max_drawdown = abs(drawdown.min()) * 100.0
    else:
        max_drawdown = 0.0
        
    # Approximate Sharpe Ratio assuming risk-free rate = 0
    # Annualization factor for typical high-frequency trades isn't specified, utilizing trade-level standard deviation
    returns = df['pnl'] / initial_balance
    strat_std = returns.std()
    sharpe = (returns.mean() / strat_std) * np.sqrt(252 * 24 * 4) if strat_std > 1e-6 else 0.0 # roughly assuming 15m intervals annualized
    
    return {
        "Total_Return_Pct": total_return_pct,
        "Win_Rate": win_rate * 100.0,
        "Profit_Factor": profit_factor,
        "Avg_Win": avg_win,
        "Avg_Loss": avg_loss,
        "Expectancy": expectancy,
        "Max_Drawdown_Pct": max_drawdown,
        "Sharpe_Ratio": sharpe,
        "Total_Trades": len(df)
    }

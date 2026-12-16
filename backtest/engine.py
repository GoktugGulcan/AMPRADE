import pandas as pd
from typing import Dict, Any

from config import RISK_PER_TRADE_PCT, ML_GATE_ENABLED
from backtest.portfolio import Portfolio
from utils.logger import get_logger

logger = get_logger(__name__)

class BacktestEngine:
    """
    Exhaustion-first backtest engine with ML gate and production features.
    
    Flow per candle:
      1. Apply funding cost if position is open
      2. If no position -> check ExhaustionStrategy signal
      3. If signal fires -> pass to ML Gate (if enabled)
      4. If gate approves -> open position with confidence-scaled sizing
      5. If position open -> check SL/TP/time_limit
      
    Features are pre-computed ONCE before the loop.
    """
    
    def __init__(self, portfolio: Portfolio, strategy, ml_gate=None,
                 sentiment_model=None, news_df: pd.DataFrame = None,
                 candles_per_8h: int = 32):
        self.portfolio = portfolio
        self.strategy = strategy
        self.ml_gate = ml_gate
        self.sentiment_model = sentiment_model
        self.news_df = news_df if news_df is not None else pd.DataFrame()
        self.gate_enabled = ML_GATE_ENABLED and ml_gate is not None and ml_gate.model is not None
        self.candles_per_8h = candles_per_8h  # 32 for 15m, 8 for 1h

    def run(self, df: pd.DataFrame) -> Portfolio:
        """
        Executes backtest over pre-featured historical price dataframe.
        df MUST already have FeatureEngineer features applied.
        """
        logger.info(f"Starting exhaustion backtest for {len(df)} candles...")
        
        gate_approvals = 0
        gate_rejections = 0
        signals_fired = 0
        
        for i in range(len(df)):
            current_idx = df.index[i]
            current_bar = df.iloc[i]
            
            pos = self.portfolio.position
            
            if not pos:
                # === SIGNAL CHECK ===
                available_slice = df.iloc[:i+1]
                signal = self.strategy.generate_signal(available_slice)
                
                if signal['action'] in ['long', 'short']:
                    signals_fired += 1
                    
                    # === ML GATE CHECK ===
                    take_trade = True
                    confidence = 1.0
                    
                    if self.gate_enabled:
                        gate_prob = self.ml_gate.predict(current_bar, signal['action'])
                        take_trade = self.ml_gate.approve(current_bar, signal['action'])
                        confidence = gate_prob  # Use TP probability as confidence
                        
                        if take_trade:
                            gate_approvals += 1
                        else:
                            gate_rejections += 1
                    
                    if take_trade:
                        risk_amount = self.portfolio.balance * RISK_PER_TRADE_PCT
                        self.portfolio.open_position(
                            action=signal['action'],
                            price=current_bar['close'],
                            risk_amount=risk_amount,
                            sl=signal['sl'],
                            tp=signal['tp'],
                            max_holding=signal['max_holding'],
                            timestamp=current_idx,
                            confidence=confidence
                        )
            else:
                # === FUNDING COST ===
                self.portfolio.apply_funding_cost(self.candles_per_8h)
                
                # === POSITION MANAGEMENT ===
                self.portfolio.increment_holding()
                is_long = (pos['type'] == 'long')
                high = current_bar['high']
                low = current_bar['low']
                
                exit_reason = None
                exit_price = None
                
                if is_long:
                    if low <= pos['sl']:
                        exit_reason = "SL_HIT"
                        exit_price = pos['sl']
                    elif high >= pos['tp']:
                        exit_reason = "TP_HIT"
                        exit_price = pos['tp']
                else:
                    if high >= pos['sl']:
                        exit_reason = "SL_HIT"
                        exit_price = pos['sl']
                    elif low <= pos['tp']:
                        exit_reason = "TP_HIT"
                        exit_price = pos['tp']
                        
                if not exit_reason and pos['holding_candles'] >= pos['max_holding']:
                    exit_reason = "TIME_LIMIT"
                    exit_price = current_bar['close']
                    
                if exit_reason:
                    self.portfolio.close_position(exit_price, current_idx, exit_reason)
                    
        logger.info(f"Backtest complete. Signals: {signals_fired}")
        if self.gate_enabled:
            logger.info(f"ML Gate: {gate_approvals} approved, {gate_rejections} rejected")
            
        return self.portfolio

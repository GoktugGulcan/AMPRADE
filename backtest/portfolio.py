from typing import Dict, Any, List
from config import MAX_LEVERAGE, MAX_CONCURRENT_POSITIONS, KILL_SWITCH_DD_PCT, FUNDING_RATE_PER_8H
from utils.logger import get_logger

logger = get_logger(__name__)

class Portfolio:
    def __init__(self, initial_balance: float = 1000.0, 
                 fee_entry: float = 0.001, fee_exit: float = 0.001, 
                 slippage: float = 0.0005):
                 
        self.initial_balance = initial_balance
        self.balance = initial_balance
        self.peak_balance = initial_balance
        self.fee_entry = fee_entry
        self.fee_exit = fee_exit
        self.slippage = slippage
        
        self.position = None
        self.trades = []
        self.kill_switch_triggered = False
        
    def _check_kill_switch(self) -> bool:
        if self.peak_balance <= 0:
            return True
        dd = (self.peak_balance - self.balance) / self.peak_balance
        if dd >= KILL_SWITCH_DD_PCT:
            if not self.kill_switch_triggered:
                logger.warning(f"KILL SWITCH: DD {dd:.1%} >= {KILL_SWITCH_DD_PCT:.0%}. No new trades.")
                self.kill_switch_triggered = True
            return True
        return False
        
    def open_position(self, action: str, price: float, risk_amount: float, 
                      sl: float, tp: float, max_holding: int, timestamp,
                      confidence: float = 1.0):
        if self._check_kill_switch():
            return False

        if self.position is not None:
            return False

        confidence = max(0.2, min(confidence, 1.0))  # clamp to 0.2-1.0
        scaled_risk = risk_amount * confidence
        amount_to_risk = min(scaled_risk, self.balance)
        
        # size comes from the distance to SL
        dist = abs(price - sl)
        if dist <= 0:
            return False
            
        ideal_size = amount_to_risk / dist

        max_position_value = self.balance * MAX_LEVERAGE

        entry_price = price * (1 + self.slippage) if action == 'long' else price * (1 - self.slippage)

        size = min(ideal_size, max_position_value / entry_price)

        if size * entry_price < 10.0:
            return False

        position_value = size * entry_price
        fee = position_value * self.fee_entry
        self.balance -= fee
        
        self.position = {
            "type": action,
            "entry_price": entry_price,
            "size": size,
            "sl": sl,
            "tp": tp,
            "entry_time": timestamp,
            "holding_candles": 0,
            "max_holding": max_holding,
            "confidence": confidence,
            "funding_paid": 0.0
        }
        
        return True
        
    def close_position(self, exit_price: float, timestamp, reason: str):
        if not self.position:
            return

        actual_exit = exit_price * (1 - self.slippage) if self.position['type'] == 'long' else exit_price * (1 + self.slippage)

        position_value = self.position['size'] * actual_exit
        fee = position_value * self.fee_exit
        self.balance -= fee

        if self.position['type'] == 'long':
            pnl = (actual_exit - self.position['entry_price']) * self.position['size']
        else:
            pnl = (self.position['entry_price'] - actual_exit) * self.position['size']

        pnl -= self.position['funding_paid']
        
        self.balance += pnl
        self.peak_balance = max(self.peak_balance, self.balance)

        self.trades.append({
            "type": self.position['type'],
            "entry_time": self.position['entry_time'],
            "exit_time": timestamp,
            "entry_price": self.position['entry_price'],
            "exit_price": actual_exit,
            "pnl": pnl,
            "reason": reason,
            "balance_after": self.balance,
            "confidence": self.position['confidence'],
            "funding_paid": self.position['funding_paid']
        })
        
        self.position = None
        
    # called once per candle while a position is open
    def apply_funding_cost(self, candles_per_8h: int = 32):
        if self.position:
            position_value = self.position['size'] * self.position['entry_price']
            funding_per_candle = position_value * FUNDING_RATE_PER_8H / candles_per_8h
            self.position['funding_paid'] += funding_per_candle
        
    def increment_holding(self):
        if self.position:
            self.position['holding_candles'] += 1

from abc import ABC, abstractmethod
from typing import Dict, Any

class BaseStrategy(ABC):
    """Abstract Base Class for trading strategies."""
    
    @abstractmethod
    def generate_signal(self, *args, **kwargs) -> Dict[str, Any]:
        """
        Must return a strictly formatted dictionary:
        {
            "action": "long" | "short" | "flat",
            "confidence": float,
            "tp": float,    # Take Profit price level
            "sl": float,    # Stop Loss price level
            "max_holding": int
        }
        """
        pass

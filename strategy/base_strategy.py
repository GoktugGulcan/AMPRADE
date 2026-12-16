from abc import ABC, abstractmethod
from typing import Dict, Any

class BaseStrategy(ABC):
    # returns a dict with action, confidence, tp, sl, max_holding
    @abstractmethod
    def generate_signal(self, *args, **kwargs) -> Dict[str, Any]:
        pass

from abc import ABC, abstractmethod

class BaseModel(ABC):
    """Abstract Base Class for all AMPRADE models."""
    
    @abstractmethod
    def train(self, data, *args, **kwargs):
        """Train or fit the model if applicable."""
        pass
        
    @abstractmethod
    def predict(self, input_data, *args, **kwargs):
        """Perform a prediction given new data."""
        pass

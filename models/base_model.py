from abc import ABC, abstractmethod

class BaseModel(ABC):
    @abstractmethod
    def train(self, data, *args, **kwargs):
        pass
        
    @abstractmethod
    def predict(self, input_data, *args, **kwargs):
        pass

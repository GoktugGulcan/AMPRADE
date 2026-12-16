import os
import joblib
from sklearn.preprocessing import MinMaxScaler
import numpy as np

class FeatureScaler:
    """Wrapper around MinMaxScaler for consistent usage."""
    
    def __init__(self, feature_range=(0, 1)):
        self.scaler = MinMaxScaler(feature_range=feature_range)
        self.is_fitted = False
        
    def fit(self, data: np.ndarray):
        self.scaler.fit(data)
        self.is_fitted = True
        
    def transform(self, data: np.ndarray) -> np.ndarray:
        if not self.is_fitted:
            raise ValueError("Scaler must be fitted before transform")
        return self.scaler.transform(data)
        
    def fit_transform(self, data: np.ndarray) -> np.ndarray:
        self.is_fitted = True
        return self.scaler.fit_transform(data)
        
    def save(self, filepath: str):
        joblib.dump(self.scaler, filepath)
        
    def load(self, filepath: str):
        if os.path.exists(filepath):
            self.scaler = joblib.load(filepath)
            self.is_fitted = True
        else:
            raise FileNotFoundError(f"Scaler file not found at {filepath}")

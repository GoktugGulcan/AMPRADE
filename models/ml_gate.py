import os
import numpy as np
import pandas as pd
import xgboost as xgb
from typing import Dict, Any

from models.base_model import BaseModel
from config import (
    MODEL_SEED, MODEL_DIR, ML_BASE_REJECT_THRESHOLD,
    Z_THRESHOLD, RSI_THRESHOLD, SL_ATR_MULTIPLIER, TP_ATR_MULTIPLIER,
    MAX_HOLDING_CANDLES, SMA200Z_THRESHOLD, ADX_MAX
)
from utils.logger import get_logger

logger = get_logger(__name__)

class MLGate(BaseModel):
    """
    ML Gate: Binary classifier predicting whether an exhaustion signal
    will hit TP (1) or not (0 = SL/time_limit).
    
    Never generates signals. Only approves or rejects existing exhaustion signals.
    
    Features include asset-specific contextual features + BTC macro context.
    """
    
    # Asset-specific features at signal bar
    FEATURE_COLS = [
        'close', 'volume', 'atr', 'rsi', 'adx',
        'dist_sma_200_z', 'sma_50_slope', 'close_z_score',
        'atr_percentile', 'bb_width_percentile', 'bb_width_pct_slope',
        'ret_5_z', 'ret_20_z', 'acceleration',
        'body_ratio', 'upper_wick_ratio', 'lower_wick_ratio',
        'dist_vwap', 'vol_z_score', 'rsi_1h', 'sma_50_1h_slope'
    ]
    
    # BTC macro context features
    BTC_CONTEXT_COLS = [
        'btc_sma200_dist',    # BTC distance to SMA200 (z-score)
        'btc_4h_slope',       # BTC 4H trend slope
        'btc_momentum'        # BTC short-term return z-score
    ]
    
    def __init__(self, reject_threshold: float = ML_BASE_REJECT_THRESHOLD):
        self.model = None
        self.reject_threshold = reject_threshold
        self._all_feature_names = self.FEATURE_COLS + self.BTC_CONTEXT_COLS + ['is_long']
        
    @staticmethod
    def compute_btc_context(btc_df: pd.DataFrame, target_index: pd.DatetimeIndex) -> pd.DataFrame:
        """
        Computes BTC macro context features and aligns to target asset's timestamps.
        
        btc_df: Raw BTC OHLCV dataframe (15m).
        target_index: DatetimeIndex of the target asset to align to.
        
        Returns: DataFrame with BTC context columns aligned to target_index.
        """
        if btc_df is None or btc_df.empty:
            # Return zeros if no BTC data
            return pd.DataFrame({
                'btc_sma200_dist': 0.0,
                'btc_4h_slope': 0.0,
                'btc_momentum': 0.0
            }, index=target_index)
        
        # BTC SMA200 distance (z-score)
        btc_sma200 = btc_df['close'].rolling(200).mean()
        btc_sma200_std = btc_df['close'].rolling(200).std()
        btc_sma200_dist = (btc_df['close'] - btc_sma200) / btc_sma200_std.replace(0, 1)
        
        # BTC 4H trend slope: use 16-bar (=4h on 15m) regression slope
        btc_4h_slope = btc_df['close'].rolling(16).apply(
            lambda x: np.polyfit(range(len(x)), x, 1)[0] / x.mean() if len(x) == 16 else 0,
            raw=True
        )
        
        # BTC short-term momentum: 20-bar return z-scored
        btc_ret20 = btc_df['close'].pct_change(20)
        btc_ret20_mean = btc_ret20.rolling(100).mean()
        btc_ret20_std = btc_ret20.rolling(100).std().replace(0, 1)
        btc_momentum = (btc_ret20 - btc_ret20_mean) / btc_ret20_std
        
        btc_context = pd.DataFrame({
            'btc_sma200_dist': btc_sma200_dist,
            'btc_4h_slope': btc_4h_slope,
            'btc_momentum': btc_momentum
        }, index=btc_df.index)
        
        # Align to target asset timestamps via forward-fill
        btc_context = btc_context.reindex(target_index, method='ffill').fillna(0)
        return btc_context
        
    def _detect_signals(self, df: pd.DataFrame, lookback: int = None):
        from config import EXHAUSTION_LOOKBACK
        if lookback is None:
            lookback = EXHAUSTION_LOOKBACK
        """Vectorized 2-stage signal detection matching ExhaustionStrategy."""
        z_min   = df['close_z_score'].rolling(lookback).min()
        z_max   = df['close_z_score'].rolling(lookback).max()
        rsi_min = df['rsi'].rolling(lookback).min()
        rsi_max = df['rsi'].rolling(lookback).max()

        regime = (
            (df['dist_sma_200_z'].abs() > SMA200Z_THRESHOLD) &
            (df['adx'] < ADX_MAX) &
            (df['atr_percentile'] > 0.50)
        )

        long_signals = (
            (z_min < -Z_THRESHOLD) &
            (rsi_min < RSI_THRESHOLD) &
            (df['acceleration'] > 0) &
            regime
        )
        short_signals = (
            (z_max > Z_THRESHOLD) &
            (rsi_max > (100 - RSI_THRESHOLD)) &
            (df['acceleration'] < 0) &
            regime
        )
        return long_signals.fillna(False), short_signals.fillna(False)
    
    def _extract_features(self, bar, df, action: str):
        """Extract feature vector for a single signal bar."""
        feature_values = []
        for col in self.FEATURE_COLS:
            feature_values.append(bar.get(col, 0.0) if col in df.columns else 0.0)
        for col in self.BTC_CONTEXT_COLS:
            feature_values.append(bar.get(col, 0.0) if col in df.columns else 0.0)
        feature_values.append(1.0 if action == 'long' else 0.0)
        return feature_values
    
    def _build_training_data(self, df: pd.DataFrame):
        """
        Builds (X, y) from historical featured data using Triple Barrier labeling.
        df should contain both asset features AND BTC context columns.
        """
        long_signals, short_signals = self._detect_signals(df)
        signal_indices = df.index[long_signals | short_signals]
        
        X_rows = []
        y_labels = []
        
        for idx in signal_indices:
            i = df.index.get_loc(idx)
            if i >= len(df) - MAX_HOLDING_CANDLES:
                continue
                
            bar = df.iloc[i]
            action = "long" if long_signals.loc[idx] else "short"
            entry_price = bar['close']
            current_atr = bar['atr']
            
            sl_dist = current_atr * SL_ATR_MULTIPLIER
            tp_dist = current_atr * TP_ATR_MULTIPLIER
            
            if action == 'long':
                sl_price = entry_price - sl_dist
                tp_price = entry_price + tp_dist
            else:
                sl_price = entry_price + sl_dist
                tp_price = entry_price - tp_dist
            
            # Triple barrier outcome
            outcome = 0
            future = df.iloc[i+1 : i+1+MAX_HOLDING_CANDLES]
            for _, fbar in future.iterrows():
                if action == 'long':
                    if fbar['high'] >= tp_price:
                        outcome = 1; break
                    if fbar['low'] <= sl_price:
                        break
                else:
                    if fbar['low'] <= tp_price:
                        outcome = 1; break
                    if fbar['high'] >= sl_price:
                        break
            
            X_rows.append(self._extract_features(bar, df, action))
            y_labels.append(outcome)
        
        return np.array(X_rows) if X_rows else np.array([]).reshape(0, len(self._all_feature_names)), np.array(y_labels), self._all_feature_names
    
    def train(self, df: pd.DataFrame, **kwargs):
        """Train the gate on featured historical data."""
        np.random.seed(MODEL_SEED)
        
        X, y, feature_names = self._build_training_data(df)
        
        if len(X) == 0:
            logger.warning("No training signals found! Gate will pass all trades.")
            self.model = None
            return
        
        wins = int(y.sum())
        losses = len(y) - wins
        logger.info(f"ML Gate Training Data: {len(y)} signals -> {wins} TP, {losses} SL/TL")
        
        # Need at least 2 samples of each class
        if wins < 2 or losses < 2:
            logger.warning(f"Insufficient class diversity ({wins} TP, {losses} SL/TL). Gate will pass all trades.")
            self.model = None
            return
        
        from sklearn.utils.class_weight import compute_sample_weight
        sample_weights = compute_sample_weight('balanced', y)
        
        self.model = xgb.XGBClassifier(
            objective='binary:logistic',
            eval_metric='logloss',
            learning_rate=0.05,
            n_estimators=min(100, max(20, len(X) * 5)),
            max_depth=2,
            subsample=0.8,
            colsample_bytree=0.7,
            random_state=MODEL_SEED,
            n_jobs=-1
        )
        
        self.model.fit(X, y, sample_weight=sample_weights)
        self.save()
        logger.info("ML Gate training completed.")
        
    def predict(self, bar_features, action: str) -> float:
        """
        Returns probability of TP hit for a given signal bar.
        If model is not trained/loaded, always approves (returns 1.0).
        """
        if self.model is None:
            return 1.0
        
        feature_values = []
        for col in self.FEATURE_COLS:
            feature_values.append(bar_features.get(col, 0.0) if hasattr(bar_features, 'get') else 0.0)
        for col in self.BTC_CONTEXT_COLS:
            feature_values.append(bar_features.get(col, 0.0) if hasattr(bar_features, 'get') else 0.0)
        feature_values.append(1.0 if action == 'long' else 0.0)
        
        X = np.array([feature_values])
        prob = self.model.predict_proba(X)[0][1]
        return prob
    
    def approve(self, bar_features, action: str) -> bool:
        """Should we take this trade? True if predicted TP probability >= threshold."""
        if self.model is None:
            return True  # Passthrough when not trained
        prob = self.predict(bar_features, action)
        return prob >= self.reject_threshold
        
    def save(self):
        os.makedirs(MODEL_DIR, exist_ok=True)
        self.model.save_model(os.path.join(MODEL_DIR, "ml_gate.json"))
        
    def load(self):
        self.model = xgb.XGBClassifier()
        model_path = os.path.join(MODEL_DIR, "ml_gate.json")
        if os.path.exists(model_path):
            self.model.load_model(model_path)
        else:
            raise FileNotFoundError("ML Gate model not found.")

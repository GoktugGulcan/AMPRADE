"""
NewsAugmentedLSTM — Bidirectional LSTM with self-attention for combined
price + sentiment feature sequences.

Architecture
------------
Input  : (batch, lookback=60, input_size=12)
         [price × 8] + [sentiment × 4] per timestep

Layer 1: BiLSTM(hidden=128, layers=2, dropout=0.3)
         → (batch, lookback, 256)  [128 × 2 directions]

Layer 2: Self-attention over the sequence
         → (batch, 256) weighted context vector

Layer 3: Classifier head
         Linear(256→64) → ReLU → Dropout(0.2) → Linear(64→3)

Output : (batch, 3)  softmax probabilities [P_flat, P_long, P_short]

Label convention (Triple Barrier)
----------------------------------
  0 = Flat    (neither TP nor SL hit within max_holding candles)
  1 = Long TP (price reached +2×ATR before -1×ATR)
  2 = Short TP (price reached -2×ATR before +1×ATR)

Scalers
-------
- Price features:     RobustScaler (robust to ATR outliers during shocks)
- Sentiment features: tanh normalisation via stored mean/std
  (sentiment is bounded but can drift; tanh squashes extremes)

Both scalers are fitted on training data only and saved alongside the
model weights so inference uses the same statistics.
"""

import os
from typing import Tuple, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import RobustScaler
import joblib

from config import (
    LSTM_LOOKBACK, LSTM_HIDDEN_SIZE, LSTM_NUM_LAYERS, LSTM_DROPOUT,
    LSTM_PRICE_FEATURES, LSTM_SENTIMENT_FEATURES, LSTM_INPUT_SIZE,
    MODEL_SEED, MODEL_DIR,
    MAX_HOLDING_CANDLES, TP_ATR_MULTIPLIER, SL_ATR_MULTIPLIER,
)
from utils.logger import get_logger

logger = get_logger("lstm_news_model")

# -----------------------------------------------------------------------
# Price feature columns (subset of FeatureEngineer output chosen for LSTM)
# -----------------------------------------------------------------------
PRICE_FEATURE_COLS = [
    "close",
    "volume",
    "atr",
    "rsi",
    "adx",
    "close_z_score",
    "bb_width_pct_slope",
    "atr_percentile",
]

SENTIMENT_FEATURE_COLS = [
    "agg_nis",
    "velocity",
    "momentum",
    "polarity_ratio",
]

ALL_FEATURE_COLS = PRICE_FEATURE_COLS + SENTIMENT_FEATURE_COLS  # 12 total


# -----------------------------------------------------------------------
# Self-attention module
# -----------------------------------------------------------------------

class _SelfAttention(nn.Module):
    """
    Additive (Bahdanau-style) self-attention over a sequence.
    Returns a single context vector by weighting each timestep.
    """

    def __init__(self, hidden_dim: int):
        super().__init__()
        self.score = nn.Linear(hidden_dim, 1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len, hidden_dim)
        weights = torch.softmax(self.score(x), dim=1)   # (batch, seq_len, 1)
        context = (weights * x).sum(dim=1)               # (batch, hidden_dim)
        return context


# -----------------------------------------------------------------------
# Core PyTorch module
# -----------------------------------------------------------------------

class _NewsAugmentedLSTMModule(nn.Module):

    def __init__(
        self,
        input_size:  int = LSTM_INPUT_SIZE,
        hidden_size: int = LSTM_HIDDEN_SIZE,
        num_layers:  int = LSTM_NUM_LAYERS,
        dropout:     float = LSTM_DROPOUT,
    ):
        super().__init__()

        self.lstm = nn.LSTM(
            input_size,
            hidden_size,
            num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=True,
        )

        self.attention = _SelfAttention(hidden_size * 2)   # *2 for bidirectional

        self.classifier = nn.Sequential(
            nn.Linear(hidden_size * 2, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 3),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len, input_size)
        lstm_out, _ = self.lstm(x)           # (batch, seq_len, hidden*2)
        context     = self.attention(lstm_out)  # (batch, hidden*2)
        logits      = self.classifier(context)  # (batch, 3)
        return logits


# -----------------------------------------------------------------------
# High-level wrapper with train / predict / save / load
# -----------------------------------------------------------------------

class NewsAugmentedLSTMModel:
    """
    Wraps _NewsAugmentedLSTMModule with data preparation, training,
    serialisation, and inference logic.

    Expected input to train():
      df — DataFrame with ALL_FEATURE_COLS present (price + sentiment).
           Produced by CombinedFeatureMatrix in the training script.

    Expected input to predict():
      recent_df — last LSTM_LOOKBACK rows with ALL_FEATURE_COLS.
      Returns [prob_flat, prob_long, prob_short].
    """

    def __init__(self):
        self.lookback  = LSTM_LOOKBACK
        self.device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model: Optional[_NewsAugmentedLSTMModule] = None

        # Separate scalers for price and sentiment features
        self._price_scaler    = RobustScaler()
        self._sentiment_mean  = np.zeros(LSTM_SENTIMENT_FEATURES)
        self._sentiment_std   = np.ones(LSTM_SENTIMENT_FEATURES)
        self._scalers_fitted  = False

    # ------------------------------------------------------------------
    # Feature preparation
    # ------------------------------------------------------------------

    def _validate_columns(self, df: pd.DataFrame) -> None:
        missing = [c for c in ALL_FEATURE_COLS if c not in df.columns]
        if missing:
            raise ValueError(
                f"DataFrame is missing required columns: {missing}. "
                f"Run SentimentFeatureBuilder.build_for_index() first."
            )

    def _scale_features(self, df: pd.DataFrame, fit: bool = False) -> np.ndarray:
        """
        Returns scaled array of shape (N, 12).
        Price features: RobustScaler.
        Sentiment features: (x - mean) / std  clamped via tanh.
        """
        price_arr = df[PRICE_FEATURE_COLS].values.astype(np.float32)
        sent_arr  = df[SENTIMENT_FEATURE_COLS].values.astype(np.float32)

        if fit:
            price_scaled = self._price_scaler.fit_transform(price_arr)
            self._sentiment_mean = sent_arr.mean(axis=0)
            self._sentiment_std  = sent_arr.std(axis=0) + 1e-8
            self._scalers_fitted = True
        else:
            price_scaled = self._price_scaler.transform(price_arr)

        sent_scaled = np.tanh(
            (sent_arr - self._sentiment_mean) / self._sentiment_std
        )

        return np.concatenate([price_scaled, sent_scaled], axis=1)

    # ------------------------------------------------------------------
    # Triple Barrier labelling
    # ------------------------------------------------------------------

    def _create_sequences(
        self,
        scaled: np.ndarray,
        df: pd.DataFrame,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Builds (X, y) arrays using Triple Barrier Method.
        X shape: (N_signals, lookback, 12)
        y shape: (N_signals,)  labels: 0=Flat, 1=Long, 2=Short
        """
        closes = df["close"].values
        highs  = df["high"].values
        lows   = df["low"].values
        atrs   = df["atr"].values

        stop = len(scaled) - self.lookback - MAX_HOLDING_CANDLES
        if stop <= 0:
            return np.empty((0, self.lookback, LSTM_INPUT_SIZE)), np.empty(0)

        X, y = [], []

        for i in range(stop):
            entry_idx  = i + self.lookback - 1
            entry_price = closes[entry_idx]
            atr         = atrs[entry_idx]

            tp_dist = atr * TP_ATR_MULTIPLIER
            sl_dist = atr * SL_ATR_MULTIPLIER

            long_tp = entry_price + tp_dist
            long_sl = entry_price - sl_dist
            short_tp = entry_price - tp_dist
            short_sl = entry_price + sl_dist

            label      = 0
            long_alive = True
            short_alive = True

            for j in range(1, MAX_HOLDING_CANDLES + 1):
                fi = entry_idx + j
                h, l = highs[fi], lows[fi]

                if long_alive:
                    if l <= long_sl:
                        long_alive = False
                    elif h >= long_tp:
                        label = 1
                        break

                if short_alive:
                    if h >= short_sl:
                        short_alive = False
                    elif l <= short_tp:
                        label = 2
                        break

                if not long_alive and not short_alive:
                    break

            X.append(scaled[i: i + self.lookback])
            y.append(label)

        return np.array(X, dtype=np.float32), np.array(y, dtype=np.int64)

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def train(
        self,
        df: pd.DataFrame,
        epochs: int = 40,
        batch_size: int = 64,
        learning_rate: float = 0.001,
        val_df: Optional[pd.DataFrame] = None,
        patience: int = 10,
    ) -> dict:
        """
        Trains the model on df.
        val_df: optional validation split for early stopping.
        Returns training history dict.
        """
        torch.manual_seed(MODEL_SEED)
        np.random.seed(MODEL_SEED)

        self._validate_columns(df)
        if val_df is not None:
            self._validate_columns(val_df)

        # Scale — fit on training data only
        scaled      = self._scale_features(df, fit=True)
        X_train, y_train = self._create_sequences(scaled, df)

        if len(X_train) == 0:
            raise ValueError("No training samples after sequence creation. Need more data.")

        counts = np.bincount(y_train, minlength=3)
        logger.info(
            f"Labels — Flat: {counts[0]}  Long: {counts[1]}  Short: {counts[2]}"
        )

        # Class weights to handle imbalance
        total   = len(y_train)
        weights = torch.tensor(
            [total / (c + 1) for c in counts], dtype=torch.float32
        ).to(self.device)

        # Validation set
        X_val, y_val = None, None
        if val_df is not None:
            val_scaled   = self._scale_features(val_df, fit=False)
            X_val, y_val = self._create_sequences(val_scaled, val_df)

        dataset = torch.utils.data.TensorDataset(
            torch.from_numpy(X_train).to(self.device),
            torch.from_numpy(y_train).to(self.device),
        )
        loader = torch.utils.data.DataLoader(
            dataset, batch_size=batch_size, shuffle=False
        )

        self.model = _NewsAugmentedLSTMModule().to(self.device)
        criterion  = nn.CrossEntropyLoss(weight=weights)
        optimizer  = torch.optim.AdamW(
            self.model.parameters(), lr=learning_rate, weight_decay=1e-4
        )
        scheduler  = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, patience=5, factor=0.5
        )

        history        = {"train_loss": [], "val_loss": []}
        best_val_loss  = float("inf")
        best_state     = None
        no_improve     = 0

        logger.info(
            f"Training NewsAugmentedLSTM on {self.device} | "
            f"{len(X_train)} samples | {epochs} epochs"
        )

        for epoch in range(epochs):
            self.model.train()
            epoch_loss = 0.0

            for bx, by in loader:
                optimizer.zero_grad()
                loss = criterion(self.model(bx), by)
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                optimizer.step()
                epoch_loss += loss.item()

            avg_train = epoch_loss / len(loader)
            history["train_loss"].append(avg_train)

            # Validation
            if X_val is not None and len(X_val) > 0:
                self.model.eval()
                with torch.no_grad():
                    val_logits = self.model(
                        torch.from_numpy(X_val).to(self.device)
                    )
                    val_loss = criterion(
                        val_logits,
                        torch.from_numpy(y_val).to(self.device),
                    ).item()
                history["val_loss"].append(val_loss)
                scheduler.step(val_loss)

                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    best_state    = {k: v.clone() for k, v in self.model.state_dict().items()}
                    no_improve    = 0
                else:
                    no_improve += 1

                if (epoch + 1) % 5 == 0:
                    logger.info(
                        f"Epoch {epoch+1}/{epochs} | "
                        f"train={avg_train:.4f}  val={val_loss:.4f}"
                    )

                if no_improve >= patience:
                    logger.info(f"Early stopping at epoch {epoch+1}.")
                    break
            else:
                if (epoch + 1) % 10 == 0:
                    logger.info(f"Epoch {epoch+1}/{epochs} | train={avg_train:.4f}")

        # Restore best weights
        if best_state is not None:
            self.model.load_state_dict(best_state)

        self.save()
        logger.info("Training complete.")
        return history

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def predict(self, recent_df: pd.DataFrame) -> list[float]:
        """
        Returns [prob_flat, prob_long, prob_short].
        recent_df must have at least LSTM_LOOKBACK rows with ALL_FEATURE_COLS.
        """
        if self.model is None:
            self.load()

        if len(recent_df) < self.lookback:
            logger.warning(
                f"predict() received only {len(recent_df)} rows; "
                f"need {self.lookback}. Returning flat."
            )
            return [1.0, 0.0, 0.0]

        self._validate_columns(recent_df)

        scaled  = self._scale_features(recent_df.tail(self.lookback), fit=False)
        x       = torch.from_numpy(scaled).unsqueeze(0).to(self.device)  # (1, 60, 12)

        self.model.eval()
        with torch.no_grad():
            probs = torch.softmax(self.model(x), dim=-1).squeeze(0).cpu().numpy()

        return probs.tolist()

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, directory: str = None) -> None:
        import models.lstm_news_model as _mod
        directory = directory if directory is not None else _mod.MODEL_DIR
        os.makedirs(directory, exist_ok=True)
        torch.save(
            self.model.state_dict(),
            os.path.join(directory, "lstm_news.pth"),
        )
        joblib.dump(
            {
                "price_scaler":    self._price_scaler,
                "sentiment_mean":  self._sentiment_mean,
                "sentiment_std":   self._sentiment_std,
            },
            os.path.join(directory, "lstm_news_scaler.pkl"),
        )
        logger.info(f"Model saved to {directory}/lstm_news.pth")

    def load(self, directory: str = None) -> None:
        import models.lstm_news_model as _mod
        directory = directory if directory is not None else _mod.MODEL_DIR
        model_path  = os.path.join(directory, "lstm_news.pth")
        scaler_path = os.path.join(directory, "lstm_news_scaler.pkl")

        if not os.path.exists(model_path) or not os.path.exists(scaler_path):
            raise FileNotFoundError(
                f"lstm_news.pth or lstm_news_scaler.pkl not found in {directory}. "
                f"Run train_lstm_news.py first."
            )

        self.model = _NewsAugmentedLSTMModule().to(self.device)
        self.model.load_state_dict(
            torch.load(model_path, map_location=self.device)
        )
        self.model.eval()

        scalers = joblib.load(scaler_path)
        self._price_scaler    = scalers["price_scaler"]
        self._sentiment_mean  = scalers["sentiment_mean"]
        self._sentiment_std   = scalers["sentiment_std"]
        self._scalers_fitted  = True

        logger.info(f"NewsAugmentedLSTM loaded from {directory}")

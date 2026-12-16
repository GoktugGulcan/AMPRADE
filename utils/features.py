import pandas as pd
import numpy as np
import pandas_ta as ta

class FeatureEngineer:
    """
    Constructs contextual, non-redundant financial features based on regime, volatility, 
    momentum, and microstructure instead of relying on raw OHLCV vectors.
    """
    def __init__(self):
        pass

    def apply_features(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        
        # Base indicators needed for targets and strategy
        atr = ta.atr(df['high'], df['low'], df['close'], length=14)
        df['atr'] = atr
        rsi = ta.rsi(df['close'], length=14)
        df['rsi'] = rsi
        
        # 1. Market Regime Features
        # ADX (Trend Strength)
        adx_df = ta.adx(df['high'], df['low'], df['close'], length=14)
        if adx_df is not None:
            df['adx'] = adx_df['ADX_14']
        else:
            df['adx'] = 20 # Fallback neutral

        # Distance to mean (SMA 100) - Z-Scored
        # Using SMA-100 with rolling(50) normalization: needs ~150 rows vs 400+ for SMA-200/rolling-200
        sma_100 = df['close'].rolling(100).mean()
        dist_sma = (df['close'] - sma_100) / (sma_100 + 1e-8)
        df['dist_sma_200_z'] = (dist_sma - dist_sma.rolling(50).mean()) / (dist_sma.rolling(50).std() + 1e-8)

        # Close Z-Score (SMA 20 based) for Mean Reversion
        df['sma_20'] = df['close'].rolling(20).mean()
        df['close_z_score'] = (df['close'] - df['sma_20']) / df['close'].rolling(20).std()

        # SMA Slope (Regime Direction)
        sma_50 = df['close'].rolling(50).mean()
        df['sma_50_slope'] = (sma_50 - sma_50.shift(10)) / sma_50.shift(10)

        # 2. Volatility Context
        # ATR Percentile (Optimized rolling percentile with raw=True numpy apply)
        df['atr_percentile'] = atr.rolling(252).apply(lambda x: (x <= x[-1]).mean(), raw=True)
        
        # Bollinger Band Width and Bands
        bbands = ta.bbands(df['close'], length=20, std=2)
        if bbands is not None and 'BBB_20_2.0_2.0' in bbands.columns:
            df['bb_width'] = bbands['BBB_20_2.0_2.0']
            df['bb_upper'] = bbands['BBU_20_2.0_2.0']
            df['bb_lower'] = bbands['BBL_20_2.0_2.0']
        elif bbands is not None and 'BBB_20_2.0' in bbands.columns:
            df['bb_width'] = bbands['BBB_20_2.0']
            df['bb_upper'] = bbands['BBU_20_2.0']
            df['bb_lower'] = bbands['BBL_20_2.0']
            
        # BB Width Percentile (Squeeze detection)
        # 100 periods approx = 25 hours on 15m
        if 'bb_width' in df.columns:
            df['bb_width_percentile'] = df['bb_width'].rolling(100).apply(lambda x: (x <= x[-1]).mean(), raw=True)
            # BB Width Percentile Slope (3-bar) — negative = vol contracting after peak
            df['bb_width_pct_slope'] = df['bb_width_percentile'] - df['bb_width_percentile'].shift(3)

        # 3. Momentum Divergence (Returns Z-Score)
        ret_5 = df['close'].pct_change(5)
        df['ret_5_z'] = (ret_5 - ret_5.rolling(50).mean()) / ret_5.rolling(50).std()

        ret_20 = df['close'].pct_change(20)
        df['ret_20_z'] = (ret_20 - ret_20.rolling(50).mean()) / ret_20.rolling(50).std()
        
        # Acceleration
        df['acceleration'] = df['ret_5_z'] - df['ret_20_z']

        # 4. Microstructure Features
        m_range = df['high'] - df['low']
        m_range = m_range.replace(0, 1e-8) # avoid div by zero
        
        body = abs(df['close'] - df['open'])
        upper_wick = df['high'] - df[['open', 'close']].max(axis=1)
        lower_wick = df[['open', 'close']].min(axis=1) - df['low']
        
        df['body_ratio'] = body / m_range
        df['upper_wick_ratio'] = upper_wick / m_range
        df['lower_wick_ratio'] = lower_wick / m_range

        # 5. Meta-Features (Regime Context)
        # Rolling VWAP (20-period) — session VWAP doesn't suit 24/7 crypto
        typical = (df['high'] + df['low'] + df['close']) / 3
        df['vwap'] = (typical * df['volume']).rolling(20).sum() / df['volume'].rolling(20).sum()
        df['dist_vwap'] = (df['close'] - df['vwap']) / df['vwap']
        
        # Market Stress (Volume Spike)
        df['vol_z_score'] = (df['volume'] - df['volume'].rolling(100).mean()) / df['volume'].rolling(100).std()
        
        # 6. Higher Timeframe Resampling (1H)
        # We simulate 1H features by looking back 4 bars
        df['rsi_1h'] = ta.rsi(df['close'], length=56) # 14 * 4 = 56 on 15m is roughly 1H RSI
        df['sma_50_1h'] = df['close'].rolling(200).mean() # 50 * 4 = 200 on 15m is roughly 1H SMA50
        df['sma_50_1h_slope'] = (df['sma_50_1h'] - df['sma_50_1h'].shift(40)) / df['sma_50_1h'].shift(40) # 10h slope

        # Drop NaNs created by rolling windows (especially the 252 period ones)
        df.dropna(inplace=True)
        
        # Return only the contextual features + OHLCV needed for engine
        features_to_keep = [
            'open', 'high', 'low', 'close', 'volume', 'atr', 'rsi',  # Essential for engine targets & strategy
            'adx', 'dist_sma_200_z', 'sma_50_slope', # Regime
            'sma_20', 'close_z_score', # Mean Reversion
            'atr_percentile', 'bb_width', 'bb_width_percentile', 'bb_width_pct_slope', 'bb_upper', 'bb_lower', # Volatility
            'ret_5_z', 'ret_20_z', 'acceleration', # Momentum
            'body_ratio', 'upper_wick_ratio', 'lower_wick_ratio', # Microstructure
            'dist_vwap', 'vol_z_score', 'rsi_1h', 'sma_50_1h_slope' # Meta-features
        ]
        
        return df[[col for col in features_to_keep if col in df.columns]]

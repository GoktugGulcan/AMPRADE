import pandas as pd
import numpy as np
import pandas_ta as ta

class FeatureEngineer:
    def __init__(self):
        pass

    def apply_features(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()

        atr = ta.atr(df['high'], df['low'], df['close'], length=14)
        df['atr'] = atr
        rsi = ta.rsi(df['close'], length=14)
        df['rsi'] = rsi

        adx_df = ta.adx(df['high'], df['low'], df['close'], length=14)
        if adx_df is not None:
            df['adx'] = adx_df['ADX_14']
        else:
            df['adx'] = 20

        # SMA 100 needs less history than SMA 200
        sma_100 = df['close'].rolling(100).mean()
        dist_sma = (df['close'] - sma_100) / (sma_100 + 1e-8)
        df['dist_sma_200_z'] = (dist_sma - dist_sma.rolling(50).mean()) / (dist_sma.rolling(50).std() + 1e-8)

        df['sma_20'] = df['close'].rolling(20).mean()
        df['close_z_score'] = (df['close'] - df['sma_20']) / df['close'].rolling(20).std()

        sma_50 = df['close'].rolling(50).mean()
        df['sma_50_slope'] = (sma_50 - sma_50.shift(10)) / sma_50.shift(10)

        df['atr_percentile'] = atr.rolling(252).apply(lambda x: (x <= x[-1]).mean(), raw=True)

        bbands = ta.bbands(df['close'], length=20, std=2)
        if bbands is not None and 'BBB_20_2.0_2.0' in bbands.columns:
            df['bb_width'] = bbands['BBB_20_2.0_2.0']
            df['bb_upper'] = bbands['BBU_20_2.0_2.0']
            df['bb_lower'] = bbands['BBL_20_2.0_2.0']
        elif bbands is not None and 'BBB_20_2.0' in bbands.columns:
            df['bb_width'] = bbands['BBB_20_2.0']
            df['bb_upper'] = bbands['BBU_20_2.0']
            df['bb_lower'] = bbands['BBL_20_2.0']

        # 100 bars = 25h
        if 'bb_width' in df.columns:
            df['bb_width_percentile'] = df['bb_width'].rolling(100).apply(lambda x: (x <= x[-1]).mean(), raw=True)
            df['bb_width_pct_slope'] = df['bb_width_percentile'] - df['bb_width_percentile'].shift(3)

        ret_5 = df['close'].pct_change(5)
        df['ret_5_z'] = (ret_5 - ret_5.rolling(50).mean()) / ret_5.rolling(50).std()

        ret_20 = df['close'].pct_change(20)
        df['ret_20_z'] = (ret_20 - ret_20.rolling(50).mean()) / ret_20.rolling(50).std()

        df['acceleration'] = df['ret_5_z'] - df['ret_20_z']

        m_range = df['high'] - df['low']
        m_range = m_range.replace(0, 1e-8)  # avoid division by zero
        
        body = abs(df['close'] - df['open'])
        upper_wick = df['high'] - df[['open', 'close']].max(axis=1)
        lower_wick = df[['open', 'close']].min(axis=1) - df['low']
        
        df['body_ratio'] = body / m_range
        df['upper_wick_ratio'] = upper_wick / m_range
        df['lower_wick_ratio'] = lower_wick / m_range

        # rolling VWAP since crypto trades 24/7
        typical = (df['high'] + df['low'] + df['close']) / 3
        df['vwap'] = (typical * df['volume']).rolling(20).sum() / df['volume'].rolling(20).sum()
        df['dist_vwap'] = (df['close'] - df['vwap']) / df['vwap']

        df['vol_z_score'] = (df['volume'] - df['volume'].rolling(100).mean()) / df['volume'].rolling(100).std()

        # 1h values from 15m bars (x4)
        df['rsi_1h'] = ta.rsi(df['close'], length=56)
        df['sma_50_1h'] = df['close'].rolling(200).mean()
        df['sma_50_1h_slope'] = (df['sma_50_1h'] - df['sma_50_1h'].shift(40)) / df['sma_50_1h'].shift(40)

        df.dropna(inplace=True)

        features_to_keep = [
            'open', 'high', 'low', 'close', 'volume', 'atr', 'rsi',
            'adx', 'dist_sma_200_z', 'sma_50_slope',
            'sma_20', 'close_z_score',
            'atr_percentile', 'bb_width', 'bb_width_percentile', 'bb_width_pct_slope', 'bb_upper', 'bb_lower',
            'ret_5_z', 'ret_20_z', 'acceleration',
            'body_ratio', 'upper_wick_ratio', 'lower_wick_ratio',
            'dist_vwap', 'vol_z_score', 'rsi_1h', 'sma_50_1h_slope'
        ]
        
        return df[[col for col in features_to_keep if col in df.columns]]

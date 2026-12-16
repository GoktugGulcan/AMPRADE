import ccxt
import pandas as pd
from typing import Optional
from config import EXCHANGE_ID, SYMBOL, TIMEFRAME
from utils.logger import get_logger

logger = get_logger(__name__)

class PriceLoader:
    def __init__(self, exchange_id: str = EXCHANGE_ID):
        try:
            exchange_class = getattr(ccxt, exchange_id)
            self.exchange = exchange_class({
                'enableRateLimit': True,
            })
        except AttributeError:
            logger.error(f"Exchange {exchange_id} not found in ccxt.")
            raise

    def fetch_historical_data(self, symbol: str = SYMBOL, timeframe: str = TIMEFRAME, 
                               limit: int = 1500, since: Optional[int] = None, use_cache: bool = True) -> pd.DataFrame:
        """
        Fetches historical OHLCV data with local disk caching.
        """
        from config import DATA_DIR
        import os
        cache_file = os.path.join(DATA_DIR, f"{symbol.replace('/', '_')}_{timeframe}_{limit}.parquet")
        
        if use_cache and os.path.exists(cache_file):
            logger.info(f"Loading cached data from {cache_file}...")
            return pd.read_parquet(cache_file)

        logger.info(f"Fetching {limit} candles for {symbol} on {timeframe}...")
        if since is None:
            tf_seconds = self.exchange.parse_timeframe(timeframe)
            now_ms = int(pd.Timestamp.utcnow().timestamp() * 1000)
            since = now_ms - (limit * tf_seconds * 1000)
            
        all_ohlcv = []
        current_since = since
        
        while len(all_ohlcv) < limit:
            fetch_limit = min(1000, limit - len(all_ohlcv))
            try:
                ohlcv = self.exchange.fetch_ohlcv(symbol, timeframe, since=current_since, limit=fetch_limit)
                if not ohlcv:
                    break
                all_ohlcv.extend(ohlcv)
                current_since = ohlcv[-1][0] + 1
            except Exception as e:
                logger.error(f"Error fetching data: {e}")
                break
                
        if not all_ohlcv:
            logger.warning("No data fetched. Returning empty DataFrame.")
            return pd.DataFrame()
            
        df = pd.DataFrame(all_ohlcv, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
        df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
        df.set_index('timestamp', inplace=True)
        df = df[~df.index.duplicated(keep='first')]
        
        if use_cache:
            df.to_parquet(cache_file)
            logger.info(f"Saved {len(df)} candles to cache: {cache_file}")
            
        return df

    def fetch_latest_candle(self, symbol: str = SYMBOL, timeframe: str = TIMEFRAME) -> pd.Series:
        """Fetches the most recently closed candle."""
        df = self.fetch_historical_data(symbol, timeframe, limit=2)
        if len(df) >= 2:
            return df.iloc[-2]  # The previous fully closed candle
        elif len(df) == 1:
            return df.iloc[-1]
        else:
            raise ValueError("Could not fetch latest candle data.")

import pandas as pd
import numpy as np
import logging

logger = logging.getLogger(__name__)

class BitcoinTransformer:
    """Transform and enrich Bitcoin data with ADVANCED technical indicators"""
    
    def __init__(self):
        pass
    
    def process_data(self, raw_data_list, historical_df=None):
        if not raw_data_list:
            logger.warning("No data to transform")
            return []

        # 1. Format dữ liệu MỚI
        new_df = self._initial_format(raw_data_list)
        
        # 2. Gộp với dữ liệu CŨ (Lookback Buffer) để tính toán chính xác
        if historical_df is not None and not historical_df.empty:
            cols_needed = ['open', 'high', 'low', 'close', 'volume']
            history_subset = historical_df[cols_needed].copy()
            combined_df = pd.concat([history_subset, new_df])
            combined_df = combined_df[~combined_df.index.duplicated(keep='last')]
        else:
            combined_df = new_df

        # 3. Clean & Tính toán Indicators
        combined_df = self._clean_data(combined_df)
        combined_df = self._add_advanced_indicators(combined_df)
        
        # 4. Tách lấy phần dữ liệu MỚI để lưu
        min_new_timestamp = new_df.index.min()
        final_df = combined_df[combined_df.index >= min_new_timestamp].copy()
        
        # 5. Xử lý vô cực/NaN
        final_df.replace([np.inf, -np.inf], 0, inplace=True)
        final_df.fillna(0, inplace=True)
        
        if final_df.index.name == 'timestamp':
            final_df = final_df.reset_index()
            
        # Format datetime -> string cho JSON
        datetime_cols = final_df.select_dtypes(include=['datetime', 'datetime64', 'datetimetz']).columns
        for col in datetime_cols:
            final_df[col] = final_df[col].astype(str)
            
        return final_df.to_dict('records')

    def _initial_format(self, raw_data):
        df = pd.DataFrame(raw_data)
        df['timestamp'] = pd.to_datetime(df['open_time'], unit='ms')
        df['close_timestamp'] = pd.to_datetime(df['close_time'], unit='ms')
        
        cols = ['open', 'high', 'low', 'close', 'volume', 'quote_volume', 
                'taker_buy_base_volume', 'taker_buy_quote_volume']
        for col in cols:
            df[col] = df[col].astype(float)
            
        df['trades_count'] = df['trades_count'].astype(int)
        
        # Xóa cột rác
        drop_cols = [c for c in ['open_time', 'close_time', 'ignore'] if c in df.columns]
        df.drop(columns=drop_cols, inplace=True)
        df.set_index('timestamp', inplace=True)
        return df

    def _clean_data(self, df):
        df = df[~df.index.duplicated(keep='first')]
        df[['open', 'high', 'low', 'close']] = df[['open', 'high', 'low', 'close']].ffill()
        df['volume'] = df['volume'].fillna(0)
        return df.sort_index()

    def _add_advanced_indicators(self, df):
        # --- 1. BASIC PRICE FEATURES ---
        df['log_return'] = np.log(df['close'] / df['close'].shift(1))
        
        # Lag features (cho XGBoost)
        for lag in [1, 3, 6, 12]:
            df[f'return_{lag}'] = df['close'].pct_change(lag)
            df[f'close_lag_{lag}'] = df['close'].shift(lag)

        # Candle features
        df['body'] = (df['close'] - df['open']).abs()
        df['upper_wick'] = df['high'] - df[['open', 'close']].max(axis=1)
        df['lower_wick'] = df[['open', 'close']].min(axis=1) - df['low']
        df['candle_strength'] = (df['close'] - df['open']) / (df['high'] - df['low'] + 1e-9)

        # --- 2. MOVING AVERAGES & EMA GAP ---
        for span in [12, 26, 50, 200]:
            df[f'ema{span}'] = df['close'].ewm(span=span, adjust=False).mean()
        
        # EMA Gap (Dùng làm feature cho HDBSCAN)
        df['ema_gap'] = (df['close'] - df['ema50']) / df['ema50']

        # --- 3. MOMENTUM (RSI, StochRSI, MACD) ---
        # RSI
        delta = df['close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
        rs = gain / loss
        df['rsi'] = 100 - (100 / (1 + rs))
        
        # StochRSI
        min_rsi = df['rsi'].rolling(14).min()
        max_rsi = df['rsi'].rolling(14).max()
        df['stochrsi'] = (df['rsi'] - min_rsi) / (max_rsi - min_rsi + 1e-9)

        # MACD
        ema12 = df['close'].ewm(span=12, adjust=False).mean()
        ema26 = df['close'].ewm(span=26, adjust=False).mean()
        df['macd'] = ema12 - ema26
        df['macd_signal'] = df['macd'].ewm(span=9, adjust=False).mean()
        df['macd_hist'] = df['macd'] - df['macd_signal']

        # --- 4. VOLATILITY (ATR, BB, Volatility) ---
        # ATR
        tr1 = df['high'] - df['low']
        tr2 = (df['high'] - df['close'].shift(1)).abs()
        tr3 = (df['low'] - df['close'].shift(1)).abs()
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        df['atr'] = tr.rolling(14).mean()
        
        # Volatility (Rolling STD of Log Return)
        df['volatility'] = df['log_return'].rolling(20).std()

        # Bollinger Width
        ma20 = df['close'].rolling(20).mean()
        std20 = df['close'].rolling(20).std()
        upper = ma20 + 2*std20
        lower = ma20 - 2*std20
        df['bb_width'] = (upper - lower) / ma20

        # --- 5. VOLUME INDICATORS (MFI, OBV, VWAP) ---
        # Volume Change
        df['volume_change'] = df['volume'].pct_change()

        # MFI (Money Flow Index)
        typical_price = (df['high'] + df['low'] + df['close']) / 3
        raw_money_flow = typical_price * df['volume']
        pos_flow = np.where(typical_price > typical_price.shift(1), raw_money_flow, 0)
        neg_flow = np.where(typical_price < typical_price.shift(1), raw_money_flow, 0)
        pos_mf = pd.Series(pos_flow, index=df.index).rolling(14).sum()
        neg_mf = pd.Series(neg_flow, index=df.index).rolling(14).sum()
        mfi_ratio = pos_mf / (neg_mf + 1e-9)
        df['mfi'] = 100 - (100 / (1 + mfi_ratio))

        # OBV
        df['obv'] = (np.sign(df['close'].diff()) * df['volume']).fillna(0).cumsum()

        # VWAP (Rolling 24h - approx 6 candles for 4h, or 24 for 1h)
        # Dùng rolling VWAP để phù hợp với ML
        v_p = df['volume'] * typical_price
        df['vwap'] = v_p.rolling(24).sum() / (df['volume'].rolling(24).sum() + 1e-9)

        # --- 6. TREND / STATS ---
        # Slope (Độ dốc của giá và EMA)
        # Dùng diff 3 phiên để đại diện cho slope
        df['slope_close'] = df['close'].diff(3) / 3
        df['slope_ema50'] = df['ema50'].diff(3) / 3
        
        df['rolling_mean_10'] = df['close'].rolling(10).mean()
        df['rolling_std_10'] = df['close'].rolling(10).std()

        return df
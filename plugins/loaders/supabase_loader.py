import pandas as pd
from sqlalchemy import create_engine, text
from datetime import datetime
import logging
import os

logger = logging.getLogger(__name__)

class SupabaseLoader:
    """Load data to Supabase Data Warehouse"""
    
    def __init__(self):
        self.user = os.getenv('SUPABASE_USER')
        self.password = os.getenv('SUPABASE_PASSWORD')
        self.host = os.getenv('SUPABASE_HOST')
        self.port = os.getenv('SUPABASE_PORT', '5432')
        self.database = os.getenv('SUPABASE_DB', 'postgres')
        
        self.connection_string = (
            f"postgresql+psycopg2://{self.user}:{self.password}@"
            f"{self.host}:{self.port}/{self.database}"
        )
        
        self.engine = create_engine(
            self.connection_string,
            pool_pre_ping=True,
            pool_recycle=1800,
            pool_size=5,
            max_overflow=10
        )

    def _create_table_if_not_exists(self, table_name):
        """Tạo bảng với FULL FEATURES cho AI"""
        create_table_query = f"""
            CREATE TABLE IF NOT EXISTS {table_name} (
                timestamp TIMESTAMP PRIMARY KEY,
                close_timestamp TIMESTAMP,
                
                -- OHLCV Base
                open NUMERIC(30, 8), high NUMERIC(30, 8), low NUMERIC(30, 8), close NUMERIC(30, 8),
                volume NUMERIC(30, 8), quote_volume NUMERIC(30, 8), trades_count BIGINT,
                taker_buy_base_volume NUMERIC(30, 8), taker_buy_quote_volume NUMERIC(30, 8),
                
                -- Returns & Lags
                log_return NUMERIC(30, 10),
                return_1 NUMERIC(30, 10), return_3 NUMERIC(30, 10), 
                return_6 NUMERIC(30, 10), return_12 NUMERIC(30, 10),
                close_lag_1 NUMERIC(30, 8), close_lag_3 NUMERIC(30, 8),
                close_lag_6 NUMERIC(30, 8), close_lag_12 NUMERIC(30, 8),
                
                -- Candle Features
                body NUMERIC(30, 8), upper_wick NUMERIC(30, 8), lower_wick NUMERIC(30, 8),
                candle_strength NUMERIC(30, 10),
                
                -- Technical Indicators
                ema12 NUMERIC(30, 8), ema26 NUMERIC(30, 8), ema50 NUMERIC(30, 8), ema200 NUMERIC(30, 8),
                ema_gap NUMERIC(30, 10),
                rsi NUMERIC(30, 8), stochrsi NUMERIC(30, 8),
                macd NUMERIC(30, 8), macd_signal NUMERIC(30, 8), macd_hist NUMERIC(30, 8),
                atr NUMERIC(30, 8), volatility NUMERIC(30, 10),
                bb_width NUMERIC(30, 10),
                
                -- Volume Indicators
                volume_change NUMERIC(30, 10),
                mfi NUMERIC(30, 8), obv NUMERIC(30, 8), vwap NUMERIC(30, 8),
                
                -- Stats
                slope_close NUMERIC(30, 8), slope_ema50 NUMERIC(30, 8),
                rolling_mean_10 NUMERIC(30, 8), rolling_std_10 NUMERIC(30, 8),
                
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
            CREATE INDEX IF NOT EXISTS idx_{table_name}_timestamp ON {table_name}(timestamp DESC);
        """
        try:
            with self.engine.begin() as conn:
                conn.execute(text(create_table_query))
        except Exception as e:
            logger.error(f"Error creating table {table_name}: {str(e)}")
            raise
    
    def get_last_timestamp(self, table_name):
        """Lấy timestamp cuối cùng của bảng cụ thể"""
        self._create_table_if_not_exists(table_name)
        try:
            query = f"SELECT MAX(timestamp) FROM {table_name}"
            with self.engine.connect() as conn:
                result = conn.execute(text(query)).fetchone()
                if result and result[0]:
                    return int(result[0].timestamp() * 1000)
                else:
                    return None
        except Exception as e:
            logger.error(f"Error checking timestamp for {table_name}: {str(e)}")
            return None

    def fetch_recent_history(self, table_name, limit=300):
        """Lấy dữ liệu lịch sử từ bảng cụ thể làm buffer"""
        self._create_table_if_not_exists(table_name)
        try:
            query = f"SELECT * FROM {table_name} ORDER BY timestamp DESC LIMIT {limit}"
            with self.engine.connect() as conn:
                df = pd.read_sql(text(query), conn)
            
            if not df.empty:
                df = df.sort_values('timestamp')
                df['timestamp'] = pd.to_datetime(df['timestamp'])
                df.set_index('timestamp', inplace=True)
                return df
            return None
        except Exception as e:
            logger.error(f"Error fetching history from {table_name}: {str(e)}")
            return None

    def upsert_data(self, data, table_name):
        """Upsert dữ liệu vào bảng cụ thể"""
        if not data:
            logger.warning(f"No data to load into {table_name}")
            return

        df = pd.DataFrame(data)

        if 'timestamp' in df.columns:
            df['timestamp'] = pd.to_datetime(df['timestamp'])
        elif df.index.name == 'timestamp':
            df = df.reset_index()
            df['timestamp'] = pd.to_datetime(df['timestamp'])

        if 'close_timestamp' in df.columns:
            df['close_timestamp'] = pd.to_datetime(df['close_timestamp'])

        try:
            temp_table = f"temp_{table_name}_{int(datetime.now().timestamp())}"
            
            with self.engine.begin() as conn:
                df.to_sql(temp_table, conn, if_exists='replace', index=False, chunksize=1000)
                
                columns = ', '.join([f'"{c}"' for c in df.columns])
                update_stmts = [f'"{col}" = EXCLUDED."{col}"' for col in df.columns if col != 'timestamp']
                update_clause = ', '.join(update_stmts)

                upsert_query = f"""
                    INSERT INTO {table_name} ({columns})
                    SELECT {columns} FROM {temp_table}
                    ON CONFLICT (timestamp) 
                    DO UPDATE SET {update_clause};
                """
                
                conn.execute(text(upsert_query))
                conn.execute(text(f"DROP TABLE {temp_table}"))
            
            logger.info(f"Successfully upserted {len(df)} records into {table_name}.")
            
        except Exception as e:
            logger.error(f"Error upserting data to {table_name}: {str(e)}")
            raise
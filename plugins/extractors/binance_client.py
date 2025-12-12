import requests
import pandas as pd
from datetime import datetime, timedelta
import logging
import time

logger = logging.getLogger(__name__)

class BinanceExtractor:
    """Extract cryptocurrency data from Binance API"""
    
    BASE_URL = "https://api.binance.com/api/v3"
    
    def __init__(self):
        self.session = requests.Session()
        self.rate_limit_delay = 0.5
    
    def fetch_kline_data(self, start_time=None, symbol='BTCUSDT', interval='1d', limit=1000):
        """
        Hàm chính để Airflow gọi.
        start_time: datetime object hoặc None
        """
        current_time = datetime.now()
        
        # Nếu không có start_time (DB rỗng), lấy dữ liệu từ 2020 (hoặc xa hơn tùy bạn)
        if start_time is None:
            # Binance bắt đầu giao dịch BTC/USDT từ khoảng tháng 8/2017
            # Ta set mốc 2017-08-01 để đảm bảo lấy được nến đầu tiên
            start_time = datetime(2017, 8, 1)
        else:
            # Nếu đã có dữ liệu, lấy từ giây tiếp theo của ngày cuối cùng
            start_time = start_time + timedelta(seconds=1)

        # Nếu start_time đã quá gần hiện tại (trong cùng 1 ngày), không cần chạy
        if start_time >= current_time:
            logger.info("Data is up to date. Skipping extraction.")
            return []

        logger.info(f"Fetching data from {start_time} to {current_time}")
        
        all_data = []
        current_batch_start = start_time
        
        while True:
            params = {
                'symbol': symbol,
                'interval': interval,
                'limit': limit,
                'startTime': int(current_batch_start.timestamp() * 1000),
                'endTime': int(current_time.timestamp() * 1000)
            }
            
            try:
                response = self.session.get(f"{self.BASE_URL}/klines", params=params, timeout=30)
                
                if response.status_code == 429:
                    logger.warning("Rate limit hit. Sleeping 60s...")
                    time.sleep(60)
                    continue
                    
                response.raise_for_status()
                data = response.json()
                
                if not data:
                    break
                    
                all_data.extend(data)
                logger.info(f"Fetched {len(data)} candles...")
                
                # Logic phân trang
                last_timestamp = data[-1][0]
                current_batch_start = datetime.fromtimestamp(last_timestamp / 1000) + timedelta(milliseconds=1)
                
                if len(data) < limit or current_batch_start >= current_time:
                    break
                    
                time.sleep(self.rate_limit_delay)
                
            except Exception as e:
                logger.error(f"Error fetching data: {e}")
                raise

        if not all_data:
            return []

        return self._convert_to_dataframe(all_data)
    
    def _convert_to_dataframe(self, raw_data):
        """Convert raw Binance list to List of Dicts (Thân thiện với XCom)"""
        # Binance trả về list of lists, ta convert thành list of dicts
        # để dễ dàng serialize qua Airflow XCom
        processed_data = []
        for row in raw_data:
            item = {
                'open_time': row[0],
                'open': row[1],
                'high': row[2],
                'low': row[3],
                'close': row[4],
                'volume': row[5],
                'close_time': row[6],
                'quote_volume': row[7],
                'trades_count': row[8],
                'taker_buy_base_volume': row[9],
                'taker_buy_quote_volume': row[10]
            }
            processed_data.append(item)
        return processed_data
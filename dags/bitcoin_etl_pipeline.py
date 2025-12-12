from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.utils.dates import days_ago
from datetime import datetime, timedelta
import logging
import sys

sys.path.append('/opt/airflow/plugins')

from extractors.binance_client import BinanceExtractor
from transformers.indicators import BitcoinTransformer
from loaders.supabase_loader import SupabaseLoader

logger = logging.getLogger(__name__)

default_args = {
    'owner': 'data_engineer',
    'depends_on_past': False,
    'email_on_failure': False,
    'retries': 1,
    'retry_delay': timedelta(minutes=5),
    'execution_timeout': timedelta(minutes=30)
}

def etl_process_4h(**context):
    """
    Luồng chính: Chạy mỗi 4 tiếng
    """
    table_name = 'bitcoin_4h'
    timeframe = '4h'
    
    logger.info(f"--- START 4H ETL ({table_name}) ---")
    
    # 1. Init Loader & Get History Buffer
    loader = SupabaseLoader()
    last_timestamp_ms = loader.get_last_timestamp(table_name)
    history_df = loader.fetch_recent_history(table_name, limit=300)
    
    start_date_obj = None
    if last_timestamp_ms:
        start_date_obj = datetime.fromtimestamp(last_timestamp_ms / 1000)
    
    # 2. Extract 4H Data
    extractor = BinanceExtractor()
    # Lưu ý: BinanceExtractor cần sửa fetch_kline_data để nhận tham số interval
    raw_data = extractor.fetch_kline_data(start_time=start_date_obj, interval=timeframe)
    
    if not raw_data:
        logger.info("No new 4h data.")
        return None
    
    # 3. Transform
    transformer = BitcoinTransformer()
    clean_data = transformer.process_data(raw_data, historical_df=history_df)
    
    # 4. Load
    loader.upsert_data(clean_data, table_name)
    logger.info("4H ETL Done.")
    
    # Trả về list các timestamp mới cập nhật để Task sau kiểm tra
    return [x['timestamp'] for x in clean_data]

def etl_process_daily(**context):
    """
    Luồng phụ: Chỉ chạy khi cần cập nhật bảng Daily
    Kiểm tra xem trong đợt chạy 4h vừa rồi có đi qua mốc 00:00 UTC không.
    Hoặc đơn giản: Kiểm tra ngày cuối cùng trong bảng Daily.
    """
    table_name = 'bitcoin_daily'
    timeframe = '1d'
    
    logger.info(f"--- CHECKING DAILY ETL ({table_name}) ---")
    
    loader = SupabaseLoader()
    last_timestamp_ms = loader.get_last_timestamp(table_name)
    
    # Logic: Nếu ngày cuối cùng trong DB < Ngày hôm qua -> Cần cập nhật
    # Ví dụ: DB có ngày 24, hôm nay là 26 -> Cần lấy ngày 25.
    
    now = datetime.utcnow()
    # Nếu chưa có data (lần đầu) hoặc data cũ
    should_run = False
    
    if not last_timestamp_ms:
        should_run = True
        start_date_obj = datetime(2017, 8, 1)
    else:
        last_date = datetime.fromtimestamp(last_timestamp_ms / 1000)
        # Nếu ngày cuối cùng trong DB nhỏ hơn ngày hiện tại (tính theo UTC date)
        # Ví dụ: Last=24/11, Now=25/11 04:00 -> Đã đóng nến ngày 24 rồi -> Lấy tiếp
        if last_date.date() < now.date() - timedelta(days=0): 
            # Logic Binance: Nến ngày hôm nay (chưa đóng) vẫn lấy được nhưng là data realtime.
            # Ta muốn lấy data đã đóng nến. 
            should_run = True
            start_date_obj = last_date
    
    if not should_run:
        logger.info("Daily data is up to date. Skipping.")
        return
        
    logger.info("Daily data needs update. Running ETL...")
    
    # Lấy Buffer lịch sử Daily
    history_df = loader.fetch_recent_history(table_name, limit=300)
    
    # Extract Daily Data
    extractor = BinanceExtractor()
    raw_data = extractor.fetch_kline_data(start_time=start_date_obj, interval=timeframe)
    
    if raw_data:
        transformer = BitcoinTransformer()
        clean_data = transformer.process_data(raw_data, historical_df=history_df)
        loader.upsert_data(clean_data, table_name)
        logger.info("Daily ETL Done.")

with DAG(
    dag_id='bitcoin_etl_pipeline_v2', # Đổi tên DAG để tránh conflict cũ
    default_args=default_args,
    description='Dual ETL: 4H continuous + Daily sync',
    schedule_interval='0 */4 * * *', # Chạy tại phút thứ 0 của mỗi 4 giờ (0, 4, 8, 12...)
    start_date=days_ago(1),
    catchup=False,
    tags=['bitcoin', 'etl', '4h', '1d'],
    max_active_runs=1
) as dag:

    # Task 1: Luôn chạy cập nhật 4H
    t_4h = PythonOperator(
        task_id='etl_4h',
        python_callable=etl_process_4h,
        provide_context=True
    )

    # Task 2: Kiểm tra và cập nhật Daily (chạy sau Task 1)
    t_1d = PythonOperator(
        task_id='etl_daily_sync',
        python_callable=etl_process_daily,
        provide_context=True
    )

    t_4h >> t_1d
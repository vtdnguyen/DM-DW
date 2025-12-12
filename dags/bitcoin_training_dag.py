from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.utils.dates import days_ago
from datetime import timedelta
import sys
import logging

# Thêm path plugins
sys.path.append('/opt/airflow/plugins')

# Import class ModelTrainer vừa viết
from mining.model_trainer import ModelTrainer

logger = logging.getLogger(__name__)

default_args = {
    'owner': 'data_scientist',
    'depends_on_past': False,
    'email_on_failure': False,
    'retries': 0,
    'retry_delay': timedelta(minutes=5),
}

def training_task_logic(**context):
    try:
        logger.info("--- START DUAL TRAINING ---")
        trainer = ModelTrainer()
        metrics = trainer.run_full_training()
        logger.info(f"Training Done. Metrics: {metrics}")
        return "Success"
    except Exception as e:
        logger.error(f"Training failed: {e}")
        raise

# Định nghĩa DAG
with DAG(
    dag_id='bitcoin_training_pipeline',
    default_args=default_args,
    description='Train Random Forest & K-Means models',
    schedule_interval='@weekly', # Chạy mỗi tuần 1 lần để cập nhật kiến thức cho AI
    start_date=days_ago(1),
    catchup=False,
    tags=['bitcoin', 'machine-learning', 'random-forest', 'kmeans'],
) as dag:

    train_op = PythonOperator(
        task_id='train_models',
        python_callable=training_task_logic,
    )

    train_op
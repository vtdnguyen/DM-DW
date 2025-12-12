import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import json
import os
import sys
from sklearn.metrics import confusion_matrix, classification_report
from dotenv import load_dotenv

# --- SỬA ĐỔI ĐỂ CHẠY CỤC BỘ ---
# Load biến môi trường từ file .env
load_dotenv()

# Lấy đường dẫn hiện tại của script (plugins/mining/evaluate_models.py)
current_dir = os.path.dirname(os.path.abspath(__file__))

# Đi ngược lên 2 cấp để lấy đường dẫn tới thư mục gốc dự án (nơi chứa thư mục 'plugins')
# Cấu trúc: project_root/plugins/mining/evaluate_models.py
project_root = os.path.abspath(os.path.join(current_dir, '..', '..'))

# Thêm thư mục 'plugins' vào sys.path.
# Điều này cho phép import 'mining.model_trainer', 'loaders.supabase_loader', v.v.
plugins_path = os.path.join(project_root, 'plugins')
if plugins_path not in sys.path:
    sys.path.append(plugins_path)

# Cấu hình thư mục lưu ảnh
# Lưu ngay tại thư mục chứa model cho tiện
SAVE_DIR = os.path.join(current_dir, 'saved_models')
if not os.path.exists(SAVE_DIR):
    os.makedirs(SAVE_DIR)

# Import các module từ project
# Bây giờ, vì 'plugins' đã nằm trong sys.path, ta có thể import trực tiếp các module con bên trong nó
try:
    # Thử import theo cách mà cấu trúc thư mục plugins yêu cầu
    # Cách này giả định 'mining' là một package bên trong 'plugins'
    from mining.model_trainer import ModelTrainer
except ImportError:
    # Fallback: Nếu đang chạy script ngay trong thư mục plugins/mining, 
    # có thể thử import tương đối hoặc import từ thư mục hiện tại nếu sys.path chưa ăn
    try:
        # Thử thêm chính thư mục mining vào path
        sys.path.append(current_dir)
        from model_trainer import ModelTrainer
    except ImportError as e:
        print(f"Error: Could not import ModelTrainer. Sys path is: {sys.path}")
        raise e
# ------------------------------

# Cấu hình style cho biểu đồ
plt.style.use('bmh')

def plot_confusion_matrix(y_true, y_pred_price, current_price, model_name, timeframe):
    """
    Chuyển đổi giá dự báo thành xu hướng Tăng/Giảm để vẽ Confusion Matrix
    """
    # ... (Giữ nguyên logic cũ) ...
    real_trend = (y_true > current_price).astype(int)
    pred_trend = (y_pred_price > current_price).astype(int)
    
    cm = confusion_matrix(real_trend, pred_trend)
    
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Dự báo GIẢM', 'Dự báo TĂNG'],
                yticklabels=['Thực tế GIẢM', 'Thực tế TĂNG'])
    plt.title(f'Confusion Matrix: Trend Prediction ({model_name} - {timeframe})')
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    
    acc = np.mean(real_trend == pred_trend)
    print(f"[{timeframe}] {model_name} Direction Accuracy: {acc*100:.2f}%")
    
    plt.tight_layout()
    plt.savefig(f'{SAVE_DIR}/cm_{model_name.lower()}_{timeframe}.png')
    plt.close()

def plot_predictions(y_true, y_pred, timeframe, model_name):
    """Vẽ biểu đồ so sánh Giá thực vs Dự báo (Zoom 100 điểm cuối)"""
    plt.figure(figsize=(12, 6))
    
    # Lấy 100 điểm cuối
    zoom_true = y_true[-100:]
    zoom_pred = y_pred[-100:]
    
    plt.plot(zoom_true.index, zoom_true.values, label='Thực tế (Actual)', color='black', linewidth=1.5)
    plt.plot(zoom_true.index, zoom_pred, label='Dự báo (Predicted)', color='red', linestyle='--', alpha=0.8)
    
    plt.title(f'Dự báo giá Bitcoin: {model_name} ({timeframe.upper()}) - 100 nến gần nhất')
    plt.xlabel('Thời gian')
    plt.ylabel('Giá (USDT)')
    plt.legend()
    plt.grid(True)
    
    plt.tight_layout()
    plt.savefig(f'{SAVE_DIR}/pred_chart_{model_name.lower()}_{timeframe}.png')
    plt.close()

def plot_feature_importance(model, feature_names, timeframe, model_name):
    """Vẽ mức độ quan trọng của các biến số"""
    if not hasattr(model, 'feature_importances_'):
        return

    importances = model.feature_importances_
    indices = np.argsort(importances)[-15:] # Top 15 features
    
    plt.figure(figsize=(10, 8))
    plt.title(f'Top 15 Feature Importance ({model_name} - {timeframe})')
    plt.barh(range(len(indices)), importances[indices], color='b', align='center')
    plt.yticks(range(len(indices)), [feature_names[i] for i in indices])
    plt.xlabel('Relative Importance')
    
    plt.tight_layout()
    plt.savefig(f'{SAVE_DIR}/feature_imp_{model_name.lower()}_{timeframe}.png')
    plt.close()

def evaluate_pipeline():
    # Khởi tạo Trainer
    # Lưu ý: ModelTrainer trong code cũ có thể dùng đường dẫn cứng '/opt/airflow/...'
    # Bạn cần đảm bảo ModelTrainer cũng sử dụng đường dẫn tương đối hoặc biến môi trường
    # Nếu ModelTrainer hardcode đường dẫn, bạn cần sửa tạm thời hoặc override
    
    # Để an toàn, ta patch đường dẫn model_path ngay tại đây nếu cần
    trainer = ModelTrainer()
    trainer.model_path = SAVE_DIR # Trỏ về thư mục cục bộ
    
    for timeframe in ['4h', '1d']:
        table_name = f'bitcoin_{timeframe}' if timeframe == '4h' else 'bitcoin_daily'
        
        print(f"\n--- Đang đánh giá khung thời gian: {timeframe.upper()} ---")
        
        try:
            # 1. Load Data
            df = trainer.fetch_training_data(table_name)
            data, feature_names = trainer.prepare_regression_features(df)
            
            # 2. Load Models
            xgb_model = joblib.load(f'{SAVE_DIR}/xgb_{timeframe}.pkl')
            rf_model = joblib.load(f'{SAVE_DIR}/rf_{timeframe}.pkl')
            
        except Exception as e:
            print(f"Lỗi load dữ liệu hoặc model ({timeframe}): {e}")
            continue

        # 3. Prepare Test Data
        X = data[feature_names]
        y_true = data['target_next_close']
        current_price = X['close']
        
        split = int(len(X) * 0.9)
        X_test = X.iloc[split:]
        y_test = y_true.iloc[split:]
        current_price_test = current_price.iloc[split:]
        
        # 4. Evaluate XGBoost
        pred_xgb = xgb_model.predict(X_test)
        plot_predictions(y_test, pred_xgb, timeframe, 'XGBoost')
        plot_confusion_matrix(y_test, pred_xgb, current_price_test, 'XGBoost', timeframe)
        plot_feature_importance(xgb_model, feature_names, timeframe, 'XGBoost')
        
        # 5. Evaluate Random Forest
        pred_rf = rf_model.predict(X_test)
        plot_predictions(y_test, pred_rf, timeframe, 'RandomForest')
        plot_confusion_matrix(y_test, pred_rf, current_price_test, 'RandomForest', timeframe)
        plot_feature_importance(rf_model, feature_names, timeframe, 'RandomForest')

        print(f"Đã lưu các biểu đồ vào: {SAVE_DIR}")

if __name__ == "__main__":
    evaluate_pipeline()
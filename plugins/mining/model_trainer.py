import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.cluster import HDBSCAN
import xgboost as xgb
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.preprocessing import StandardScaler
import joblib
import logging
import os
import json
from datetime import datetime
from loaders.supabase_loader import SupabaseLoader

# Import Supabase Client
try:
    from supabase import create_client, Client
except ImportError:
    print("Warning: 'supabase' library not found. Cloud upload will be skipped.")

logger = logging.getLogger(__name__)

class ModelTrainer:
    def __init__(self):
        self.loader = SupabaseLoader()
        self.model_path = '/opt/airflow/plugins/mining/saved_models'
        if not os.path.exists(self.model_path):
            os.makedirs(self.model_path)
            
        # --- CẤU HÌNH SUPABASE STORAGE ---
        self.supabase_url = os.getenv("SUPABASE_URL")
        self.supabase_key = os.getenv("SUPABASE_KEY")
        self.supabase: Client = None
        
        if self.supabase_url and self.supabase_key:
            try:
                self.supabase = create_client(self.supabase_url, self.supabase_key)
                logger.info("Supabase Client initialized for Storage Upload.")
            except Exception as e:
                logger.error(f"Failed to init Supabase Client: {e}")
        else:
            logger.warning("Missing SUPABASE_URL or SUPABASE_KEY. Storage upload disabled.")

    def fetch_training_data(self, table_name):
        logger.info(f"Fetching training data from {table_name}...")
        query = f"SELECT * FROM {table_name} ORDER BY timestamp DESC LIMIT 10000"
        try:
            with self.loader.engine.connect() as conn:
                df = pd.read_sql(query, conn)
            df['timestamp'] = pd.to_datetime(df['timestamp'])
            df.sort_values('timestamp', ascending=True, inplace=True)
            df.set_index('timestamp', inplace=True)
            df.replace([np.inf, -np.inf], np.nan, inplace=True)
            df.dropna(inplace=True)
            return df
        except Exception as e:
            logger.error(f"Error fetching data: {e}")
            raise

    def prepare_regression_features(self, df):
        """Chuẩn bị features và target cho Regression"""
        reg_features = [
            'close', 'log_return', 
            'return_1', 'return_3', 'return_6', 'return_12',
            'close_lag_1', 'close_lag_3', 'close_lag_6', 'close_lag_12',
            'ema12', 'ema26', 'ema50', 'ema200',
            'rsi', 'stochrsi', 'macd', 'macd_signal', 'macd_hist',
            'atr', 'bb_width', 'obv', 'mfi', 'vwap',
            'body', 'upper_wick', 'lower_wick', 'candle_strength',
            'slope_close', 'slope_ema50', 'rolling_std_10', 'rolling_mean_10'
        ]
        
        # ✅ FIX: Chỉ lấy features có trong DataFrame
        available_features = [f for f in reg_features if f in df.columns]
        
        if len(available_features) == 0:
            raise ValueError(f"No regression features found in DataFrame! Available columns: {df.columns.tolist()}")
        
        logger.info(f"Using {len(available_features)}/{len(reg_features)} features for regression")
        
        data_reg = df[available_features].copy()
        
        # --- TẠO TARGET (Close giá tiếp theo) ---
        data_reg['target_next_close'] = df['close'].shift(-1)
        
        # ✅ FIX: Dropna từng bước để debug
        logger.info(f"Before dropna: {len(data_reg)} rows")
        
        # Kiểm tra số lượng NaN
        nan_counts = data_reg.isna().sum()
        high_nan_cols = nan_counts[nan_counts > len(data_reg) * 0.5].index.tolist()
        
        if high_nan_cols:
            logger.warning(f"Columns with >50% NaN: {high_nan_cols}")
            # Drop những cột có quá nhiều NaN
            data_reg = data_reg.drop(columns=high_nan_cols)
            available_features = [f for f in available_features if f not in high_nan_cols]
        
        # Drop rows với NaN
        data_reg.dropna(inplace=True)
        
        logger.info(f"After dropna: {len(data_reg)} rows")
        
        if len(data_reg) == 0:
            raise ValueError(
                "All data was removed after dropna! "
                "This means your features have too many NaN values. "
                "Check your feature calculation pipeline."
            )
        
        return data_reg, available_features

    def upload_file_to_storage(self, local_path, folder_name):
        """Hàm upload 1 file lên Supabase Storage"""
        if not self.supabase:
            return

        file_name = os.path.basename(local_path)
        remote_path = f"{folder_name}/{file_name}"
        
        try:
            with open(local_path, 'rb') as f:
                self.supabase.storage.from_("BitModel").upload(
                    path=remote_path,
                    file=f,
                    file_options={"content-type": "application/octet-stream", "x-upsert": "true"}
                )
            logger.info(f"✅ Uploaded to Cloud: {remote_path}")
        except Exception as e:
            logger.error(f"❌ Upload failed for {file_name}: {e}")

    def save_clusters_locally(self, df, timeframe, cluster_info):
        """
        ✅ LƯU KẾT QUẢ CLUSTER VÀO FILE LOCAL
        Lưu dạng CSV để Streamlit đọc nhanh
        """
        try:
            tf_key = timeframe if timeframe in ['4h', '1h', '15m'] else '1d'
            
            # Tạo DataFrame với cluster info
            cluster_df = df[['cluster']].copy()
            cluster_df['regime_name'] = cluster_df['cluster'].astype(str).map(
                lambda x: cluster_info.get(x, {}).get('name', 'Unknown')
            )
            cluster_df['regime_desc'] = cluster_df['cluster'].astype(str).map(
                lambda x: cluster_info.get(x, {}).get('desc', '')
            )
            
            # Reset index để có timestamp
            cluster_df = cluster_df.reset_index()
            
            # Thêm các cột cần thiết cho visualization
            cluster_df['rsi'] = df['rsi'].values
            cluster_df['volatility'] = df['volatility'].values
            cluster_df['close'] = df['close'].values
            
            # Lưu ra CSV
            csv_path = os.path.join(self.model_path, f'cluster_results_{tf_key}.csv')
            cluster_df.to_csv(csv_path, index=False)
            
            logger.info(f"✅ Saved {len(cluster_df)} cluster results to {csv_path}")
            
            # Lưu summary stats
            summary = {
                'total_rows': len(cluster_df),
                'unique_clusters': int(cluster_df['cluster'].nunique()),
                'cluster_distribution': cluster_df['regime_name'].value_counts().to_dict(),
                'noise_count': int((cluster_df['cluster'] == -1).sum()),
                'last_updated': str(pd.Timestamp.now()),
                'timeframe': tf_key
            }
            
            summary_path = os.path.join(self.model_path, f'cluster_summary_{tf_key}.json')
            with open(summary_path, 'w') as f:
                json.dump(summary, f, indent=2)
            
            logger.info(f"✅ Saved cluster summary to {summary_path}")
            
            return [csv_path, summary_path]
            
        except Exception as e:
            logger.error(f"❌ Failed to save clusters locally: {e}")
            import traceback
            logger.error(traceback.format_exc())
            return []

    def train_pipeline_for_timeframe(self, timeframe, table_name, storage_folder_name=None):
        logger.info(f"=== START TRAINING FOR {timeframe.upper()} ===")
        df = self.fetch_training_data(table_name)
        
        # ✅ Validation: Kiểm tra data đầu vào
        logger.info(f"Fetched {len(df)} rows from {table_name}")
        logger.info(f"Available columns: {df.columns.tolist()}")
        
        if len(df) < 100:
            raise ValueError(f"Not enough data! Only {len(df)} rows. Need at least 100 rows.")
        
        # ✅ Đảm bảo timeframe đúng format cho tên file
        # '4h' → '4h', 'daily' → '1d'
        tf_key = timeframe if timeframe in ['4h', '1h', '15m'] else '1d'
        
        try:
            data, feature_names = self.prepare_regression_features(df)
        except Exception as e:
            logger.error(f"Failed to prepare features: {e}")
            raise
        
        X = data[feature_names]
        y = data['target_next_close']
        
        # Split
        split = int(len(X) * 0.9)
        X_train, X_test = X.iloc[:split], X.iloc[split:]
        y_train, y_test = y.iloc[:split], y.iloc[split:]
        
        # A. Train XGBoost
        model_xgb = xgb.XGBRegressor(
            n_estimators=200, learning_rate=0.05, max_depth=6, 
            objective='reg:squarederror', n_jobs=1, random_state=42
        )
        model_xgb.fit(X_train, y_train)
        
        # B. Train Random Forest
        model_rf = RandomForestRegressor(
            n_estimators=100, max_depth=15, min_samples_split=5, 
            n_jobs=1, random_state=42
        )
        model_rf.fit(X_train, y_train)
        
        # Eval
        mae_xgb = mean_absolute_error(y_test, model_xgb.predict(X_test))
        mae_rf = mean_absolute_error(y_test, model_rf.predict(X_test))
        
        # --- LƯU FILE LOCAL VÀ CHUẨN BỊ UPLOAD ---
        files_to_upload = []
        
        # 1. Models (dùng tf_key thay vì timeframe)
        path_xgb = os.path.join(self.model_path, f'xgb_{tf_key}.pkl')
        path_rf = os.path.join(self.model_path, f'rf_{tf_key}.pkl')
        joblib.dump(model_xgb, path_xgb)
        joblib.dump(model_rf, path_rf)
        files_to_upload.extend([path_xgb, path_rf])
        
        # 2. Metadata
        meta = {
            'mae_xgb': float(mae_xgb),
            'mae_rf': float(mae_rf),
            'feature_names': feature_names,
            'last_trained': str(pd.Timestamp.now())
        }
        path_meta = os.path.join(self.model_path, f'reg_meta_{tf_key}.json')
        with open(path_meta, 'w') as f:
            json.dump(meta, f)
        files_to_upload.append(path_meta)
            
        logger.info(f"[{tf_key}] XGB MAE: {mae_xgb:.2f} | RF MAE: {mae_rf:.2f}")

        # --- CLUSTERING (HDBSCAN) ---
        cluster_features = [
            'log_return', 'volatility', 'ema_gap', 'rsi', 'macd', 'atr',
            'volume_change', 'mfi', 'body', 'upper_wick', 'lower_wick'
        ]
        
        avail_cluster_cols = [c for c in cluster_features if c in df.columns]
        
        if len(avail_cluster_cols) == 0:
            logger.warning("No clustering features available! Skipping clustering.")
            return {
                'mae_xgb': mae_xgb, 
                'mae_rf': mae_rf, 
                'clusters': 0,
                'noise_ratio': 0
            }
        
        logger.info(f"Using {len(avail_cluster_cols)} features for clustering: {avail_cluster_cols}")
        
        X_cluster = df[avail_cluster_cols].copy()
        
        # ✅ Xử lý NaN trong clustering features
        logger.info(f"Clustering data before cleaning: {len(X_cluster)} rows")
        X_cluster.replace([np.inf, -np.inf], np.nan, inplace=True)
        
        # Fill NaN với forward fill, sau đó với 0
        X_cluster.fillna(method='ffill', inplace=True)
        X_cluster.fillna(0, inplace=True)
        
        logger.info(f"Clustering data after cleaning: {len(X_cluster)} rows")
        
        if len(X_cluster) < 50:
            logger.warning(f"Not enough data for clustering: {len(X_cluster)} rows. Skipping.")
            return {
                'mae_xgb': mae_xgb, 
                'mae_rf': mae_rf, 
                'clusters': 0,
                'noise_ratio': 0
            }
        
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_cluster)
        
        hdb = HDBSCAN(
            min_cluster_size=15,
            min_samples=5,
            cluster_selection_epsilon=0.5,
            cluster_selection_method='eom',
            metric='euclidean',
            alpha=0.8
        )
        labels = hdb.fit_predict(X_scaled)
        
        # Lưu Model Clustering (dùng tf_key)
        path_hdb = os.path.join(self.model_path, f'hdbscan_{tf_key}.pkl')
        path_scaler = os.path.join(self.model_path, f'scaler_hdb_{tf_key}.pkl')
        joblib.dump(hdb, path_hdb)
        joblib.dump(scaler, path_scaler)
        files_to_upload.extend([path_hdb, path_scaler])
        
        # Auto-labeling logic
        unique_labels = set(labels)
        cluster_info = {}
        df['cluster'] = labels
        
        for label in unique_labels:
            if label == -1: 
                cluster_info[str(label)] = {
                    'name': 'Nhiễu (Noise)', 
                    'desc': 'Không rõ xu hướng'
                }
                continue
            
            cluster_data = df[df['cluster'] == label]
            avg_rsi = cluster_data['rsi'].mean()
            avg_vol = cluster_data['volatility'].mean()
            avg_return = cluster_data['log_return'].mean()
            count = len(cluster_data)
            
            # Logic phân loại thông minh hơn
            name = "Unknown"
            if avg_rsi > 65 and avg_return > 0:
                name = "Tăng trưởng mạnh"
            elif avg_rsi < 35 and avg_return < 0:
                name = "Giảm sâu"
            elif avg_vol < df['volatility'].quantile(0.3):
                name = "Sideway"
            elif avg_vol > df['volatility'].quantile(0.7):
                name = "Biến động"
            else:
                name = f"Trung tính {label}"
            
            cluster_info[str(label)] = {
                'name': name, 
                'desc': f'RSI: {avg_rsi:.1f}, Vol: {avg_vol:.4f}, Return: {avg_return:.4f}',
                'count': count,
                'avg_rsi': float(avg_rsi),
                'avg_vol': float(avg_vol),
                'avg_return': float(avg_return)
            }
        
        # Lưu metadata clustering
        cluster_meta = {
            'cluster_features': avail_cluster_cols,
            'cluster_labels': cluster_info,
            'n_clusters': len([l for l in unique_labels if l != -1]),
            'noise_count': int((labels == -1).sum()),
            'noise_ratio': float((labels == -1).sum() / len(labels)),
            'last_trained': str(pd.Timestamp.now())
        }

        path_labels = os.path.join(self.model_path, f'hdbscan_labels_{tf_key}.json')
        with open(path_labels, 'w') as f:
            json.dump(cluster_meta, f, indent=2)
        files_to_upload.append(path_labels)
        
        logger.info(f"[{tf_key}] Clusters: {len(unique_labels)} (Noise: {(labels==-1).sum()})")

        # ✅ QUAN TRỌNG: LƯU CLUSTER VÀO FILE LOCAL (thay vì database)
        cluster_files = self.save_clusters_locally(df, tf_key, cluster_info)
        files_to_upload.extend(cluster_files)

        # --- UPLOAD TO CLOUD ---
        if storage_folder_name and self.supabase:
            logger.info(f"Uploading {len(files_to_upload)} files to Supabase Storage...")
            for file_path in files_to_upload:
                self.upload_file_to_storage(file_path, storage_folder_name)

        return {
            'mae_xgb': mae_xgb, 
            'mae_rf': mae_rf, 
            'clusters': len(unique_labels),
            'noise_ratio': cluster_meta['noise_ratio']
        }

    def run_full_training(self):
        current_time_str = datetime.now().strftime('%Y-%m-%d_%H-%M')
        storage_folder_name = f"Model_{current_time_str}"
        
        logger.info(f"Starting Full Training. Cloud Storage Folder: {storage_folder_name}")
        
        m4h = self.train_pipeline_for_timeframe('4h', 'bitcoin_4h', storage_folder_name)
        m1d = self.train_pipeline_for_timeframe('1d', 'bitcoin_daily', storage_folder_name)
        
        return {'4h': m4h, '1d': m1d, 'storage_folder': storage_folder_name}
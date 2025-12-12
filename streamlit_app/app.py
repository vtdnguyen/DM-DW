from datetime import datetime, timedelta
import streamlit as st
import streamlit.components.v1 as components
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from sqlalchemy import create_engine, text
import joblib
import os
import json
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
import requests

# --- 1. CẤU HÌNH TRANG ---
st.set_page_config(
    layout="wide", 
    page_title="Bitcoin AI Dashboard", 
    page_icon="💰",
    initial_sidebar_state="expanded"
)

# --- 2. HÀM XỬ LÝ DATA & MODEL (BACKEND) ---

@st.cache_resource
def get_db_connection():
    user = os.getenv('SUPABASE_USER')
    password = os.getenv('SUPABASE_PASSWORD')
    host = os.getenv('SUPABASE_HOST')
    port = os.getenv('SUPABASE_PORT', '5432')
    db = os.getenv('SUPABASE_DB', 'postgres')
    
    connection_str = f"postgresql+psycopg2://{user}:{password}@{host}:{port}/{db}"
    
    return create_engine(
        connection_str,
        # --- CẤU HÌNH QUAN TRỌNG ĐỂ FIX LỖI SSL ---
        pool_pre_ping=True,      # Kiểm tra kết nối còn sống không trước khi dùng. Nếu chết -> tự tạo cái mới.
        pool_recycle=1800,       # Tự động hủy kết nối sau 30 phút (tránh bị server ngắt trước).
        pool_size=5,             # Giữ tối đa 5 kết nối
        max_overflow=10          # Cho phép tràn thêm 10 kết nối khi cao điểm
    )

@st.cache_data(ttl=300) # Cache 5 phút
def load_data(timeframe, days):
    """
    Load data linh hoạt theo Timeframe
    """
    table_map = {'4h': 'bitcoin_4h', '1d': 'bitcoin_daily'}
    table_name = table_map.get(timeframe, 'bitcoin_daily')
    
    limit = days * 6 if timeframe == '4h' else days
    limit += 100 # Buffer cho indicators
    
    engine = get_db_connection()
    query = f"SELECT * FROM {table_name} ORDER BY timestamp DESC LIMIT {limit}"
    
    with engine.connect() as conn:
        df = pd.read_sql(text(query), conn)
    
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df = df.sort_values('timestamp')
    return df

def get_download_data(timeframe, start_date, end_date):
    """
    Hàm query dữ liệu theo khoảng thời gian để tải xuống
    Lưu ý: Không cache hàm này để đảm bảo lấy đúng range user chọn
    """
    table_map = {'4h': 'bitcoin_4h', '1d': 'bitcoin_daily'}
    table_name = table_map.get(timeframe, 'bitcoin_daily')
    
    engine = get_db_connection()
    
    # Query theo range
    query = text(f"""
        SELECT * FROM {table_name} 
        WHERE timestamp >= :start AND timestamp <= :end 
        ORDER BY timestamp ASC
    """)
    
    with engine.connect() as conn:
        # Convert date sang string format để tránh lỗi param
        df = pd.read_sql(query, conn, params={
            "start": start_date, 
            "end": end_date
        })
        
    return df

def load_models(timeframe):
    """Load XGB, RF, Scaler và Metadata"""
    base_path = '/app/plugins/mining/saved_models'
    tf = timeframe.lower()
    
    models = {}
    try:
        # Kiểm tra file có tồn tại không trước khi load
        if not os.path.exists(f'{base_path}/xgb_{tf}.pkl'):
            st.error(f"❌ File không tồn tại: {base_path}/xgb_{tf}.pkl")
            return None

        models['xgb'] = joblib.load(f'{base_path}/xgb_{tf}.pkl')
        models['rf'] = joblib.load(f'{base_path}/rf_{tf}.pkl')
        models['scaler'] = joblib.load(f'{base_path}/scaler_hdb_{tf}.pkl')
        
        with open(f'{base_path}/reg_meta_{tf}.json', 'r') as f:
            models['reg_meta'] = json.load(f)
            
        with open(f'{base_path}/hdbscan_labels_{tf}.json', 'r') as f:
            models['cluster_meta'] = json.load(f)
            
        return models
    except Exception as e:
        # --- IN LỖI RA MÀN HÌNH ĐỂ DEBUG ---
        st.error(f"🔥 Lỗi khi load model ({timeframe}): {str(e)}")
        return None

def plot_chart(df, timeframe):
    fig = go.Figure()

    # Nến
    fig.add_trace(go.Candlestick(
        x=df['timestamp'], open=df['open'], high=df['high'], low=df['low'], close=df['close'],
        name='Bitcoin', increasing_line_color='#26a69a', decreasing_line_color='#ef5350', showlegend=False
    ))

    # Indicators (Dùng EMA thay vì MA như cấu hình mới)
    if 'ema50' in df.columns:
        fig.add_trace(go.Scatter(x=df['timestamp'], y=df['ema50'], line=dict(color='#f0b90b', width=1), name='EMA50'))
    if 'ema200' in df.columns:
        fig.add_trace(go.Scatter(x=df['timestamp'], y=df['ema200'], line=dict(color='#00f0ff', width=1), name='EMA200'))
    
    # BB
    if 'bb_upper' in df.columns:
        fig.add_trace(go.Scatter(x=df['timestamp'], y=df['bb_upper'], line=dict(color='rgba(0,0,0,0)'), showlegend=False, hoverinfo='skip'))
        fig.add_trace(go.Scatter(x=df['timestamp'], y=df['bb_lower'], fill='tonexty', fillcolor='rgba(255, 255, 255, 0.05)', line=dict(color='rgba(0,0,0,0)'), name='BB', hoverinfo='skip'))

    fig.update_layout(
        template='plotly_dark', 
        plot_bgcolor='#131722', paper_bgcolor='#131722',
        margin=dict(l=10, r=10, t=10, b=10),
        height=600,
        hovermode='x unified', dragmode='pan',
        xaxis_rangeslider_visible=False,
        title=f"Bitcoin Chart ({timeframe.upper()})",
        yaxis=dict(side='right', showgrid=True, gridwidth=1, gridcolor='rgba(255,255,255,0.1)', tickformat=",.1f"),
        xaxis=dict(showgrid=True, gridwidth=1, gridcolor='rgba(255,255,255,0.1)')
    )
    return fig

# --- 3. CUSTOM COMPONENT: REAL-TIME TICKER (HTML/JS) ---
def render_realtime_ticker():
    components.html(
        """
        <!DOCTYPE html>
        <html>
        <head>
            <link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/odometer.js/0.4.8/themes/odometer-theme-default.min.css" />
            <script src="https://cdnjs.cloudflare.com/ajax/libs/odometer.js/0.4.8/odometer.min.js"></script>
            <style>
                * {
                    margin: 0;
                    padding: 0;
                    box-sizing: border-box;
                }

                body {
                    background: #ffffff;
                    font-family: 'Inter', 'Segoe UI', -apple-system, BlinkMacSystemFont, sans-serif;
                    display: flex;
                    align-items: center;
                    justify-content: flex-start;
                    height: 100vh;
                    padding: 0 20px;
                }

                .ticker-container {
                    background: #ffffff;
                    backdrop-filter: none;
                    border: 1px solid #e5e7eb;
                    border-radius: 16px;
                    padding: 20px 40px;
                    box-shadow: 0 2px 8px rgba(0, 0, 0, 0.08);
                    display: flex;
                    align-items: center;
                    gap: 30px;
                    min-width: 900px;
                    width: 100%;
                    max-width: 1400px;
                }

                .price-section {
                    display: flex;
                    flex-direction: column;
                    gap: 8px;
                    flex: 1;
                }

                .symbol-label {
                    display: flex;
                    align-items: center;
                    gap: 8px;
                    font-size: 0.85rem;
                    color: #6b7280;
                    font-weight: 600;
                    letter-spacing: 0.5px;
                    text-transform: uppercase;
                }

                .btc-icon {
                    width: 20px;
                    height: 20px;
                    background: linear-gradient(135deg, #f7931a 0%, #f2a900 100%);
                    border-radius: 50%;
                    display: flex;
                    align-items: center;
                    justify-content: center;
                    font-weight: bold;
                    font-size: 11px;
                    color: white;
                }

                .price-display {
                    display: flex;
                    align-items: baseline;
                    gap: 8px;
                }

                .currency-symbol {
                    font-size: 1.8rem;
                    color: #F0B90B;
                    font-weight: 700;
                }

                .odometer {
                    font-size: 2.8rem;
                    font-weight: 700;
                    line-height: 1;
                    color: #1f2937;
                    letter-spacing: -0.5px;
                }

                .divider {
                    width: 1px;
                    height: 50px;
                    background: linear-gradient(180deg, 
                        rgba(0,0,0,0) 0%, 
                        rgba(0,0,0,0.1) 50%, 
                        rgba(0,0,0,0) 100%);
                }

                .info-section {
                    display: flex;
                    flex-direction: column;
                    gap: 10px;
                }

                .market-stats {
                    display: grid;
                    grid-template-columns: repeat(2, 1fr);
                    gap: 20px;
                    flex: 1;
                }

                .stat-card {
                    display: flex;
                    flex-direction: column;
                    gap: 4px;
                }

                .info-row {
                    display: flex;
                    align-items: center;
                    gap: 8px;
                }

                .info-label {
                    font-size: 0.7rem;
                    color: #6b7280;
                    font-weight: 500;
                    text-transform: uppercase;
                    letter-spacing: 0.5px;
                }

                .info-value {
                    font-size: 1rem;
                    color: #1f2937;
                    font-weight: 600;
                    font-variant-numeric: tabular-nums;
                }

                .change-positive {
                    color: #10b981;
                }

                .change-negative {
                    color: #ef4444;
                }

                .stat-value-large {
                    font-size: 1.1rem;
                    font-weight: 700;
                }

                .price-history {
                    display: flex;
                    flex-direction: column;
                    gap: 8px;
                }

                .history-title {
                    font-size: 0.7rem;
                    color: #6b7280;
                    font-weight: 600;
                    text-transform: uppercase;
                    letter-spacing: 0.5px;
                    margin-bottom: 4px;
                }

                .history-row {
                    display: flex;
                    justify-content: space-between;
                    align-items: center;
                    padding: 6px 12px;
                    background: #f9fafb;
                    border-radius: 6px;
                    gap: 20px;
                }

                .history-period {
                    font-size: 0.8rem;
                    color: #4b5563;
                    font-weight: 500;
                    min-width: 60px;
                }

                .history-change {
                    font-size: 0.85rem;
                    font-weight: 600;
                    font-variant-numeric: tabular-nums;
                }

                .history-percent {
                    font-size: 0.8rem;
                    font-weight: 600;
                    padding: 2px 8px;
                    border-radius: 4px;
                    min-width: 65px;
                    text-align: right;
                }

                .history-percent.positive {
                    color: #10b981;
                    background: #d1fae5;
                }

                .history-percent.negative {
                    color: #ef4444;
                    background: #fee2e2;
                }

                .status-indicator {
                    display: flex;
                    align-items: center;
                    gap: 6px;
                }

                .pulse-dot {
                    width: 8px;
                    height: 8px;
                    background: #10b981;
                    border-radius: 50%;
                    animation: pulse 2s ease-in-out infinite;
                    box-shadow: 0 0 8px rgba(16, 185, 129, 0.6);
                }

                @keyframes pulse {
                    0%, 100% { opacity: 1; transform: scale(1); }
                    50% { opacity: 0.7; transform: scale(1.1); }
                }

                /* Odometer styling */
                .odometer.odometer-auto-theme .odometer-digit .odometer-value {
                    background: transparent !important;
                    color: inherit !important;
                    border: none !important;
                    box-shadow: none !important;
                    padding: 0 !important;
                }
                
                .odometer.odometer-auto-theme {
                    padding: 0 !important;
                    background: transparent !important;
                    border: none !important;
                }

                /* Responsive design */
                @media (max-width: 768px) {
                    .ticker-container {
                        flex-direction: column;
                        gap: 20px;
                        min-width: unset;
                        padding: 20px;
                    }
                    
                    .divider {
                        width: 100%;
                        height: 1px;
                    }
                    
                    .odometer {
                        font-size: 2.2rem;
                    }
                }
            </style>
        </head>
        <body>
            <div class="ticker-container">
                <div class="price-section">
                    <div class="symbol-label">
                        <div class="btc-icon">₿</div>
                        <span>BTC/USDT</span>
                    </div>
                    <div class="price-display">
                        <span class="currency-symbol">$</span>
                        <div id="btc-price" class="odometer">0</div>
                    </div>
                </div>

                <div class="divider"></div>

                <div class="market-stats">
                    <div class="stat-card">
                        <span class="info-label">24h Change</span>
                        <span class="info-value stat-value-large" id="change-24h">--</span>
                    </div>
                    <div class="stat-card">
                        <span class="info-label">24h High</span>
                        <span class="info-value" id="high-24h">--</span>
                    </div>
                    <div class="stat-card">
                        <span class="info-label">24h Low</span>
                        <span class="info-value" id="low-24h">--</span>
                    </div>
                    <div class="stat-card">
                        <span class="info-label">24h Volume</span>
                        <span class="info-value" id="volume-24h">--</span>
                    </div>
                </div>

                <div class="divider"></div>

                <div class="price-history">
                    <div class="history-row">
                        <span class="history-period">30 Days</span>
                        <span class="history-change" id="change-30d">--</span>
                        <span class="history-percent" id="percent-30d">--</span>
                    </div>
                    <div class="history-row">
                        <span class="history-period">60 Days</span>
                        <span class="history-change" id="change-60d">--</span>
                        <span class="history-percent" id="percent-60d">--</span>
                    </div>
                    <div class="history-row">
                        <span class="history-period">90 Days</span>
                        <span class="history-change" id="change-90d">--</span>
                        <span class="history-percent" id="percent-90d">--</span>
                    </div>
                </div>

                <div class="divider"></div>
                
                <div class="info-section">
                    <div class="info-row">
                        <span class="info-label">Time</span>
                        <span class="info-value" id="realtime-clock">--:--:--</span>
                    </div>
                    <div class="info-row">
                        <span class="info-label">Status</span>
                        <div class="status-indicator">
                            <div class="pulse-dot"></div>
                            <span class="info-value">Live</span>
                        </div>
                    </div>
                </div>
            </div>

            <script>
                // Cấu hình Odometer cho hiệu ứng số chạy
                window.odometerOptions = {
                    format: '(,ddd).dd',
                    duration: 800,
                    animation: 'count'
                };

                // 1. Hàm cập nhật đồng hồ (Giữ nguyên)
                function updateClock() {
                    const now = new Date();
                    const timeStr = now.toLocaleTimeString('en-US', { 
                        hour12: false,
                        hour: '2-digit',
                        minute: '2-digit',
                        second: '2-digit'
                    });
                    document.getElementById('realtime-clock').innerText = timeStr;
                }
                setInterval(updateClock, 1000);
                updateClock();

                // 2. Hàm tính toán và hiển thị phần trăm thay đổi
                function updateHistoryRow(periodId, currentPrice, pastPrice) {
                    if (!pastPrice || pastPrice === 0) return;

                    const changeAmount = currentPrice - pastPrice;
                    const changePercent = (changeAmount / pastPrice) * 100;
                    
                    // Cập nhật giá trị thay đổi ($)
                    const changeEl = document.getElementById(`change-${periodId}`);
                    changeEl.textContent = `${changeAmount >= 0 ? '+' : ''}${changeAmount.toLocaleString('en-US', {maximumFractionDigits: 2})}`;
                    changeEl.className = `history-change ${changeAmount >= 0 ? 'change-positive' : 'change-negative'}`;

                    // Cập nhật phần trăm (%)
                    const percentEl = document.getElementById(`percent-${periodId}`);
                    percentEl.textContent = `${changePercent >= 0 ? '+' : ''}${changePercent.toFixed(2)}%`;
                    percentEl.className = `history-percent ${changePercent >= 0 ? 'change-positive' : 'change-negative'}`;
                }

                // 3. Hàm chính để fetch dữ liệu
                async function fetchMarketData() {
                    try {
                        // --- A. Lấy giá hiện tại ---
                        const priceResponse = await fetch('https://api.binance.com/api/v3/ticker/price?symbol=BTCUSDT');
                        const priceData = await priceResponse.json();
                        const currentPrice = parseFloat(priceData.price);
                        
                        // Cập nhật Odometer
                        document.getElementById('btc-price').innerHTML = currentPrice;

                        // --- B. Lấy thống kê 24h (High/Low/Vol) ---
                        const statsResponse = await fetch('https://api.binance.com/api/v3/ticker/24hr?symbol=BTCUSDT');
                        const statsData = await statsResponse.json();
                        
                        // Update 24h UI
                        const priceChange24h = parseFloat(statsData.priceChangePercent);
                        const changeElement = document.getElementById('change-24h');
                        changeElement.textContent = `${priceChange24h >= 0 ? '+' : ''}${priceChange24h.toFixed(2)}%`;
                        changeElement.className = `info-value stat-value-large ${priceChange24h >= 0 ? 'change-positive' : 'change-negative'}`;
                        
                        document.getElementById('high-24h').textContent = parseFloat(statsData.highPrice).toLocaleString('en-US', {minimumFractionDigits: 2});
                        document.getElementById('low-24h').textContent = parseFloat(statsData.lowPrice).toLocaleString('en-US', {minimumFractionDigits: 2});
                        document.getElementById('volume-24h').textContent = `${(parseFloat(statsData.volume)).toFixed(2)} ₿`;

                        // --- C. Lấy dữ liệu lịch sử cho 30, 60, 90 ngày ---
                        // Chúng ta dùng endpoint 'klines' (nến ngày '1d') với limit 100 nến để đủ cover 90 ngày
                        const klinesResponse = await fetch('https://api.binance.com/api/v3/klines?symbol=BTCUSDT&interval=1d&limit=100');
                        const klinesData = await klinesResponse.json(); 
                        // klinesData trả về mảng các mảng. Index [4] là giá đóng cửa (Close Price).
                        // Mảng được sắp xếp từ cũ đến mới (nến cuối cùng là hôm nay).

                        const totalCandles = klinesData.length;
                        
                        // Index 0: Thời gian, 1: Open, 2: High, 3: Low, 4: Close

                        // 30 ngày trước: Lấy nến ở vị trí (Tổng - 1 - 30)
                        if (totalCandles > 30) {
                            const price30d = parseFloat(klinesData[totalCandles - 1 - 30][4]);
                            updateHistoryRow('30d', currentPrice, price30d);
                        }

                        // 60 ngày trước
                        if (totalCandles > 60) {
                            const price60d = parseFloat(klinesData[totalCandles - 1 - 60][4]);
                            updateHistoryRow('60d', currentPrice, price60d);
                        }

                        // 90 ngày trước
                        if (totalCandles > 90) {
                            const price90d = parseFloat(klinesData[totalCandles - 1 - 90][4]);
                            updateHistoryRow('90d', currentPrice, price90d);
                        }

                    } catch (error) {
                        console.error('Failed to fetch market data:', error);
                    }
                }

                // Khởi chạy và lặp lại mỗi 5 giây
                fetchMarketData();
                setInterval(fetchMarketData, 5000);
            </script>
        </body>
        </html>
        """,
        height=120,
    )

# --- 4. UI LAYOUT CHÍNH ---

st.title("🪙 Bitcoin Analytics & AI Prediction DSS")
st.markdown("---")

# A. HIỂN THỊ REAL-TIME TICKER (Đầu trang)
# Thay vì dùng st.metric tĩnh, ta gọi component JS ở đây
render_realtime_ticker()

st.sidebar.header("⚙️ Cấu hình Dữ liệu")

# 1. Chọn Timeframe
selected_tf = st.sidebar.selectbox("Timeframe (Khung thời gian)", ["4h", "1d"], index=0)

# 2. Chọn Số ngày (Slider)
days_to_load = st.sidebar.slider("Zoom (Số ngày)", 7, 365, 30)

# Load data
try:
    full_df = load_data(selected_tf, days_to_load)
    # Cắt đúng số lượng hiển thị
    display_limit = days_to_load * 6 if selected_tf == '4h' else days_to_load
    df = full_df.tail(display_limit).copy()
    latest = df.iloc[-1]
except Exception as e:
    st.error(f"Lỗi data: {e}")
    st.stop()

st.markdown("---")

# C. Tabs Nội dung
tab1, tab2, tab3, tab4 = st.tabs(["📊 Biểu đồ Kỹ thuật (Historical)", "🧠 AI Dự báo (DSS)", "🤖 Chatbot", "📥 Tải dữ liệu"])

# TAB 1: Chart
with tab1:
    fig = plot_chart(df, selected_tf)
    st.plotly_chart(
        fig, 
        use_container_width=True, 
        config={'scrollZoom': True, 'displayModeBar': True, 'displaylogo': False}
    )

# TAB 2: AI Prediction
with tab2:
    models = load_models(selected_tf)
    
    if not models:
        st.warning(f"⚠️ Chưa có Model cho khung {selected_tf}. Hãy chạy Training Pipeline.")
    else:
        # Lấy dữ liệu mới nhất để dự báo
        last_row = full_df.iloc[[-1]].copy()
        
        # Lấy danh sách feature chuẩn từ metadata lúc train
        features = models['reg_meta']['feature_names']
        
        # Kiểm tra xem dữ liệu hiện tại có đủ cột feature không
        missing = [f for f in features if f not in last_row.columns]
        
        if missing:
            st.error(f"Thiếu features trong dữ liệu: {missing}")
        else:
            # 1. PREDICTION COMPARISON (So sánh dự báo)
            st.subheader("⚔️ So sánh Mô hình Dự báo")
            
            # Chuẩn bị input
            input_data = last_row[features]
            
            # Predict
            pred_xgb = models['xgb'].predict(input_data)[0]
            pred_rf = models['rf'].predict(input_data)[0]
            
            # Tính toán độ đồng thuận
            avg_pred = (pred_xgb + pred_rf) / 2
            spread = abs(pred_xgb - pred_rf)
            current_price = latest['close']
            
            # Hiển thị 3 cột
            col_a, col_b, col_c = st.columns(3)
            
            with col_a:
                st.info("🚀 XGBoost (Ngắn hạn)")
                diff_xgb = pred_xgb - current_price
                st.metric(
                    label="Mục tiêu XGB", 
                    value=f"${pred_xgb:,.2f}", 
                    delta=f"{diff_xgb:,.2f}",
                    delta_color="normal"
                )
                st.caption(f"Sai số trung bình (MAE): ±${models['reg_meta']['mae_xgb']:.0f}")
                
            with col_b:
                st.success("🌲 Random Forest (Ổn định)")
                diff_rf = pred_rf - current_price
                st.metric(
                    label="Mục tiêu RF", 
                    value=f"${pred_rf:,.2f}", 
                    delta=f"{diff_rf:,.2f}",
                    delta_color="normal"
                )
                st.caption(f"Sai số trung bình (MAE): ±${models['reg_meta']['mae_rf']:.0f}")
                
            with col_c:
                st.warning("⚖️ Đồng thuận (Consensus)")
                diff_avg = avg_pred - current_price
                st.metric(
                    label="Giá trung bình", 
                    value=f"${avg_pred:,.2f}", 
                    delta=f"{diff_avg:,.2f}",
                    delta_color="normal"
                )
                
                # Thanh hiển thị độ lệch (Spread)
                spread_pct = (spread / current_price) * 100
                spread_text = f"Độ lệch: ${spread:,.0f} ({spread_pct:.2f}%)"
                
                # Logic màu sắc cho thanh progress
                if spread_pct < 1.0:
                    bar_color = "green" # Đồng thuận cao
                elif spread_pct < 3.0:
                    bar_color = "orange" # Trung bình
                else:
                    bar_color = "red" # Bất đồng quan điểm cao
                    
                st.progress(min(100, int(spread_pct * 10)), text=spread_text)

            st.divider()
            
    st.subheader(f"🗺️ Phân tích Cluster & Trạng thái Thị trường ({selected_tf.upper()})")
    import json
    import os
    
    # ✅ ĐỌC DỮ LIỆU TỪ FILE LOCAL thay vì database
    model_path = '/app/plugins/mining/saved_models'
    csv_path = os.path.join(model_path, f'cluster_results_{selected_tf}.csv')
    meta_path = os.path.join(model_path, f'hdbscan_labels_{selected_tf}.json')
    summary_path = os.path.join(model_path, f'cluster_summary_{selected_tf}.json')
    
    # Kiểm tra file tồn tại
    if not os.path.exists(csv_path):
        st.error(f"⚠️ **Chưa có dữ liệu cluster cho {selected_tf}**")
        st.info("💡 Hãy chạy train model để tạo dữ liệu: `python model_trainer.py`")
        
        with st.expander("🔍 Debug Info"):
            st.code(f"Expected file: {csv_path}")
            st.code(f"Files in saved_models:")
            if os.path.exists(model_path):
                files = os.listdir(model_path)
                st.write(files)
            else:
                st.write("saved_models folder not found!")
        st.stop()
    
    # Load dữ liệu cluster từ CSV
    try:
        cluster_df = pd.read_csv(csv_path, parse_dates=['timestamp'])
        cluster_df.set_index('timestamp', inplace=True)
        
        # Load metadata
        cluster_meta = {}
        if os.path.exists(meta_path):
            with open(meta_path, 'r') as f:
                cluster_data = json.load(f)
                cluster_meta = cluster_data.get('cluster_labels', {})
        
        # Load summary
        summary_info = {}
        if os.path.exists(summary_path):
            with open(summary_path, 'r') as f:
                summary_info = json.load(f)
        
        st.caption(f"📅 Dữ liệu cập nhật: {summary_info.get('last_updated', 'N/A')}")
        
    except Exception as e:
        st.error(f"❌ Lỗi đọc dữ liệu: {e}")
        st.stop()
    
    # Lấy 1000 nến cuối
    plot_df = cluster_df.tail(1000).copy()
    
    if len(plot_df) == 0:
        st.warning("Không có dữ liệu để hiển thị")
        st.stop()
    
    # Lấy thông tin hiện tại
    last_row = plot_df.iloc[-1]
    current_regime = last_row['regime_name']
    current_desc = last_row.get('regime_desc', '')
    curr_rsi = last_row['rsi']
    curr_vol = last_row['volatility']
    curr_price = last_row['close']
    
    # Màu sắc
    color_map = {
        "Tăng trưởng mạnh": "#00CC96",
        "Giảm sâu": "#EF553B",
        "Sideway": "#636EFA",
        "Biến động": "#FFA15A",
        "Nhiễu (Noise)": "#B6E880"
    }
    
    # ==================== CARD TRẠNG THÁI HIỆN TẠI ====================
    col1, col2, col3 = st.columns([2, 1, 1])
    
    with col1:
        if "Tăng" in current_regime:
            bg_color, border_color, icon = "#0a3d2e", "#00CC96", "📈"
        elif "Giảm" in current_regime:
            bg_color, border_color, icon = "#3d0a0a", "#EF553B", "📉"
        elif "Sideway" in current_regime:
            bg_color, border_color, icon = "#1a2a3d", "#636EFA", "↔️"
        elif "Biến động" in current_regime:
            bg_color, border_color, icon = "#3d2a0a", "#FFA15A", "⚡"
        else:
            bg_color, border_color, icon = "#2a2a2a", "#888888", "❓"
        
        st.markdown(f"""
        <div style="
            background: linear-gradient(135deg, {bg_color} 0%, #131722 100%);
            border-left: 5px solid {border_color};
            border-radius: 10px;
            padding: 20px;
            margin-bottom: 20px;
            box-shadow: 0 4px 6px rgba(0,0,0,0.3);
        ">
            <h2 style="color: {border_color}; margin: 0; font-size: 24px;">{icon} {current_regime}</h2>
            <p style="color: #aaa; margin: 10px 0 0 0; font-size: 14px;">{current_desc}</p>
            <p style="color: white; margin: 15px 0 0 0; font-size: 18px;">
                <strong>Giá:</strong> ${curr_price:,.2f}
            </p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        rsi_color = "#00CC96" if curr_rsi > 50 else "#EF553B"
        rsi_status = "Quá mua 🔥" if curr_rsi > 70 else ("Quá bán 🧊" if curr_rsi < 30 else "Trung tính")
        rsi_bg = "#3d0a0a" if curr_rsi > 70 else ("#0a3d2e" if curr_rsi < 30 else "#1a1a2e")
        
        st.markdown(f"""
        <div style="background: {rsi_bg}; border: 2px solid {rsi_color}; border-radius: 10px; padding: 15px; text-align: center;">
            <p style="color: #aaa; margin: 0; font-size: 12px;">RSI</p>
            <h1 style="color: {rsi_color}; margin: 5px 0;">{curr_rsi:.1f}</h1>
            <p style="color: white; margin: 0; font-size: 11px;">{rsi_status}</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        avg_vol = plot_df['volatility'].mean()
        vol_ratio = curr_vol / avg_vol
        vol_status = "Cao ⚡" if vol_ratio > 1.5 else ("Thấp 😴" if vol_ratio < 0.7 else "Bình thường")
        vol_color = "#EF553B" if vol_ratio > 1.5 else ("#636EFA" if vol_ratio < 0.7 else "#FFA15A")
        vol_bg = "#3d0a0a" if vol_ratio > 1.5 else "#1a1a2e"
        
        st.markdown(f"""
        <div style="background: {vol_bg}; border: 2px solid {vol_color}; border-radius: 10px; padding: 15px; text-align: center;">
            <p style="color: #aaa; margin: 0; font-size: 12px;">Biến động</p>
            <h1 style="color: {vol_color}; margin: 5px 0;">{vol_ratio:.1f}x</h1>
            <p style="color: white; margin: 0; font-size: 11px;">{vol_status}</p>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    # ==================== SUB-TABS ====================
    subtab1, subtab2, subtab3 = st.tabs(["🗺️ Bản đồ", "📊 Phân bố", "📈 Lịch sử"])
    
    # ==================== SUB-TAB 1: BẢN ĐỒ ====================
    with subtab1:
        display_df = plot_df.tail(500).copy()
        
        fig_2d = go.Figure()
        
        # Vẽ từng regime
        for regime in display_df['regime_name'].unique():
            if pd.isna(regime):
                continue
            regime_data = display_df[display_df['regime_name'] == regime]
            regime_color = color_map.get(regime, '#888888')
            
            fig_2d.add_trace(go.Scatter(
                x=regime_data['rsi'],
                y=regime_data['volatility'],
                mode='markers',
                name=regime,
                marker=dict(size=6, color=regime_color, opacity=0.5, line=dict(width=0)),
                hovertemplate=f"<b>{regime}</b><br>RSI: %{{x:.1f}}<br>Vol: %{{y:.4f}}<br>Giá: $%{{customdata[0]:,.2f}}<extra></extra>",
                customdata=regime_data[['close']].values
            ))
        
        # Vị trí hiện tại
        fig_2d.add_trace(go.Scatter(
            x=[curr_rsi], y=[curr_vol],
            mode='markers+text',
            marker=dict(size=30, color='yellow', symbol='star', line=dict(width=3, color='black')),
            name='HIỆN TẠI',
            text=['📍'], textposition="middle center", textfont=dict(size=20),
            hovertemplate=f"<b>HIỆN TẠI</b><br>RSI: {curr_rsi:.1f}<br>Vol: {curr_vol:.4f}<br>Giá: ${curr_price:,.2f}<br>{current_regime}<extra></extra>"
        ))
        
        # Đường tham chiếu
        fig_2d.add_hline(y=avg_vol, line_dash="dash", line_color="rgba(128,128,128,0.3)", annotation_text="Vol TB", annotation_position="right")
        fig_2d.add_vline(x=70, line_dash="dash", line_color="rgba(0,204,150,0.3)", annotation_text="Quá mua", annotation_position="top")
        fig_2d.add_vline(x=30, line_dash="dash", line_color="rgba(239,85,59,0.3)", annotation_text="Quá bán", annotation_position="bottom")
        fig_2d.add_vline(x=50, line_dash="dot", line_color="rgba(128,128,128,0.2)")
        
        # Vùng nền
        fig_2d.add_shape(type="rect", x0=70, x1=100, y0=0, y1=display_df['volatility'].max(), fillcolor="rgba(0,204,150,0.05)", line_width=0)
        fig_2d.add_shape(type="rect", x0=0, x1=30, y0=0, y1=display_df['volatility'].max(), fillcolor="rgba(239,85,59,0.05)", line_width=0)
        
        fig_2d.update_layout(
            paper_bgcolor='#0e1117', plot_bgcolor='#1a1d29',
            font=dict(color='white', size=12),
            xaxis=dict(title='RSI', gridcolor='#2a2e3a', range=[0, 100]),
            yaxis=dict(title='Volatility', gridcolor='#2a2e3a'),
            height=500,
            legend=dict(bgcolor='rgba(26,29,41,0.8)', bordercolor='#3a3e4a', borderwidth=1),
            hovermode='closest'
        )
        
        st.plotly_chart(fig_2d, use_container_width=True)
        st.caption("💡 **Ngôi sao vàng** = Vị trí hiện tại | **Trục X** = RSI (0-100) | **Trục Y** = Độ biến động")
    
    # ==================== SUB-TAB 2: PHÂN BỐ ====================
    with subtab2:
        cluster_counts = plot_df['regime_name'].value_counts()
        
        if len(cluster_counts) == 0:
            st.warning("Không có dữ liệu cluster để hiển thị")
        else:
            pie_colors = [color_map.get(name, '#888888') for name in cluster_counts.index]
            
            fig_pie = go.Figure(data=[go.Pie(
                labels=cluster_counts.index,
                values=cluster_counts.values,
                hole=0.4,
                marker=dict(colors=pie_colors),
                textinfo='label+percent',
                textfont=dict(size=13),
                hovertemplate="<b>%{label}</b><br>Số nến: %{value}<br>Tỷ lệ: %{percent}<extra></extra>"
            )])
            
            fig_pie.update_layout(
                paper_bgcolor='#0e1117', plot_bgcolor='#0e1117',
                font=dict(color='white'), height=400,
                showlegend=True,
                legend=dict(orientation="h", yanchor="bottom", y=-0.2, xanchor="center", x=0.5)
            )
            
            col1, col2 = st.columns([1, 1])
            
            with col1:
                st.plotly_chart(fig_pie, use_container_width=True)
            
            with col2:
                st.markdown("### 📋 Chi tiết Cluster")
                for regime_name in cluster_counts.index:
                    if pd.isna(regime_name):
                        continue
                    regime_data = plot_df[plot_df['regime_name'] == regime_name]
                    count = len(regime_data)
                    pct = (count / len(plot_df) * 100)
                    
                    cluster_id = regime_data.iloc[0]['cluster'] if 'cluster' in regime_data.columns else None
                    desc = cluster_meta.get(str(cluster_id), {}).get('desc', '') if cluster_id is not None else ''
                    color = color_map.get(regime_name, '#888888')
                    
                    st.markdown(f"""
                    <div style="background: rgba(26,29,41,0.5); border-left: 4px solid {color}; padding: 10px; margin-bottom: 10px; border-radius: 5px;">
                        <strong style="color: {color};">{regime_name}</strong><br>
                        <small style="color: #aaa;">{desc}</small><br>
                        <small style="color: #666;">Số nến: {count} ({pct:.1f}%)</small>
                    </div>
                    """, unsafe_allow_html=True)
    
    # ==================== SUB-TAB 3: LỊCH SỬ ====================
    with subtab3:
        transitions = plot_df.copy()
        transitions['cluster_change'] = transitions['cluster'].ne(transitions['cluster'].shift())
        transition_points = transitions[transitions['cluster_change']].tail(20)
        
        if len(transition_points) > 0:
            fig_transitions = go.Figure()
            
            # Giá
            fig_transitions.add_trace(go.Scatter(
                x=plot_df.index, y=plot_df['close'],
                mode='lines', name='Giá BTC',
                line=dict(color='#636EFA', width=2)
            ))
            
            # Điểm chuyển đổi
            for idx, row in transition_points.iterrows():
                regime = row['regime_name']
                color = color_map.get(regime, '#888888')
                fig_transitions.add_trace(go.Scatter(
                    x=[idx], y=[row['close']],
                    mode='markers',
                    marker=dict(size=12, color=color, symbol='diamond', line=dict(width=2, color='white')),
                    name=regime, showlegend=False,
                    hovertemplate=f"<b>{regime}</b><br>Giá: ${row['close']:,.2f}<br>%{{x}}<extra></extra>"
                ))
            
            fig_transitions.update_layout(
                paper_bgcolor='#0e1117', plot_bgcolor='#1a1d29',
                font=dict(color='white'),
                xaxis=dict(title='Thời gian', gridcolor='#2a2e3a'),
                yaxis=dict(title='Giá ($)', gridcolor='#2a2e3a'),
                height=450, hovermode='x unified'
            )
            
            st.plotly_chart(fig_transitions, use_container_width=True)
            st.caption(f"🔄 **{len(transition_points)}** lần chuyển đổi trong 1000 nến gần nhất")
            
            with st.expander("📋 Bảng chi tiết"):
                display_transitions = transition_points[['close', 'regime_name', 'rsi', 'volatility']].tail(10)
                display_transitions.columns = ['Giá', 'Trạng thái', 'RSI', 'Volatility']
                st.dataframe(display_transitions.style.format({
                    'Giá': '${:,.2f}', 'RSI': '{:.1f}', 'Volatility': '{:.4f}'
                }), use_container_width=True)
        else:
            st.info("Chưa phát hiện điểm chuyển đổi nào")
    
    # ==================== THỐNG KÊ CUỐI ====================
    st.markdown("---")
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        n_clusters = summary_info.get('unique_clusters', plot_df['cluster'].nunique())
        st.metric("Số Cluster", n_clusters)
    with col2:
        noise_count = summary_info.get('noise_count', (plot_df['cluster'] == -1).sum())
        st.metric("Noise", f"{noise_count} nến")
    with col3:
        noise_ratio = (noise_count / len(plot_df) * 100) if len(plot_df) > 0 else 0
        st.metric("Tỷ lệ Noise", f"{noise_ratio:.1f}%")
    with col4:
        regime_counts = plot_df['regime_name'].value_counts()
        most_common = regime_counts.index[0] if len(regime_counts) > 0 else "N/A"
        st.metric("Phổ biến nhất", most_common)
# --- TAB 3: AI ADVISOR ---
# --- TAB 3: AI ADVISOR (STREAMING VERSION) ---


with tab3:
    st.subheader(f"💬 Trợ lý ảo Crypto")
    
    if "messages" not in st.session_state:
        st.session_state.messages = []

    chat_container = st.container()
    with chat_container:
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])

    with st.form(key="chat_form", clear_on_submit=True):
        cols = st.columns([0.85, 0.15])
        with cols[0]:
            user_in = st.text_input("Nội dung", placeholder="Ví dụ: Phân tích dòng tiền và xu hướng MACD?", label_visibility="collapsed")
        with cols[1]:
            submit = st.form_submit_button("Gửi")

    if submit and user_in:
        # 1. Hiển thị câu hỏi người dùng ngay lập tức
        st.session_state.messages.append({"role": "user", "content": user_in})
        with chat_container:
            with st.chat_message("user"): st.markdown(user_in)
            
            with st.chat_message("assistant"):
                # Không dùng st.empty() nữa, st.write_stream sẽ tự lo việc hiển thị
                
                try:
                    models = load_models(selected_tf)
                    if models:
                        # --- 1. LẤY DỮ LIỆU CHUYÊN SÂU ---
                        # Lấy dòng cuối (Latest) và dòng trước đó (Previous) để so sánh xu hướng
                        latest_data = full_df.iloc[-1]
                        prev_data = full_df.iloc[-2] 
                        
                        # Lấy các thông số Prediction (Giữ nguyên)
                        lr_df = full_df.iloc[[-1]].copy()
                        fts = models['reg_meta']['feature_names']
                        p_xgb = models['xgb'].predict(lr_df[fts])[0]
                        p_rf = models['rf'].predict(lr_df[fts])[0]
                        
                        # Xác định Trend ngắn hạn (Price vs EMA)
                        trend_50 = "BULLISH" if latest_data['close'] > latest_data['ema50'] else "BEARISH"
                        trend_200 = "BULLISH" if latest_data['close'] > latest_data['ema200'] else "BEARISH"
                        
                        
                        system_prompt = f"""
                        Role: Expert Crypto Technical Analyst (20 years experience).
                        Objective: Analyze the provided Market Data deeply and answer the user question.
                        
                        === MARKET CONTEXT ({selected_tf.upper()}) ===
                        
                        1. PRICE ACTION & TREND:
                           - Current Price: ${latest_data['close']:,.2f}
                           - Change: {latest_data['return_1']*100:.2f}% (vs previous candle)
                           - Trend (EMA50): {trend_50} | Trend (EMA200): {trend_200}
                           - Candle Body: {latest_data.get('body', 0):.1f} | Wick Upper: {latest_data.get('upper_wick', 0):.1f}
                        
                        2. MOMENTUM & OSCILLATORS:
                           - RSI (14): {latest_data['rsi']:.1f} (Neutral: 30-70)
                           - StochRSI: {latest_data.get('stochrsi', 0):.2f}
                           - MACD Line: {latest_data.get('macd', 0):.1f} | Signal: {latest_data.get('macd_signal', 0):.1f}
                           - MACD Histogram: {latest_data.get('macd_hist', 0):.1f} (Prev: {prev_data.get('macd_hist', 0):.1f})
                             -> Note: Increasing Histogram means strengthening momentum.
                        
                        3. VOLATILITY & VOLUME (Money Flow):
                           - Bollinger Bands: Price is at {(latest_data['close'] - latest_data.get('bb_lower',0))/(latest_data.get('bb_upper',1) - latest_data.get('bb_lower',1))*100:.0f}% of the band.
                           - BB Width (Squeeze): {latest_data.get('bb_width', 0):.4f}
                           - Volume: {latest_data['volume']:,.0f} (Change: {latest_data.get('volume_change', 0)*100:.1f}%)
                           - MFI (Money Flow): {latest_data.get('mfi', 50):.1f}
                           - OBV Trend: {latest_data.get('obv', 0):.0f}
                        
                        4. AI PREDICTIVE MODELS (Next Candle):
                           - XGBoost (Aggressive): ${p_xgb:,.0f}
                           - Random Forest (Conservative): ${p_rf:,.0f}
                           - Spread (Uncertainty): ${abs(p_xgb - p_rf):,.0f}
                        
                        5. MARKET STATE (Clustering):
                           - Cluster Group: {latest_data.get('cluster', 'N/A')} (Based on Volatility & Returns)
                        
                        === INSTRUCTIONS ===
                        - Use the data above to support your arguments.
                        - Only give user predictions when asked.
                        - Provide clear reasoning for your analysis.
                        - Look for confluences (e.g., RSI oversold + Support + Bullish MACD).
                        - Analyze the Volume/MFI to confirm the trend strength.
                        - Compare AI predictions with current trend.
                        - Answer in VIETNAMESE (Tiếng Việt). Keep it professional, logical, and concise.
                        
                        User Question: {user_in}
                        """
                        
                        # Hàm Generator để nhận và nhả từng từ
                        def stream_response():
                            payload = {
                                "model": "qwen2.5:7b", 
                                "prompt": system_prompt, 
                                # 1. Bật chế độ stream
                                "stream": True, 
                                "options": { "num_ctx": 4096, "temperature": 0.3 }
                            }
                            
                            # 2. Gọi request với stream=True
                            with requests.post("http://ollama:11434/api/generate", json=payload, stream=True, timeout=120) as r:
                                r.raise_for_status()
                                # 3. Đọc từng dòng dữ liệu trả về
                                for line in r.iter_lines():
                                    if line:
                                        # Parse JSON từng dòng
                                        body = json.loads(line)
                                        # Lấy mảnh chữ (token) và yield ra
                                        if "response" in body:
                                            yield body["response"]

                        # 4. Streamlit tự động vẽ hiệu ứng gõ chữ từ Generator
                        full_response = st.write_stream(stream_response())
                        
                        # 5. Lưu câu trả lời đầy đủ vào lịch sử sau khi stream xong
                        st.session_state.messages.append({"role": "assistant", "content": full_response})
                            
                    else:
                        st.error("⚠️ Chưa load được Model.")
                        
                except Exception as e:
                    st.error(f"❌ Lỗi hệ thống: {str(e)}")

with tab4:
    st.subheader("📥 Tải xuống Dữ liệu Lịch sử")
    st.markdown("Chọn khung thời gian và khoảng ngày để xuất dữ liệu ra file CSV.")
    
    # 1. Bộ lọc tải xuống
    c1, c2, c3 = st.columns(3)
    with c1:
        dl_timeframe = st.selectbox("Chọn Timeframe", ["4h", "1d"], index=0, key="dl_tf")
    with c2:
        # Mặc định lấy 30 ngày gần nhất
        today = datetime.now().date()
        start_date = st.date_input("Từ ngày", value=today - timedelta(days=30))
    with c3:
        end_date = st.date_input("Đến ngày", value=today)
    
    # 2. Xử lý Logic
    if start_date > end_date:
        st.error("Ngày bắt đầu phải nhỏ hơn ngày kết thúc!")
    else:
        if st.button("🔍 Xem trước & Tải xuống"):
            with st.spinner("Đang truy vấn Database..."):
                try:
                    # Gọi hàm get_download_data (mới thêm)
                    dl_df = get_download_data(dl_timeframe, start_date, end_date)
                    
                    if dl_df.empty:
                        st.warning("Không tìm thấy dữ liệu trong khoảng thời gian này.")
                    else:
                        st.success(f"Tìm thấy {len(dl_df)} bản ghi.")
                        
                        # Xem trước 5 dòng đầu
                        st.write("Dữ liệu xem trước (5 dòng đầu):")
                        st.dataframe(dl_df.head())
                        
                        # Nút Download CSV
                        csv = dl_df.to_csv(index=False).encode('utf-8')
                        file_name = f"bitcoin_{dl_timeframe}_{start_date}_{end_date}.csv"
                        
                        st.download_button(
                            label="📥 Tải file CSV",
                            data=csv,
                            file_name=file_name,
                            mime='text/csv',
                            type='primary' # Nút màu nổi bật
                        )
                        
                except Exception as e:
                    st.error(f"Lỗi truy vấn: {e}")
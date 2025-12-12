import requests
import json
import logging

logger = logging.getLogger(__name__)

class AIAssistant:
    def __init__(self, model_name="llama3.2"):
        # Hostname 'ollama' là tên service trong docker-compose
        self.api_url = "http://ollama:11434/api/generate"
        self.model = model_name

    def generate_analysis(self, user_question, market_data):
        """
        Gửi dữ liệu + câu hỏi sang Ollama để phân tích
        """
        # 1. Tạo Context (Dữ liệu nền cho AI)
        context_prompt = f"""
        Bạn là một Chuyên gia Phân tích Tài chính Crypto AI chuyên nghiệp, ngắn gọn và sắc sảo.
        Dưới đây là dữ liệu thị trường Bitcoin (BTC/USDT) mới nhất từ hệ thống Data Warehouse của chúng tôi:

        --- DỮ LIỆU THỊ TRƯỜNG THỰC TẾ ---
        - Ngày: {market_data['date']}
        - Giá hiện tại: ${market_data['price']:,.2f}
        - Xu hướng biến động (24h): {market_data['change_percent']:.2f}%
        - Chỉ số RSI (14): {market_data['rsi']:.2f} (Trên 70 là Quá mua, Dưới 30 là Quá bán)
        - Trạng thái thị trường (AI Cluster): {market_data['cluster_name']} ({market_data['cluster_desc']})
        - Dự báo giá ngày mai (AI Predict): ${market_data['predicted_price']:,.2f}
        -----------------------------------

        Nhiệm vụ của bạn:
        1. Trả lời câu hỏi của người dùng dựa trên dữ liệu trên.
        2. Đưa ra nhận định rủi ro (Nên Mua/Bán/Hold) nhưng phải có tuyên bố miễn trừ trách nhiệm.
        3. Trả lời bằng Tiếng Việt, văn phong chuyên gia, dùng Markdown để trình bày đẹp.

        Câu hỏi người dùng: "{user_question}"
        """

        # 2. Payload gửi đi
        payload = {
            "model": self.model,
            "prompt": context_prompt,
            "stream": True # Trả về 1 lần cho nhanh, nếu muốn hiệu ứng gõ chữ thì để True (phức tạp hơn)
        }

        try:
            # 3. Gọi API Ollama
            response = requests.post(self.api_url, json=payload, timeout=60)
            response.raise_for_status()
            result = response.json()
            return result['response']
        except Exception as e:
            return f"❌ Lỗi kết nối AI: {str(e)}. Hãy chắc chắn container 'ollama' đang chạy."
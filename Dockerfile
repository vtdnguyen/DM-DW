FROM apache/airflow:2.7.3-python3.11

USER airflow

# Copy file requirements vào bên trong container
COPY requirements.txt /requirements.txt

# Cài đặt các thư viện
RUN pip install --no-cache-dir -r /requirements.txt
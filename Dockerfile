FROM python:3.9-slim

# 設置工作目錄
WORKDIR /app

# 安裝系統依賴
RUN apt-get update && apt-get install -y \
    libsndfile1 \
    ffmpeg \
    curl \
    && rm -rf /var/lib/apt/lists/*

# 複製 requirements.txt 並安裝 Python 依賴
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 複製應用程式文件（包括 Firebase 憑證）
COPY . .

# 創建模型目錄
RUN mkdir -p /app/models

# 設置環境變數
ENV PORT=8080
ENV PYTHONUNBUFFERED=1
ENV MODEL_BUCKET=project-dysphagia.appspot.com

# 暴露端口
EXPOSE 8080

# 啟動命令
CMD ["python", "Modified_Cloud_Run_Service.py"]
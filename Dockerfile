FROM python:3.11-slim

WORKDIR /app

# 安装 ffmpeg（Whisper 依赖）
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg && \
    rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# 预下载 Whisper tiny 模型
RUN python3 -c "import whisper; whisper.load_model('tiny')"

EXPOSE 8080

CMD ["python3", "app.py"]

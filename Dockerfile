FROM python:3.11-slim

# ffmpeg 负责转换音频格式，libsndfile1 是分析音频要用的
RUN apt-get update && apt-get install -y --no-install-recommends \
        ffmpeg libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt
COPY . ./

# 录音基线和记录都存这里，部署时把「持久卷」挂到这个位置
ENV DATA=/app/data
RUN mkdir -p /app/data

EXPOSE 8020
CMD ["sh", "-c", "uvicorn server:app --host 0.0.0.0 --port ${PORT:-8020}"]

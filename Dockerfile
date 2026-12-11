# CPU inference + Streamlit GUI.
#   docker build -t plate-reader .
#   docker run --rm -p 8501:8501 -v "$PWD/weights:/app/weights" plate-reader
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install -r requirements.txt

COPY config.yaml ./
COPY src ./src
COPY app ./app
COPY scripts ./scripts
COPY weights ./weights
RUN python scripts/download_font.py || echo "font download failed: Chinese characters will render as boxes"

EXPOSE 8501
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')"
CMD ["streamlit", "run", "app/app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]

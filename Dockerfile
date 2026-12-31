# CPU image for the product: REST API (default) or the operator console.
#   docker build -t plate-reader .
#   docker compose up            # API on :8000, console on :8501, shared event store in a volume
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    PLATE_DB_PATH=/data/plate_events.sqlite3 PLATE_VERIFY_WEIGHTS=1 PLATE_REQUIRE_LOGIN=1
WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt requirements.lock ./
RUN pip install -c requirements.lock torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install -c requirements.lock -r requirements.txt

COPY config.yaml ./
COPY .streamlit ./.streamlit
COPY src ./src
COPY app ./app
COPY scripts ./scripts
COPY weights ./weights
COPY reports/results ./reports/results
RUN python scripts/download_font.py || echo "font download failed: Chinese characters will render as boxes"

# run as an unprivileged user; /data holds the event store (mount a volume there)
RUN useradd --create-home --uid 10001 plate && mkdir -p /data && chown plate /data
USER plate
VOLUME ["/data"]

EXPOSE 8000 8501
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/healthz')"
CMD ["uvicorn", "src.service.api:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", "--no-access-log"]

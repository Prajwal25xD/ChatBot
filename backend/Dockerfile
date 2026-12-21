FROM python:3.12-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    MODEL_CACHE_DIR=/app/.model_cache STORAGE_DIR=/app/storage EVALUATION_DIR=/app/evaluation
COPY requirements.txt .
# CPU build of torch keeps the image small; swap the index URL for a CUDA build.
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install -r requirements.txt
COPY app ./app
RUN useradd --create-home rag && mkdir -p /app/storage /app/.model_cache && chown -R rag /app
USER rag
EXPOSE 8010
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8010"]

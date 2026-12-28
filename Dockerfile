FROM python:3.11-slim

# Non-root user required by Hugging Face Spaces (UID 1000)
RUN useradd -m -u 1000 user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    SAFETY_AUTH_REQUIRE_API_KEY=false

WORKDIR $HOME/app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY --chown=user:user . .

RUN mkdir -p data/logs data/models logs && \
    chown -R user:user data logs

USER user

# Cache SentenceTransformer + ONNX DeBERTa prompt-injection model and precompute FAISS embeddings
RUN python scripts/download_models.py && \
    python scripts/build_embeddings.py

EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:7860/health', timeout=3)" || exit 1

CMD ["uvicorn", "api.server:app", "--host", "0.0.0.0", "--port", "7860"]

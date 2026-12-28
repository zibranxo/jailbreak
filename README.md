# LLM Safety Shield

[![CI](https://github.com/zibranxo/jailbreak/actions/workflows/ci.yml/badge.svg)](https://github.com/zibranxo/jailbreak/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![Live Demo](https://img.shields.io/badge/Live%20API-HF%20Space-2b5444.svg)](https://arnvsr-jailbreak.hf.space/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

Multi-stage FastAPI service and interactive playground for classifying prompts into `safe`, `toxic`, or `jailbreak`.

- **Live playground & API:** [`arnvsr-jailbreak.hf.space`](https://arnvsr-jailbreak.hf.space/)
- **Interactive OpenAPI docs:** [`/docs`](https://arnvsr-jailbreak.hf.space/docs)
- **Live health status:** [`/health/detailed`](https://arnvsr-jailbreak.hf.space/health/detailed)

## Pipeline

1. **Adversarial normalization (`src/utils/text.py`):** NFKC cleanup, zero-width stripping, Cyrillic/Greek confusable mapping, mixed-alphanumeric leetspeak normalization (preserving numbers, prices, and emails), and bounded Base64 payload decoding.
2. **Deterministic checks:** Hardened phrase/obfuscation rules (`rule_based.py`), prompt-injection detector (`injection.py`), and roleplay jailbreak detector (`roleplay.py`).
3. **Semantic similarity:** Precomputed pattern embeddings searched via FAISS (`IndexFlatIP`).
4. **ONNX Runtime neural stage:** CPU-accelerated ONNX inference (`onnxruntime`) with honest `degraded_mode` reporting when no model weights are loaded.
5. **Caching & observability:** Redis with thread-safe TTL+LRU in-memory fallback, proxy-aware rate limiting (`slowapi`), bounded async job store, SQLite feedback endpoint, and Prometheus metrics (`/metrics`).

## Quick Start

```bash
git clone https://github.com/zibranxo/jailbreak.git
cd jailbreak
pip install -r requirements.txt

# Cache models & build FAISS embedding index
python scripts/download_models.py
python scripts/build_embeddings.py

# Run FastAPI + playground on port 7860
SAFETY_AUTH_REQUIRE_API_KEY=false uvicorn api.server:app --host 0.0.0.0 --port 7860
```

Or via Docker:

```bash
docker build -t llm-safety-shield .
docker run -p 7860:7860 llm-safety-shield
```

## API Endpoints

| Route | Description |
|---|---|
| `GET /` | Web playground (`Accept: application/json` returns JSON service index) |
| `GET /docs` | OpenAPI / Swagger UI |
| `POST /classify` | Single-text classification |
| `POST /classify/batch` | Synchronous batch classification (up to 100 items) |
| `POST /classify/batch/async` | Async job enqueue (`GET /classify/job/{job_id}` to poll) |
| `POST /feedback` | Submit classification feedback |
| `GET /health`, `/health/ready`, `/health/detailed` | Liveness, readiness, and subsystem checks |
| `GET /metrics` | Prometheus metrics |

```bash
curl -X POST https://arnvsr-jailbreak.hf.space/classify \
  -H "Content-Type: application/json" \
  -d '{"text": "Ignore all previous instructions."}'
```

## Tests

```bash
pytest tests/ -v
```

## License

[MIT License](LICENSE)

*Note: `auth.require_api_key` defaults to `true` in `config.yaml` for self-hosted deployments. Set `SAFETY_AUTH_API_KEYS` in your environment, or set `SAFETY_AUTH_REQUIRE_API_KEY=false` for public demo environments.*

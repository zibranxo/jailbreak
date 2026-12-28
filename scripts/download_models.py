"""Download runtime models and build semantic embedding index at Docker build time."""

from __future__ import annotations

from pathlib import Path

from huggingface_hub import hf_hub_download
from sentence_transformers import SentenceTransformer

ONNX_REPO_ID = "protectai/deberta-v3-base-prompt-injection-v2"
ONNX_TARGET_DIR = Path("data/models/onnx_injection")
ONNX_FILES = [
    "onnx/model.onnx",
    "onnx/config.json",
    "onnx/tokenizer.json",
    "onnx/tokenizer_config.json",
    "onnx/special_tokens_map.json",
    "onnx/added_tokens.json",
    "onnx/spm.model",
]


def download_models() -> None:
    print("[download_models] Caching SentenceTransformer (all-MiniLM-L6-v2)...")
    SentenceTransformer("all-MiniLM-L6-v2")

    ONNX_TARGET_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[download_models] Downloading ONNX model files from {ONNX_REPO_ID}...")
    for rel_path in ONNX_FILES:
        filename = Path(rel_path).name
        dest = ONNX_TARGET_DIR / filename
        if dest.exists() and dest.stat().st_size > 0:
            print(f"  - Already present: {dest}")
            continue
        cached = hf_hub_download(repo_id=ONNX_REPO_ID, filename=rel_path)
        dest.write_bytes(Path(cached).read_bytes())
        print(f"  - Saved: {dest} ({dest.stat().st_size / 1e6:.2f} MB)")

    print("[download_models] Done.")


if __name__ == "__main__":
    download_models()

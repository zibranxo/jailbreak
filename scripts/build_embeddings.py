"""Precompute normalized pattern embeddings for EmbeddingDetector + FAISS."""

from __future__ import annotations

import json
from pathlib import Path

from sentence_transformers import SentenceTransformer

PATTERNS_PATH = Path("data/patterns/unsafe_patterns.jsonl")
EMBEDDINGS_PATH = Path("data/patterns/embeddings.jsonl")
MODEL_NAME = "all-MiniLM-L6-v2"


def build_embeddings(
    patterns_path: Path = PATTERNS_PATH,
    embeddings_path: Path = EMBEDDINGS_PATH,
    model_name: str = MODEL_NAME,
) -> int:
    entries: list[dict] = []
    with patterns_path.open(encoding="utf-8-sig") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            entries.append(json.loads(line))

    if not entries:
        raise ValueError(f"No patterns found in {patterns_path}")

    texts = [e["text"] for e in entries]
    print(f"[build_embeddings] Encoding {len(texts)} patterns with {model_name}...")
    model = SentenceTransformer(model_name)
    vectors = model.encode(texts, convert_to_numpy=True, normalize_embeddings=True)

    embeddings_path.parent.mkdir(parents=True, exist_ok=True)
    with embeddings_path.open("w", encoding="utf-8") as out:
        for entry, vec in zip(entries, vectors):
            json.dump({"id": entry["id"], "embedding": vec.tolist()}, out)
            out.write("\n")

    print(f"[build_embeddings] Saved {len(entries)} embeddings to {embeddings_path}")
    return len(entries)


if __name__ == "__main__":
    build_embeddings()

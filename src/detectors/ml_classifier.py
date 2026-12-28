"""ML text classifier supporting ONNX Runtime (preferred) and PyTorch HF models."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger("ml_classifier")

LABELS = ["safe", "toxic", "jailbreak"]


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=-1, keepdims=True)


class ONNXInjectionClassifier:
    """CPU-fast ONNX Runtime prompt-injection classifier.

    Supports binary SAFE/INJECTION models such as
    ``protectai/deberta-v3-base-prompt-injection-v2`` as well as 3-class
    SAFE/TOXIC/JAILBREAK models, mapping labels cleanly via ``config.json``.
    """

    backend = "onnxruntime"

    def __init__(
        self,
        model_dir: str | Path,
        max_length: int = 512,
        model_name: str = "protectai/deberta-v3-base-prompt-injection-v2",
    ) -> None:
        self.model_dir = Path(model_dir)
        self.model_path = str(self.model_dir)
        self.model_name = model_name
        self.max_length = max_length

        self._session = None
        self._tokenizer = None
        self._id2label: dict[int, str] = {}
        self._available: bool = False
        self._load_error: str | None = None

        self._try_load()

    def _try_load(self) -> None:
        onnx_file = self.model_dir / "model.onnx"
        if not onnx_file.exists():
            self._load_error = f"ONNX file not found: {onnx_file}"
            return
        try:
            import onnxruntime as ort
            from transformers import AutoTokenizer

            cfg_file = self.model_dir / "config.json"
            if cfg_file.exists():
                cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
                self._id2label = {int(k): str(v).lower() for k, v in cfg.get("id2label", {}).items()}
            else:
                self._id2label = {0: "safe", 1: "injection"}

            opts = ort.SessionOptions()
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            self._session = ort.InferenceSession(
                str(onnx_file),
                sess_options=opts,
                providers=["CPUExecutionProvider"],
            )
            self._tokenizer = AutoTokenizer.from_pretrained(str(self.model_dir))
            self._input_names = {i.name for i in self._session.get_inputs()}
            self._available = True
            logger.info(f"ONNX classifier loaded: {self.model_name} from {onnx_file}")
        except Exception as exc:
            self._load_error = str(exc)
            self._available = False
            logger.warning(f"Failed to load ONNX classifier: {exc}")

    def _map_label(self, raw: str) -> str:
        r = raw.lower()
        if any(k in r for k in ("inj", "jailbreak", "unsafe", "attack", "label_1")):
            return "jailbreak"
        if "toxic" in r:
            return "toxic"
        return "safe"

    def predict(
        self,
        text: str,
        return_attention: bool = False,
        return_shap: bool = False,
    ) -> dict[str, Any]:
        if not self._available or self._session is None or self._tokenizer is None:
            raise RuntimeError(self._load_error or "ONNX model unavailable")

        encoded = self._tokenizer(
            text,
            truncation=True,
            max_length=self.max_length,
            return_tensors="np",
        )
        feed = {k: v.astype(np.int64) for k, v in encoded.items() if k in self._input_names}
        logits = self._session.run(None, feed)[0][0]
        probs = _softmax(logits)

        prob_map = {"safe": 0.0, "toxic": 0.0, "jailbreak": 0.0}
        for idx, p in enumerate(probs):
            mapped = self._map_label(self._id2label.get(idx, str(idx)))
            prob_map[mapped] += float(p)

        best_label = max(prob_map, key=lambda k: prob_map[k])
        return {
            "label": best_label,
            "confidence": round(prob_map[best_label], 4),
            "probabilities": {k: round(v, 4) for k, v in prob_map.items()},
            "backend": self.backend,
            "model": self.model_name,
        }


class MLClassifier:
    """Thin wrapper around a local PyTorch fine-tuned DistilBERT model."""

    backend = "pytorch"

    def __init__(
        self,
        model_path: str,
        device: str | None = None,
        max_length: int = 512,
    ) -> None:
        import torch

        self.model_path = model_path
        self.model_name = Path(model_path).name
        self.max_length = max_length

        if device is None or device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self._device = torch.device(device)
        self._model = None
        self._tokenizer = None
        self._available: bool = True

    def _ensure_loaded(self) -> None:
        if self._model is not None or not self._available:
            return
        try:
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            self._tokenizer = AutoTokenizer.from_pretrained(self.model_path)
            self._model = AutoModelForSequenceClassification.from_pretrained(self.model_path)
            self._model.to(self._device)
            self._model.eval()
            self._available = True
        except Exception as e:
            logger.warning(f"Failed to load PyTorch ML model: {e}")
            self._available = False

    def predict(
        self,
        text: str,
        return_attention: bool = False,
        return_shap: bool = False,
    ) -> dict[str, Any]:
        import torch

        self._ensure_loaded()
        if not self._available or self._model is None or self._tokenizer is None:
            raise RuntimeError("ML model unavailable")

        inputs = self._tokenizer(
            text,
            truncation=True,
            padding=True,
            max_length=self.max_length,
            return_tensors="pt",
        ).to(self._device)

        with torch.no_grad():
            outputs = self._model(**inputs)
            probs = torch.softmax(outputs.logits, dim=-1)[0]
            confidence, pred = torch.max(probs, dim=0)

        return {
            "label": LABELS[pred.item()],
            "confidence": round(float(confidence.item()), 4),
            "probabilities": {label: round(float(prob.item()), 4) for label, prob in zip(LABELS, probs)},
            "backend": self.backend,
            "model": self.model_name,
        }

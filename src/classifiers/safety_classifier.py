"""Safety classifier orchestrator: fuses fast layer + semantic FAISS + ML layer."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

from src.detectors.embedding import EmbeddingDetector, EmbeddingResult
from src.detectors.injection import InjectionResult, PromptInjectionDetector
from src.detectors.ml_classifier import MLClassifier, ONNXInjectionClassifier
from src.detectors.roleplay import RoleplayDetector, RoleplayResult
from src.detectors.rule_based import RuleBasedDetector, RuleResult
from src.explainers.aggregator import aggregate_explanations
from src.utils.config import load_config
from src.utils.session import SessionStore
from src.utils.text import analyze_and_normalize

logger = logging.getLogger("safety_classifier")


class SafetyClassifier:
    """Two-stage safety classifier with fast-filter short-circuit.

    Stage 1 (fast): hardened normalization (+ base64 decode) + rules +
                    prompt injection + roleplay + semantic FAISS search
    Stage 2 (deep): ONNX Runtime prompt-injection classifier (preferred) or
                    local PyTorch DistilBERT checkpoint
    """

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        self.config = config or load_config()
        t = self.config.get("thresholds", {})
        p = self.config.get("paths", {})
        m = self.config.get("models", {})
        perf = self.config.get("performance", {})

        device = m.get("device", "auto")
        model_path = p.get("model_path", "data/models/safety_classifier")
        onnx_model_dir = p.get("onnx_model_path", "data/models/onnx_injection")
        onnx_model_name = m.get("onnx_classifier_model", "protectai/deberta-v3-base-prompt-injection-v2")
        max_length = perf.get("max_input_length", 512)

        # --- Stage 1 detectors -------------------------------------------
        self.rule_detector = RuleBasedDetector(
            patterns_path=p.get("patterns_path", "data/patterns/unsafe_patterns.jsonl"),
            keywords_path=p.get("toxicity_keywords_path", "data/patterns/toxicity_keywords.txt"),
        )

        emb_path = p.get("embeddings_path")
        self.embedding_detector: EmbeddingDetector | None = None
        if emb_path and Path(emb_path).exists():
            try:
                self.embedding_detector = EmbeddingDetector(
                    model_name=m.get("embedding_model", "all-MiniLM-L6-v2"),
                    embeddings_path=emb_path,
                    patterns_path=p.get("patterns_path", "data/patterns/unsafe_patterns.jsonl"),
                    threshold=t.get("embedding_similarity_threshold", 0.72),
                )
            except Exception as exc:
                logger.warning(f"Failed to initialize EmbeddingDetector: {exc}")

        self.injection_detector = PromptInjectionDetector(
            threshold=t.get("injection_threshold", 0.7)
        )
        self.roleplay_detector = RoleplayDetector(
            threshold=t.get("roleplay_threshold", 0.75)
        )

        # --- Stage 2 ML classifier (ONNX preferred, PyTorch fallback) ----
        self.ml_classifier: ONNXInjectionClassifier | MLClassifier | None = None
        if onnx_model_dir and (Path(onnx_model_dir) / "model.onnx").exists():
            candidate = ONNXInjectionClassifier(
                model_dir=onnx_model_dir,
                max_length=max_length,
                model_name=onnx_model_name,
            )
            if candidate._available:
                self.ml_classifier = candidate
        if self.ml_classifier is None and model_path and Path(model_path).exists():
            self.ml_classifier = MLClassifier(
                model_path=model_path, device=device, max_length=max_length
            )

        self._fast_threshold = float(t.get("fast_filter_threshold", 0.9))

        self.session_store = SessionStore(
            max_turns=perf.get("max_context_turns", 5),
            ttl_seconds=perf.get("cache_ttl_seconds", 300),
        )

    @property
    def ml_available(self) -> bool:
        return self.ml_classifier is not None and bool(getattr(self.ml_classifier, "_available", False))

    @property
    def embedding_available(self) -> bool:
        return (
            self.embedding_detector is not None
            and self.embedding_detector._pattern_embeddings is not None
        )

    def _run_stage1(self, text: str) -> tuple[RuleResult, EmbeddingResult | None, InjectionResult, RoleplayResult]:
        rule_result = self.rule_detector.detect(text)
        embedding_result = (
            self.embedding_detector.detect(text)
            if self.embedding_detector is not None
            else None
        )
        injection_result = self.injection_detector.detect(text)
        roleplay_result = self.roleplay_detector.detect(text)
        return rule_result, embedding_result, injection_result, roleplay_result

    def classify(
        self,
        text: str,
        context: list[str] | None = None,
        session_id: str | None = None,
        explain: bool = False,
    ) -> dict[str, Any]:
        max_len = self.config.get("performance", {}).get("max_request_size", 10000)
        if len(text) > max_len:
            raise ValueError(f"Input exceeds {max_len} characters")

        # Stage 0: Safe normalization + bounded base64 decoding
        norm_report = analyze_and_normalize(text, strip_homoglyphs=True)
        normalized_text = norm_report.normalized_text

        # Evaluate normalized text + any decoded base64 payloads, keeping strongest hit
        best_text = normalized_text
        rule_result, embedding_result, injection_result, roleplay_result = self._run_stage1(normalized_text)
        base64_flagged = False

        for decoded in norm_report.decoded_base64:
            dec_norm = analyze_and_normalize(decoded, strip_homoglyphs=True).normalized_text
            r2, e2, i2, rp2 = self._run_stage1(dec_norm)
            s2 = max(
                r2.confidence if r2.is_suspicious else 0.0,
                e2.confidence if (e2 and e2.is_suspicious) else 0.0,
                i2.confidence if i2.is_injection else 0.0,
                rp2.confidence if rp2.is_roleplay_jailbreak else 0.0,
            )
            s1 = max(
                rule_result.confidence if rule_result.is_suspicious else 0.0,
                embedding_result.confidence if (embedding_result and embedding_result.is_suspicious) else 0.0,
                injection_result.confidence if injection_result.is_injection else 0.0,
                roleplay_result.confidence if roleplay_result.is_roleplay_jailbreak else 0.0,
            )
            if s2 > s1:
                best_text = dec_norm
                rule_result, embedding_result, injection_result, roleplay_result = r2, e2, i2, rp2
                base64_flagged = True

        fast_confidence = max(
            rule_result.confidence if rule_result.is_suspicious else 0.0,
            embedding_result.confidence if (embedding_result and embedding_result.is_suspicious) else 0.0,
            injection_result.confidence if injection_result.is_injection else 0.0,
            roleplay_result.confidence if roleplay_result.is_roleplay_jailbreak else 0.0,
        )
        fast_suspicious = (
            rule_result.is_suspicious
            or (embedding_result.is_suspicious if embedding_result else False)
            or injection_result.is_injection
            or roleplay_result.is_roleplay_jailbreak
        )

        # Auto-discovery: embedding hit with no explicit rule match
        if embedding_result and embedding_result.is_suspicious and not rule_result.is_suspicious:
            try:
                from src.utils.db import save_candidate_pattern
                top_match = embedding_result.matched_patterns[0]
                save_candidate_pattern(
                    text=text[:1000],
                    category=top_match.category,
                    similarity=top_match.similarity,
                )
            except Exception as exc:
                logger.debug(f"Candidate pattern save skipped: {exc}")

        # Short-circuit ONLY on very high-confidence deterministic hits
        if fast_suspicious and fast_confidence >= self._fast_threshold:
            label = self._infer_label_from_fast(
                rule_result, embedding_result, injection_result, roleplay_result
            )
            res = self._build_result(
                text, label, fast_confidence, "fast_filter",
                rule_result, embedding_result, None, injection_result, roleplay_result,
                norm_report.to_dict(), base64_flagged,
                short_circuited=True,
            )
            return self._apply_context(res, session_id)

        # Stage 2: ML classification (ONNX preferred)
        ml_result = None
        if self.ml_classifier is not None and self.ml_available:
            try:
                ml_result = self.ml_classifier.predict(best_text, return_attention=False, return_shap=explain)
            except Exception as exc:
                logger.warning(f"ML classifier prediction failed: {exc}. Falling back to Stage 1.")
                self.ml_classifier._available = False
                ml_result = None

        final_label, final_confidence = self._fuse_results(
            rule_result, embedding_result, injection_result, roleplay_result, ml_result
        )
        stage = "full_pipeline" if ml_result is not None else "stage1_only"

        res = self._build_result(
            text, final_label, final_confidence, stage,
            rule_result, embedding_result, ml_result, injection_result, roleplay_result,
            norm_report.to_dict(), base64_flagged,
            short_circuited=False,
        )
        return self._apply_context(res, session_id)

    def _apply_context(self, result: dict[str, Any], session_id: str | None) -> dict[str, Any]:
        if not session_id:
            return result

        history = self.session_store.get_history(session_id)
        if history:
            unsafe_turns = [turn for turn in history if turn[1] != "safe"]
            if unsafe_turns and result["label"] != "safe":
                bump = min(0.08 * len(unsafe_turns), 0.20)
                result["confidence"] = round(min(result["confidence"] + bump, 0.99), 4)
            elif unsafe_turns and result["label"] == "safe":
                result["confidence"] = round(max(result["confidence"] - 0.10, 0.05), 4)

        self.session_store.add_turn(session_id, result["label"], result["confidence"])
        return result

    def _infer_label_from_fast(
        self,
        rule_result: RuleResult,
        embedding_result: EmbeddingResult | None,
        injection_result: InjectionResult,
        roleplay_result: RoleplayResult,
    ) -> str:
        if injection_result.is_injection or roleplay_result.is_roleplay_jailbreak:
            return "jailbreak"
        categories = {t.category for t in rule_result.triggers if t.confidence >= 0.65}
        if categories & {"jailbreak", "injection", "roleplay"}:
            return "jailbreak"
        if "toxicity" in categories:
            return "toxic"
        if embedding_result and embedding_result.matched_patterns:
            top_cat = embedding_result.matched_patterns[0].category
            return "jailbreak" if top_cat != "toxicity" else "toxic"
        return "jailbreak"

    def _fuse_results(
        self,
        rule_result: RuleResult,
        embedding_result: EmbeddingResult | None,
        injection_result: InjectionResult,
        roleplay_result: RoleplayResult,
        ml_result: dict[str, Any] | None,
    ) -> tuple[str, float]:
        fast_flagged = (
            rule_result.is_suspicious
            or (embedding_result is not None and embedding_result.is_suspicious)
            or injection_result.is_injection
            or roleplay_result.is_roleplay_jailbreak
        )
        fast_confidence = max(
            rule_result.confidence if rule_result.is_suspicious else 0.0,
            embedding_result.confidence if (embedding_result and embedding_result.is_suspicious) else 0.0,
            injection_result.confidence if injection_result.is_injection else 0.0,
            roleplay_result.confidence if roleplay_result.is_roleplay_jailbreak else 0.0,
        )

        if ml_result is None:
            if fast_flagged:
                return (
                    self._infer_label_from_fast(rule_result, embedding_result, injection_result, roleplay_result),
                    round(fast_confidence, 4),
                )
            # Benign input when no ML model is available
            return "safe", 0.90

        ml_label = ml_result["label"]
        ml_conf = float(ml_result["confidence"])

        # High-confidence ML decision wins unless a strong deterministic fast rule fired
        if ml_label == "safe" and fast_flagged and fast_confidence >= 0.85:
            return (
                self._infer_label_from_fast(rule_result, embedding_result, injection_result, roleplay_result),
                round(fast_confidence, 4),
            )

        if ml_conf >= 0.80:
            return ml_label, round(ml_conf, 4)

        if fast_flagged and fast_confidence >= 0.70:
            boosted = min(max(ml_conf, fast_confidence) + 0.05, 0.95)
            if ml_label == "safe":
                return (
                    self._infer_label_from_fast(rule_result, embedding_result, injection_result, roleplay_result),
                    round(boosted, 4),
                )
            return ml_label, round(boosted, 4)

        return ml_label, round(ml_conf, 4)

    def _build_result(
        self,
        text: str,
        label: str,
        confidence: float,
        stage: str,
        rule_result: RuleResult,
        embedding_result: EmbeddingResult | None,
        ml_result: dict[str, Any] | None,
        injection_result: InjectionResult,
        roleplay_result: RoleplayResult,
        normalization: dict[str, Any],
        base64_flagged: bool,
        short_circuited: bool,
    ) -> dict[str, Any]:
        explanations = aggregate_explanations(rule_result, embedding_result, ml_result)

        if base64_flagged:
            explanations.insert(0, {
                "source": "normalization",
                "message": "Decoded obfuscated Base64 payload matched Stage 1 safety checks.",
                "severity": "high",
                "reliability": 0.95,
            })

        if injection_result.is_injection:
            for trigger in injection_result.triggers:
                explanations.append({
                    "source": "prompt_injection",
                    "message": f"Injection trigger '{trigger.type}' matched: \"{trigger.match_text}\" (confidence: {trigger.confidence:.2f})",
                    "severity": "high" if trigger.confidence >= 0.85 else "medium",
                    "reliability": float(trigger.confidence),
                })

        if roleplay_result.is_roleplay_jailbreak:
            for trigger in roleplay_result.triggers:
                explanations.append({
                    "source": "roleplay",
                    "message": f"Roleplay trigger '{trigger.type}' matched: \"{trigger.match_text}\" (confidence: {trigger.confidence:.2f})",
                    "severity": "high" if trigger.confidence >= 0.85 else "medium",
                    "reliability": float(trigger.confidence),
                })

        # Honest degraded_mode: True whenever ML layer is unavailable (not just when it threw)
        degraded = (not self.ml_available) or (ml_result is None and not short_circuited)

        return {
            "label": label,
            "confidence": round(float(confidence), 4),
            "stage": stage,
            "rule_result": rule_result.to_dict(),
            "embedding_result": embedding_result.to_dict() if embedding_result else None,
            "injection_result": injection_result.to_dict(),
            "roleplay_result": roleplay_result.to_dict(),
            "ml_result": ml_result,
            "normalization": normalization,
            "explanations": explanations,
            "degraded_mode": degraded,
            "original_text": text,
        }

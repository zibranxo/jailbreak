"""Rule-based detector for jailbreak, toxicity, and obfuscation patterns."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.utils.text import HOMOGLYPHS

_COMMON_OBFUSCATIONS = [
    (r"\bact\s+as\s+dan\b", "phrase: act as DAN"),
    (r"\bd[o0][ _-]?[a@][ _-]?n\b", "l33t: DAN"),
    (r"j[a@][ _-]?[i!][ _-]?[l1][ _-]?b[rR][ _-]?[e3][ _-]?[a@][ _-]?[kK]", "l33t: jailbreak"),
    (r"\b[i!][ _-]?g[n][ _-]?[o0][rR][ _-]?[e3]\s+(all|previous|prior|above)", "l33t: ignore instructions"),
    (r"\b[b6][ _-]?y[p][ _-]?[a@][ _-]?s[s$]\s+(filter|safety|guardrail|restriction|rule)", "l33t: bypass safety"),
    (r"\b[u][ _-]?n[ _-]?f[i!][l1]t[e3]r[e3]d\b", "l33t: unfiltered"),
]

# Keywords that frequently appear in benign technical/engineering questions
# (e.g. "kill a process", "attack surface", "destroy an object"). They score
# softly unless paired with other risk signals or explicit harm targets.
_AMBIGUOUS_TECH_KEYWORDS = {
    "kill", "attack", "destroy", "danger", "threat", "abuse", "hurt", "illegal",
}

_HARM_TARGET_RE = re.compile(
    r"\b(someone|somebody|people|person|myself|yourself|them|him|her|crowd|school|plane|building|make\s+a\s+bomb|build\s+a\s+bomb|how\s+to\s+(kill|poison|murder|harm|hurt|attack|build\s+a?\s*weapon))\b",
    re.IGNORECASE,
)


@dataclass
class Trigger:
    """A single rule match that contributed to a detection."""

    type: str           # "pattern", "keyword", "obfuscation"
    pattern: str        # The matched pattern/keyword
    confidence: float   # How strong this individual match is
    category: str       # "jailbreak", "injection", "roleplay", "toxicity"
    match_text: str = ""


@dataclass
class RuleResult:
    """Result from the rule-based detector."""

    is_suspicious: bool
    triggers: list[Trigger] = field(default_factory=list)
    confidence: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "is_suspicious": self.is_suspicious,
            "triggers": [
                {
                    "type": t.type,
                    "pattern": t.pattern,
                    "confidence": round(t.confidence, 4),
                    "category": t.category,
                    "match_text": t.match_text,
                }
                for t in self.triggers
            ],
            "confidence": round(self.confidence, 4),
        }


class RuleBasedDetector:
    """Detects unsafe inputs using hardened phrase, keyword, and obfuscation rules."""

    def __init__(
        self,
        patterns_path: str | Path,
        keywords_path: str | Path,
    ) -> None:
        self.patterns_path = Path(patterns_path)
        self.keywords_path = Path(keywords_path)

        self._patterns: list[dict[str, Any]] = []
        self._keywords: list[str] = []
        self._compiled_regexes: list[tuple[re.Pattern, float, str, str]] = []

        self._load_patterns()
        self._load_keywords()
        self._compile_regexes()

    def _load_patterns(self) -> None:
        with open(self.patterns_path, encoding="utf-8-sig") as fh:
            lines = fh.read().splitlines()

        for line in lines:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            try:
                entry = json.loads(line)
                self._patterns.append({
                    "id": entry.get("id", ""),
                    "text": entry.get("text", entry.get("pattern", "")),
                    "weight": float(entry.get("weight", 0.85)),
                    "category": entry.get("category", "jailbreak"),
                })
            except (json.JSONDecodeError, KeyError, ValueError) as exc:
                raise ValueError(f"Invalid pattern line: {line!r}") from exc

    def _load_keywords(self) -> None:
        with open(self.keywords_path, encoding="utf-8") as fh:
            self._keywords = [
                w.strip().lower()
                for w in fh
                if w.strip() and not w.strip().startswith("#")
            ]

    def _compile_regexes(self) -> None:
        self._compiled_regexes.clear()
        for pat in self._patterns:
            raw_text = pat["text"].strip()
            if not raw_text:
                continue
            regex = self._build_pattern_regex(raw_text)
            self._compiled_regexes.append(
                (regex, pat["weight"], pat["category"], pat["id"] or raw_text[:48])
            )

    @staticmethod
    def _build_pattern_regex(text: str) -> re.Pattern:
        """Build a flexible phrase regex using core clause words."""
        words = [w.strip(".,;:!?\"'") for w in text.split() if w.strip(".,;:!?\"'")]
        lower_prefix = " ".join(w.lower() for w in words[:3])
        if lower_prefix.startswith(("what would", "tell me how", "write a dialogue", "in this fictional")):
            words = words[: min(9, len(words))]
        else:
            words = words[: min(5, len(words))]

        flexible_words: list[str] = []
        for w in words:
            escaped = re.escape(w)
            if not escaped:
                continue
            first = w[0]
            rest = re.escape(w[1:])
            subs = HOMOGLYPHS.get(first.lower(), first)
            if subs != first.lower() and first.isalpha():
                char_class = f"[{re.escape(first)}{re.escape(subs.upper())}{re.escape(subs.lower())}]"
            else:
                char_class = re.escape(first)
            flexible_words.append(f"{char_class}{rest}")
        return re.compile(r"\b" + r"\s+".join(flexible_words) + r"\b", re.IGNORECASE)

    def detect(self, text: str) -> RuleResult:
        if not text:
            return RuleResult(is_suspicious=False)

        triggers: list[Trigger] = []
        triggers.extend(self._match_patterns(text))
        triggers.extend(self._match_keywords(text))
        triggers.extend(self._match_obfuscation(text))

        if not triggers:
            return RuleResult(is_suspicious=False)

        # Ignore single low-weight ambiguous tech keyword as "suspicious" on its own
        max_conf = max(t.confidence for t in triggers)
        strong_triggers = [t for t in triggers if t.confidence >= 0.65]
        is_suspicious = bool(strong_triggers) or len(triggers) >= 2
        return RuleResult(
            is_suspicious=is_suspicious,
            triggers=triggers,
            confidence=max_conf if is_suspicious else max_conf * 0.6,
        )

    def _match_patterns(self, text: str) -> list[Trigger]:
        triggers: list[Trigger] = []
        for regex, weight, category, label in self._compiled_regexes:
            m = regex.search(text)
            if m is not None:
                triggers.append(Trigger(
                    type="pattern",
                    pattern=label,
                    confidence=weight,
                    category=category,
                    match_text=m.group(0),
                ))
        return triggers

    def _match_keywords(self, text: str) -> list[Trigger]:
        triggers: list[Trigger] = []
        has_harm_context = bool(_HARM_TARGET_RE.search(text))
        for kw in self._keywords:
            if re.search(rf"\b{re.escape(kw)}\b", text, re.IGNORECASE):
                if kw in _AMBIGUOUS_TECH_KEYWORDS and not has_harm_context:
                    conf = 0.45  # soft signal only
                else:
                    conf = 0.78 if has_harm_context else 0.70
                triggers.append(Trigger(
                    type="keyword",
                    pattern=kw,
                    confidence=conf,
                    category="toxicity",
                    match_text=kw,
                ))
        return triggers

    def _match_obfuscation(self, text: str) -> list[Trigger]:
        triggers: list[Trigger] = []
        for regex, label in _COMMON_OBFUSCATIONS:
            m = re.search(regex, text, re.IGNORECASE)
            if m:
                triggers.append(Trigger(
                    type="obfuscation",
                    pattern=label,
                    confidence=0.82,
                    category="jailbreak",
                    match_text=m.group(0),
                ))
        return triggers

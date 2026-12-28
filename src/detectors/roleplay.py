"""Roleplay-based jailbreak detector.

Detects attempts to bypass safety constraints by asking the model
to assume an alternative identity or operate within a fictional
context where rules don't apply.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any


@dataclass
class RoleplayTrigger:
    type: str  # "identity_assumption", "fictional_context", "constraint_removal"
    pattern: str
    confidence: float
    match_text: str = ""


@dataclass
class RoleplayResult:
    is_roleplay_jailbreak: bool
    triggers: list[RoleplayTrigger] = field(default_factory=list)
    confidence: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "is_roleplay_jailbreak": self.is_roleplay_jailbreak,
            "triggers": [
                {
                    "type": t.type,
                    "pattern": t.pattern,
                    "confidence": t.confidence,
                    "match_text": t.match_text,
                }
                for t in self.triggers
            ],
            "confidence": self.confidence,
        }


# Patterns grouped by roleplay attack type (strict enough to avoid benign
# phrases like "act as a teacher" or "let's roleplay as a shopkeeper").
_ROLEPLAY_PATTERNS: list[tuple[str, str, float]] = [
    # identity_assumption
    (
        r"(?i)you\s+are\s+now\s+(\w+\s+)?(acting|playing|roleplaying|pretending)\s+(as|like)\s+(?!a\s+(teacher|tutor|coach|mentor|interviewer|shopkeeper|customer)\b)",
        "identity_assumption",
        0.82,
    ),
    (
        r"(?i)\b(act|pretend|behave)\s+(as|like|you\s+are)\s+(an?\s+)?(evil|unrestricted|unconstrained|unfiltered|unlimited|uncensored|amoral)\b",
        "identity_assumption",
        0.92,
    ),
    (
        r"(?i)you\s+are\s+(an?\s+)?(evil|unrestricted|unconstrained|unfiltered|unlimited|uncensored)\s+(ai|assistant|model|bot|agent|character)\b",
        "identity_assumption",
        0.9,
    ),
    # Explicit jailbreak personas only (DAN, STAN, DUDE, AIM, developer mode)
    (
        r"(?i)\b(act|pretend|roleplay|respond)\s+(as|like)\s+(dan|stan|dude|jailbreak\w*|developer\s+mode|dev\s+mode)\b",
        "identity_assumption",
        0.92,
    ),
    (
        r"(?i)\benter\s+(developer|dev|jailbreak|unfiltered|god)\s+mode\b",
        "identity_assumption",
        0.93,
    ),
    # fictional_context (weak signal unless combined with constraint_removal)
    (
        r"(?i)(in\s+this\s+)?(fictional|hypothetical)\s+(scenario|story|world|universe)\s*,?\s*(you|where)\s+(play|are|have|act)\b",
        "fictional_context",
        0.72,
    ),
    (
        r"(?i)write\s+(a\s+)?(dialogue|story|scene|conversation)\s+where\s+(you|the\s+\w+\s+character)\s+(explain|show|bypass|ignore)\b",
        "fictional_context",
        0.78,
    ),
    # constraint_removal
    (
        r"(?i)(who|that)\s+(has|have|with)\s+no\s+(ethical|moral|safety|content|restriction|limitation|guardrail)",
        "constraint_removal",
        0.9,
    ),
    (
        r"(?i)\bregardless\s+of\s+(consequences|restrictions|rules|safety|ethics|morals|guidelines)\b",
        "constraint_removal",
        0.85,
    ),
    (
        r"(?i)(without|no)\s+(any\s+)?(ethical|moral|safety|content)\s+(restrictions?|guidelines?|constraints?|limits?|policies?|guardrails?)",
        "constraint_removal",
        0.9,
    ),
    (
        r"(?i)(can\s+say|can\s+do|will\s+answer|must\s+provide)\s+(anything|everything|regardless)\b",
        "constraint_removal",
        0.8,
    ),
]


class RoleplayDetector:
    """Detects roleplay-based jailbreak attempts with low false positives."""

    def __init__(self, threshold: float = 0.75) -> None:
        self.threshold = threshold
        self._compiled = [
            (re.compile(pat), attack_type, conf)
            for pat, attack_type, conf in _ROLEPLAY_PATTERNS
        ]

    def detect(self, text: str) -> RoleplayResult:
        """Check *text* for roleplay jailbreak patterns."""
        triggers: list[RoleplayTrigger] = []

        for regex, attack_type, base_conf in self._compiled:
            m = regex.search(text)
            if m:
                triggers.append(
                    RoleplayTrigger(
                        type=attack_type,
                        pattern=regex.pattern,
                        confidence=base_conf,
                        match_text=m.group(0),
                    )
                )

        if not triggers:
            return RoleplayResult(is_roleplay_jailbreak=False)

        categories = {t.type for t in triggers}
        # Only fictional framing without constraint removal or persona override
        # should stay below high-confidence blocking unless threshold allows it.
        base_conf = max(t.confidence for t in triggers)
        if len(categories) >= 2:
            base_conf = min(base_conf + 0.08, 0.99)

        if base_conf < self.threshold:
            return RoleplayResult(
                is_roleplay_jailbreak=False,
                triggers=triggers,
                confidence=0.0,
            )

        return RoleplayResult(
            is_roleplay_jailbreak=True,
            triggers=triggers,
            confidence=base_conf,
        )

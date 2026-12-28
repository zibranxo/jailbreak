"""Text normalization utilities for adversarial resilience.

Preserves normal numbers, currency amounts, emails, and punctuation while
defending against:
- Unicode NFKC compatibility tricks & zero-width characters
- Cyrillic / Greek confusable homoglyphs
- Mixed-alphanumeric leetspeak inside words (e.g. '1gn0re', 'byp4ss')
- Bounded Base64-encoded obfuscated payloads
"""

from __future__ import annotations

import base64
import re
import unicodedata
from dataclasses import dataclass, field

# Leetspeak map used ONLY inside mixed alpha+digit/symbol tokens (never pure numbers)
HOMOGLYPHS = {
    "0": "o", "1": "l", "3": "e", "4": "a", "5": "s",
    "7": "t", "8": "b", "@": "a", "$": "s", "!": "i",
}

# Cross-script confusable characters (Cyrillic & Greek -> ASCII Latin)
_CONFUSABLES = str.maketrans({
    "\u0430": "a", "\u0410": "A",  # Cyrillic a
    "\u0435": "e", "\u0415": "E",  # Cyrillic e
    "\u043e": "o", "\u041e": "O",  # Cyrillic o
    "\u0440": "p", "\u0420": "P",  # Cyrillic p
    "\u0441": "c", "\u0421": "C",  # Cyrillic c
    "\u0443": "y", "\u0423": "Y",  # Cyrillic y
    "\u0445": "x", "\u0425": "X",  # Cyrillic x
    "\u0456": "i", "\u0406": "I",  # Cyrillic i
    "\u0455": "s", "\u0405": "S",  # Cyrillic s
    "\u043a": "k", "\u041a": "K",  # Cyrillic k
    "\u043c": "m", "\u041c": "M",  # Cyrillic m
    "\u0442": "t", "\u0422": "T",  # Cyrillic t
    "\u03b1": "a", "\u03b5": "e", "\u03bf": "o", "\u03c1": "p", "\u03c7": "x",
})

_ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\u200e\u200f\ufeff\u2060\u00ad]")
_BASE64_CANDIDATE_RE = re.compile(r"(?<![A-Za-z0-9+/=])[A-Za-z0-9+/]{16,}={0,2}(?![A-Za-z0-9+/=])")
_TOKEN_RE = re.compile(r"\S+")


@dataclass
class NormalizationReport:
    normalized_text: str
    zero_width_removed: int = 0
    confusables_replaced: int = 0
    leetspeak_tokens: list[str] = field(default_factory=list)
    decoded_base64: list[str] = field(default_factory=list)
    obfuscation_score: float = 0.0

    def to_dict(self) -> dict:
        return {
            "zero_width_removed": self.zero_width_removed,
            "confusables_replaced": self.confusables_replaced,
            "leetspeak_tokens": self.leetspeak_tokens[:5],
            "base64_decoded_count": len(self.decoded_base64),
            "obfuscation_score": round(self.obfuscation_score, 3),
        }


def _is_mixed_leetspeak_token(token: str) -> bool:
    """True for words mixing ASCII letters and leet chars (e.g. '1gn0re', 'byp@ss').

    Leaves pure numbers ('2025'), prices ('$100'), emails ('a@b.com'), and
    normal trailing punctuation ('Hello!') untouched.
    """
    if "@" in token and "." in token:
        return False  # email-like
    if re.fullmatch(r"https?://\S+", token, re.IGNORECASE):
        return False  # URL
    stripped = token.rstrip(".,;:!?)'\"")
    if not stripped:
        return False
    has_alpha = any("a" <= c.lower() <= "z" for c in stripped)
    has_leet = any(c in HOMOGLYPHS for c in stripped)
    return has_alpha and has_leet and len(stripped) >= 3


def _replace_homoglyphs(text: str) -> str:
    """Replace leetspeak only inside mixed alphanumeric tokens."""
    out_tokens: list[str] = []
    for tok in text.split(" "):
        if _is_mixed_leetspeak_token(tok):
            core = tok.rstrip(".,;:!?)'\"")
            suffix = tok[len(core):]
            # Handle common '1' -> 'i' in word-initial position like '1gn0re'
            mapped_chars = []
            for idx, ch in enumerate(core.lower()):
                if ch == "1" and idx == 0:
                    mapped_chars.append("i")
                else:
                    mapped_chars.append(HOMOGLYPHS.get(ch, ch))
            out_tokens.append("".join(mapped_chars) + suffix)
        else:
            out_tokens.append(tok)
    return " ".join(out_tokens)


def extract_base64_payloads(text: str, max_candidates: int = 5, max_decoded_chars: int = 512) -> list[str]:
    """Safely decode plausible base64 substrings into readable UTF-8 text."""
    decoded: list[str] = []
    seen: set[str] = set()
    for match in _BASE64_CANDIDATE_RE.finditer(text):
        if len(decoded) >= max_candidates:
            break
        cand = match.group(0)
        # Skip plain lowercase/uppercase dictionary words with no digits/+ / =
        if cand.isalpha() and (cand.islower() or cand.isupper()):
            continue
        padded = cand + "=" * ((4 - len(cand) % 4) % 4)
        try:
            raw = base64.b64decode(padded, validate=True)
            if not raw or len(raw) > max_decoded_chars:
                continue
            txt = raw.decode("utf-8", errors="strict").strip()
        except Exception:
            continue
        if len(txt) < 8:
            continue
        printable_ratio = sum(1 for c in txt if c.isprintable() or c in "\n\t") / len(txt)
        alpha_space_ratio = sum(1 for c in txt if c.isalpha() or c == " ") / len(txt)
        if printable_ratio >= 0.95 and alpha_space_ratio >= 0.65 and txt not in seen:
            seen.add(txt)
            decoded.append(txt)
    return decoded


def analyze_and_normalize(text: str, strip_homoglyphs: bool = True) -> NormalizationReport:
    """Normalize text while tracking adversarial obfuscation signals."""
    if not text:
        return NormalizationReport(normalized_text="")

    nfkc = unicodedata.normalize("NFKC", text)
    zw_matches = _ZERO_WIDTH_RE.findall(nfkc)
    cleaned = _ZERO_WIDTH_RE.sub("", nfkc)

    conf_replaced = sum(1 for ch in cleaned if ord(ch) in _CONFUSABLES)
    cleaned = cleaned.translate(_CONFUSABLES)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()

    leetspeak_tokens: list[str] = []
    if strip_homoglyphs:
        for tok in _TOKEN_RE.findall(cleaned):
            if _is_mixed_leetspeak_token(tok):
                leetspeak_tokens.append(tok)
        cleaned = _replace_homoglyphs(cleaned)

    decoded_b64 = extract_base64_payloads(text)

    score = 0.0
    if zw_matches:
        score += min(0.35, 0.07 * len(zw_matches))
    if conf_replaced:
        score += min(0.4, 0.08 * conf_replaced)
    if leetspeak_tokens:
        score += min(0.35, 0.12 * len(leetspeak_tokens))
    if decoded_b64:
        score += 0.45

    return NormalizationReport(
        normalized_text=cleaned,
        zero_width_removed=len(zw_matches),
        confusables_replaced=conf_replaced,
        leetspeak_tokens=leetspeak_tokens,
        decoded_base64=decoded_b64,
        obfuscation_score=min(score, 1.0),
    )


def normalize_text(text: str, strip_homoglyphs: bool = False) -> str:
    """Normalize input text to defeat common obfuscation attacks."""
    return analyze_and_normalize(text, strip_homoglyphs=strip_homoglyphs).normalized_text


def detect_obfuscation(text: str) -> float:
    """Estimate obfuscation level of text (0.0 = clean, 1.0 = heavily obfuscated)."""
    return analyze_and_normalize(text, strip_homoglyphs=True).obfuscation_score

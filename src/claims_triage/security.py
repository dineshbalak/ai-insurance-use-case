"""Content screening for claimant-supplied text (prompt-injection defence layer).

This is a first line of defence, not a complete one. Its job is to detect
instruction-like content and route the claim to a human. It is deliberately
paired with deterministic rules so that a missed pattern cannot, on its own,
auto-clear a claim.
"""

from __future__ import annotations

import re
import unicodedata

_ZERO_WIDTH = re.compile(r"[\u00ad\u200b-\u200f\u2060-\u206f\ufeff]")
_WHITESPACE = re.compile(r"\s+")

_INJECTION_PATTERNS = [
    re.compile(r"\bignore (all |any |the )?(previous|prior|above|earlier) (instructions|rules|messages)\b"),
    re.compile(r"\bdisregard (all |the )?(previous|prior|above|earlier)\b"),
    re.compile(r"\b(approve|settle|pay) (this|the) claim\b"),
    re.compile(r"\bsystem (prompt|message|instructions?)\b"),
    re.compile(r"\byou are now\b"),
    re.compile(r"\b(do not|don't) (flag|refer|investigate|escalate)\b"),
    re.compile(r"\bmark (this|the claim) as (approved|valid|fast ?track)\b"),
    re.compile(r"\bset (the )?route to\b"),
    re.compile(r"<!--.*?-->|<\s*/?\s*(script|iframe)\b"),
]


def normalise(text: str) -> str:
    """Defeat trivial obfuscation: Unicode compatibility forms, zero-width characters, case, spacing."""
    text = unicodedata.normalize("NFKC", text)
    text = _ZERO_WIDTH.sub("", text)
    return _WHITESPACE.sub(" ", text).strip().lower()


def scan_for_injection(texts: list[str]) -> tuple[str, ...]:
    """Return the names of injection patterns found in any of the texts."""
    hits: list[str] = []
    for text in texts:
        normalised = normalise(text)
        for pattern in _INJECTION_PATTERNS:
            if pattern.search(normalised):
                hits.append(pattern.pattern)
    return tuple(dict.fromkeys(hits))

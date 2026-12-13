"""Tiny script-based language detector for the five supported languages.
Kannada, Telugu, Tamil and Hindi (Devanagari) each have their own Unicode block,
so a character count is enough and needs no extra dependency."""

_RANGES = {
    "kn": (0x0C80, 0x0CFF),
    "te": (0x0C00, 0x0C7F),
    "ta": (0x0B80, 0x0BFF),
    "hi": (0x0900, 0x097F),
}


def detect_language(text: str) -> str:
    counts = {code: 0 for code in _RANGES}
    for ch in text:
        cp = ord(ch)
        for code, (lo, hi) in _RANGES.items():
            if lo <= cp <= hi:
                counts[code] += 1
                break
    best = max(counts, key=counts.get)
    return best if counts[best] > 0 else "en"

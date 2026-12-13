"""Optional translation of retrieved documents (needs internet; uses Google Translate
through deep-translator). Results are cached and rate-limit errors are retried.
Swap this module for IndicTrans2 / NLLB for fully offline use."""
import time

from . import config

_cache: dict[tuple[str, str, str], str] = {}
_last_call = 0.0
MIN_GAP = 0.4          # seconds between calls to stay under Google's free per-second limit
RETRIES = 3


def _is_rate_limit(err: Exception) -> bool:
    msg = str(err).lower()
    return "too many requests" in msg or "429" in msg


def translate(text: str, target: str, source: str = "auto") -> str:
    global _last_call
    if target not in config.LANGUAGES:
        raise ValueError(f"Unsupported target language: {target}")
    if source == target:
        return text

    key = (text, source, target)
    if key in _cache:                       # repeat clicks cost nothing
        return _cache[key]

    from deep_translator import GoogleTranslator
    last_err = None
    for attempt in range(RETRIES):
        wait = MIN_GAP - (time.time() - _last_call)
        if wait > 0:
            time.sleep(wait)
        _last_call = time.time()
        try:
            out = GoogleTranslator(source=source, target=target).translate(text)
            _cache[key] = out
            return out
        except Exception as e:
            last_err = e
            if not _is_rate_limit(e):
                raise
            time.sleep(1.5 * (attempt + 1))  # back off: 1.5s, 3s, 4.5s

    raise RuntimeError("The free translation service is busy or has temporarily blocked this "
                       "network. Wait a minute and try again, or try another network "
                       "(for example a mobile hotspot).") from last_err
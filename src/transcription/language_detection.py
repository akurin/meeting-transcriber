"""Script-based language checks tailored to Russian/Polish code-switching.

Whisper reports one language for a 30-second window.  That is often wrong for a
Russian sentence containing a Polish clause: the acoustic model may still emit
Latin Polish words, but the metadata says ``ru``.  These helpers use the script
of the produced text (Cyrillic vs Latin) as an independent, cheap signal and
decide when a targeted re-decode is worthwhile.

They deliberately do *not* claim to identify a language when the evidence is
weak.  ``language`` in the JSON may therefore be ``None``, ``ru``, ``pl`` or
``mixed``.
"""

from __future__ import annotations

import re
import unicodedata

CYRILLIC = "cyrillic"
LATIN = "latin"
OTHER = "other"

POLISH_DIACRITICS = set("ąćęłńóśźżĄĆĘŁŃÓŚŹŻ")
RUSSIAN_MARKERS = set("ыэёъЫЭЁЪ")

_WORD_RE = re.compile(r"[\w\u0400-\u04FF]+", re.UNICODE)


def _letter_script(ch: str) -> str:
    if not ch.isalpha():
        return OTHER
    try:
        name = unicodedata.name(ch)
    except ValueError:
        return OTHER
    if "CYRILLIC" in name:
        return CYRILLIC
    if "LATIN" in name:
        return LATIN
    return OTHER


def script_counts(text: str) -> dict[str, int]:
    counts = {CYRILLIC: 0, LATIN: 0, OTHER: 0}
    for ch in text:
        counts[_letter_script(ch)] += 1
    counts["total_letters"] = counts[CYRILLIC] + counts[LATIN]
    return counts


def script_ratios(text: str) -> tuple[float, float]:
    """Return (cyrillic_ratio, latin_ratio) over letters only."""
    counts = script_counts(text)
    total = counts["total_letters"]
    if total == 0:
        return 0.0, 0.0
    return counts[CYRILLIC] / total, counts[LATIN] / total


def looks_polish(text: str) -> bool:
    if any(ch in POLISH_DIACRITICS for ch in text):
        return True
    lowered = text.casefold()
    markers = (
        " się ",
        " nie ",
        " jest ",
        " oraz ",
        " który ",
        " która ",
        " które ",
        " będziemy ",
        " przygotowa",
        " dokument",
        " spotkan",
        " projekt",
        " dobrze ",
        " dziękuję ",
        " proszę ",
        " możemy ",
    )
    padded = f" {lowered} "
    return any(marker in padded for marker in markers)


def looks_russian(text: str) -> bool:
    cyr, _ = script_ratios(text)
    return cyr >= 0.5


def language_label(
    text: str,
    detected: str | None = None,
    mixed_threshold: float = 0.15,
) -> str | None:
    """Best-effort language label for a transcript segment.

    - both scripts materially present -> "mixed"
    - Cyrillic only -> "ru" (this app's Russian meetings; Whisper may say "uk"
      or "bg", but the spoken target is Russian)
    - Latin only -> keep a reliable Whisper detection (pl/en), otherwise use
      Polish markers, otherwise None.  We never claim "pl" for arbitrary Latin.
    """
    if not text.strip():
        return detected
    cyr, lat = script_ratios(text)
    if cyr >= mixed_threshold and lat >= mixed_threshold:
        return "mixed"
    if cyr >= 0.8:
        return "ru"
    if lat >= 0.8:
        if detected in {"pl", "en"}:
            return detected
        if looks_polish(text):
            return "pl"
        return None
    return detected


def script_target_language(text: str, latin_threshold: float = 0.6) -> str | None:
    """Language implied by the script, used for targeted re-decoding."""
    cyr, lat = script_ratios(text)
    if cyr >= 0.8:
        return "ru"
    if lat >= latin_threshold:
        return "pl"
    return None


def needs_redecode(
    text: str,
    detected: str | None,
    latin_threshold: float = 0.60,
) -> str | None:
    """Return a language to try when metadata and script disagree."""
    if not text.strip():
        return None
    cyr, lat = script_ratios(text)
    if cyr >= 0.8 and detected not in {None, "ru"}:
        return "ru"
    if lat >= latin_threshold and detected == "ru":
        # A Russian pass that emitted mostly Latin text is the classic ru/pl
        # code-switch failure.  Only re-decode Latin-dominant spans; a Russian
        # sentence with one Polish word is already transcribed correctly.
        return "pl"
    return None


def is_mostly_silence_or_noise(text: str, min_letters: int = 2) -> bool:
    stripped = re.sub(r"[^\w\u0400-\u04FF]+", "", text or "")
    return len(stripped) < min_letters

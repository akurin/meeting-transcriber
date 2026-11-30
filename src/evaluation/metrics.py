"""Evaluation metrics: WER, CER, DER, speaker accuracy, timestamp accuracy."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np

from src.models import DiarizationTurn, TranscriptSegment

_PUNCT_RE = re.compile(r"[^\w\s\u0400-\u04FF']", re.UNICODE)
_SPACE_RE = re.compile(r"\s+")


def normalise_for_wer(text: str) -> str:
    text = (text or "").casefold().replace("’", "'")
    text = _PUNCT_RE.sub(" ", text)
    return _SPACE_RE.sub(" ", text).strip()


def word_error_rate(reference: str, hypothesis: str) -> float:
    ref = normalise_for_wer(reference)
    hyp = normalise_for_wer(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0
    ref_words = ref.split()
    hyp_words = hyp.split()
    # Levenshtein at word level.
    n, m = len(ref_words), len(hyp_words)
    dp = list(range(m + 1))
    for i in range(1, n + 1):
        previous = dp[0]
        dp[0] = i
        for j in range(1, m + 1):
            current = dp[j]
            cost = 0 if ref_words[i - 1] == hyp_words[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, previous + cost)
            previous = current
    return dp[m] / max(1, n)


def character_error_rate(reference: str, hypothesis: str) -> float:
    ref = normalise_for_wer(reference)
    hyp = normalise_for_wer(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0
    n, m = len(ref), len(hyp)
    dp = list(range(m + 1))
    for i in range(1, n + 1):
        previous = dp[0]
        dp[0] = i
        for j in range(1, m + 1):
            current = dp[j]
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, previous + cost)
            previous = current
    return dp[m] / max(1, n)


def text_metrics(reference: str, hypothesis: str) -> dict[str, float]:
    return {
        "wer": round(word_error_rate(reference, hypothesis), 4),
        "cer": round(character_error_rate(reference, hypothesis), 4),
    }


def _annotation(turns: Iterable[dict | DiarizationTurn]):
    from pyannote.core import Annotation, Segment

    annotation = Annotation()
    for turn in turns:
        if isinstance(turn, dict):
            start, end = float(turn["start"]), float(turn["end"])
            speaker = str(turn.get("speaker") or turn.get("speaker_id"))
        else:
            start, end, speaker = turn.start, turn.end, turn.speaker_id
        annotation[Segment(start, end), speaker] = speaker
    return annotation


def diarization_error_rate(
    reference: Sequence[dict | DiarizationTurn],
    predicted: Sequence[dict | DiarizationTurn],
    collar: float = 0.25,
    skip_overlap: bool = False,
) -> float:
    from pyannote.metrics.diarization import DiarizationErrorRate

    metric = DiarizationErrorRate(collar=collar, skip_overlap=skip_overlap)
    value = metric(_annotation(reference), _annotation(predicted))
    return round(abs(float(value)), 4)


def _speaker_at(turns: Sequence[dict | DiarizationTurn], time: float) -> str | None:
    for turn in turns:
        start = turn["start"] if isinstance(turn, dict) else turn.start
        end = turn["end"] if isinstance(turn, dict) else turn.end
        if start <= time < end:
            return str(turn.get("speaker") or turn.get("speaker_id")) if isinstance(turn, dict) else turn.speaker_id
    return None


def speaker_assignment_accuracy(
    reference: Sequence[dict],
    predicted: Sequence[DiarizationTurn],
    step: float = 0.1,
) -> tuple[float, dict[str, str]]:
    """Frame accuracy after optimal one-to-one speaker mapping (Hungarian)."""
    from scipy.optimize import linear_sum_assignment

    duration = max(
        [float(t["end"]) for t in reference] + [p.end for p in predicted] + [0.0]
    )
    if duration <= 0:
        return 0.0, {}
    ref_speakers = sorted({str(t["speaker"]) for t in reference})
    pred_speakers = sorted({p.speaker_id for p in predicted})
    matrix = np.zeros((len(ref_speakers), len(pred_speakers)), dtype=np.int64)
    times = np.arange(step / 2, duration, step)
    for t in times:
        ref_spk = _speaker_at(reference, float(t))
        pred_spk = _speaker_at(predicted, float(t))
        if ref_spk is None or pred_spk is None:
            continue
        matrix[ref_speakers.index(ref_spk), pred_speakers.index(pred_spk)] += 1
    if matrix.size == 0:
        return 0.0, {}
    rows, cols = linear_sum_assignment(-matrix)
    mapping = {pred_speakers[c]: ref_speakers[r] for r, c in zip(rows, cols)}
    correct = matrix[rows, cols].sum()
    total = matrix.sum()
    return round(float(correct / max(1, total)), 4), mapping


def timestamp_error(
    reference: Sequence[dict],
    predicted: Sequence[DiarizationTurn],
    mapping: dict[str, str] | None = None,
) -> dict[str, float]:
    """Mean absolute boundary error for matched turns (same mapped speaker)."""
    mapping = mapping or {}
    errors_start, errors_end = [], []
    used: set[int] = set()
    for ref in reference:
        ref_speaker = str(ref["speaker"])
        candidates = [
            (i, p)
            for i, p in enumerate(predicted)
            if i not in used and mapping.get(p.speaker_id, p.speaker_id) == ref_speaker
        ]
        if not candidates:
            continue
        best = min(
            candidates,
            key=lambda item: abs(item[1].start - float(ref["start"]))
            + abs(item[1].end - float(ref["end"])),
        )
        used.add(best[0])
        errors_start.append(abs(best[1].start - float(ref["start"])))
        errors_end.append(abs(best[1].end - float(ref["end"])))
    return {
        "start_mae": round(float(np.mean(errors_start)), 3) if errors_start else None,
        "end_mae": round(float(np.mean(errors_end)), 3) if errors_end else None,
        "matched_turns": len(errors_start),
    }


def script_preservation(reference: str, hypothesis: str, expected: str) -> float:
    """Fraction of expected Cyrillic/Latin letters that stayed in that script."""
    ref_cyr = sum(1 for ch in reference if "\u0400" <= ch <= "\u04FF")
    ref_lat = sum(1 for ch in reference if ch.isascii() and ch.isalpha())
    hyp_cyr = sum(1 for ch in hypothesis if "\u0400" <= ch <= "\u04FF")
    hyp_lat = sum(1 for ch in hypothesis if ch.isascii() and ch.isalpha())
    if expected == "ru":
        return round(min(1.0, hyp_cyr / max(1, ref_cyr)), 4) if ref_cyr else 0.0
    return round(min(1.0, hyp_lat / max(1, ref_lat)), 4) if ref_lat else 0.0


def language_accuracy(reference: Sequence[dict], segments: Sequence[TranscriptSegment]) -> float:
    correct = 0
    total = 0
    for ref in reference:
        expected = ref.get("lang")
        if not expected:
            continue
        mid = (float(ref["start"]) + float(ref["end"])) / 2
        match = next(
            (s for s in segments if s.start <= mid <= s.end),
            None,
        )
        if match is None:
            continue
        total += 1
        label = match.language
        if expected == "ru" and label in {"ru", "mixed"}:
            correct += 1
        elif expected == "pl" and label in {"pl", "mixed"}:
            correct += 1
    return round(correct / max(1, total), 4)


@dataclass
class FixtureResult:
    fixture: str
    wer: float
    cer: float
    der: float | None
    speaker_accuracy: float | None
    timestamp_start_mae: float | None
    timestamp_end_mae: float | None
    language_accuracy: float | None
    script_preservation: float | None
    predicted_speakers: int
    details: dict

    def to_dict(self) -> dict:
        return {
            "fixture": self.fixture,
            "wer": self.wer,
            "cer": self.cer,
            "der": self.der,
            "speaker_accuracy": self.speaker_accuracy,
            "timestamp_start_mae": self.timestamp_start_mae,
            "timestamp_end_mae": self.timestamp_end_mae,
            "language_accuracy": self.language_accuracy,
            "script_preservation": self.script_preservation,
            "predicted_speakers": self.predicted_speakers,
            "details": self.details,
        }

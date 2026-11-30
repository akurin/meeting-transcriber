from __future__ import annotations

import time
from pathlib import Path

import pytest

from src.audio.preprocessing import wav_duration
from src.config import Settings
from src.evaluation.metrics import (
    language_accuracy,
    script_preservation,
    text_metrics,
    word_error_rate,
)
from src.models import TranscriptSegment
from src.transcription.whisper_engine import WhisperEngine


def _settings(model: str) -> Settings:
    return Settings.load().with_overrides(
        transcription={
            "model": model,
            "device": "cpu",
            "compute_type": "int8",
            "language_mode": "adaptive",
            "language": "auto",
        }
    )


def _segments(result) -> list[TranscriptSegment]:
    return [
        TranscriptSegment(
            s.start,
            s.end,
            "UNKNOWN",
            s.text,
            language=s.language,
            words=[],
        )
        for s in result.segments
    ]


@pytest.mark.slow
@pytest.mark.integration
def test_russian_speech_is_transcribed_in_cyrillic(ru_single: Path, fixture_manifest, test_model: str) -> None:
    meta = fixture_manifest("ru_single")
    engine = WhisperEngine(_settings(test_model))
    result = engine.transcribe_chunk(ru_single, 0, wav_duration(ru_single), mode="adaptive")
    hypothesis = " ".join(s.text for s in result.segments)
    metrics = text_metrics(meta["reference_text"], hypothesis)
    assert metrics["wer"] < 0.40, (metrics, hypothesis)
    assert script_preservation(meta["reference_text"], hypothesis, "ru") > 0.80
    assert language_accuracy(meta["turns"], _segments(result)) == 1.0
    assert result.detected_language == "ru"


@pytest.mark.slow
@pytest.mark.integration
def test_polish_speech_is_transcribed_in_latin(pl_single: Path, fixture_manifest, test_model: str) -> None:
    meta = fixture_manifest("pl_single")
    engine = WhisperEngine(_settings(test_model))
    result = engine.transcribe_chunk(pl_single, 0, wav_duration(pl_single), mode="adaptive")
    hypothesis = " ".join(s.text for s in result.segments)
    metrics = text_metrics(meta["reference_text"], hypothesis)
    assert metrics["wer"] < 0.45, (metrics, hypothesis)
    assert script_preservation(meta["reference_text"], hypothesis, "pl") > 0.80
    assert language_accuracy(meta["turns"], _segments(result)) == 1.0
    assert result.detected_language == "pl"


@pytest.mark.slow
@pytest.mark.integration
def test_alternating_russian_polish_is_detected_per_utterance(
    mixed_fixture: Path, fixture_manifest, test_model: str
) -> None:
    meta = fixture_manifest("ru_pl_alternating")
    engine = WhisperEngine(_settings(test_model))
    started = time.time()
    result = engine.transcribe_chunk(
        mixed_fixture, 0, wav_duration(mixed_fixture), mode="adaptive"
    )
    elapsed = time.time() - started
    hypothesis = " ".join(s.text for s in result.segments)
    metrics = text_metrics(meta["reference_text"], hypothesis)
    assert metrics["wer"] < 0.25, (metrics, hypothesis)
    assert language_accuracy(meta["turns"], _segments(result)) >= 0.75
    # Both alphabets must be present, and no translation happened.
    assert any("\u0400" <= ch <= "\u04FF" for ch in hypothesis)
    assert any(ch.isascii() and ch.isalpha() for ch in hypothesis)
    # Per-language WER, the metric that matters for code-switching.
    for lang in ("ru", "pl"):
        refs = " ".join(t["reference"] for t in meta["turns"] if t.get("lang") == lang)
        hyps = " ".join(
            s.text
            for s in result.segments
            if any(
                min(s.end, t["end"]) - max(s.start, t["start"]) > 0.2
                for t in meta["turns"]
                if t.get("lang") == lang
            )
        )
        assert word_error_rate(refs, hyps) < 0.50, (lang, refs, hyps)
    assert elapsed / wav_duration(mixed_fixture) < 6.0, "Unexpectedly slow on this CPU"


@pytest.mark.slow
@pytest.mark.integration
def test_auto_mode_can_be_forced_and_still_preserves_script(ru_single: Path, test_model: str) -> None:
    settings = _settings(test_model).with_overrides(
        transcription={"language_mode": "fixed", "language": "ru"}
    )
    engine = WhisperEngine(settings)
    result = engine.transcribe_chunk(ru_single, 0, wav_duration(ru_single), mode="fixed")
    hypothesis = " ".join(s.text for s in result.segments)
    assert hypothesis
    assert any("\u0400" <= ch <= "\u04FF" for ch in hypothesis)

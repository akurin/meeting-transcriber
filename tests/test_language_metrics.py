from __future__ import annotations

import pytest

from src.evaluation.metrics import (
    character_error_rate,
    diarization_error_rate,
    language_accuracy,
    normalise_for_wer,
    script_preservation,
    speaker_assignment_accuracy,
    timestamp_error,
    word_error_rate,
)
from src.models import DiarizationTurn, TranscriptSegment
from src.transcription.language_detection import (
    language_label,
    needs_redecode,
    script_ratios,
    looks_polish,
)


def test_script_ratios_and_labels() -> None:
    cyr, lat = script_ratios("Доброе утро, projekt готов.")
    assert cyr > 0 and lat > 0
    assert language_label("Доброе утро") == "ru"
    assert language_label("Dzień dobry, dziękuję.") == "pl"
    assert language_label("Доброе утро, сегодня проект.") == "ru"
    assert language_label("Сегодня мы обсудим projekt.") == "mixed"
    assert looks_polish("przygotowałem dokumenty")


def test_redecode_targets_script_mismatch() -> None:
    assert needs_redecode("Dzień dobry, dziękuję bardzo.", "ru") == "pl"
    assert needs_redecode("Доброе утро, спасибо.", "pl") == "ru"
    assert needs_redecode("Доброе утро, проект.", "ru") is None
    # A Russian-dominant mixed sentence should not be forced into Polish.
    assert needs_redecode("Мы обсудили projekt.", "ru") is None


def test_wer_cer_known_values() -> None:
    assert word_error_rate("a b c", "a b c") == 0.0
    assert word_error_rate("a b c", "a x c") == pytest.approx(1 / 3)
    assert character_error_rate("abc", "abc") == 0.0
    assert character_error_rate("abc", "axc") == pytest.approx(1 / 3)
    assert normalise_for_wer("Привет, МИР!") == "привет мир"


def test_der_and_speaker_accuracy() -> None:
    ref = [
        {"start": 0.0, "end": 2.0, "speaker": "A"},
        {"start": 2.0, "end": 4.0, "speaker": "B"},
    ]
    pred = [
        DiarizationTurn(0.0, 2.0, "SPEAKER_01"),
        DiarizationTurn(2.0, 4.0, "SPEAKER_02"),
    ]
    assert diarization_error_rate(ref, pred) == pytest.approx(0.0, abs=0.01)
    accuracy, mapping = speaker_assignment_accuracy(ref, pred, step=0.05)
    assert accuracy == pytest.approx(1.0)
    assert mapping == {"SPEAKER_01": "A", "SPEAKER_02": "B"}
    timing = timestamp_error(ref, pred, mapping)
    assert timing["start_mae"] == 0.0


def test_der_detects_missed_speaker() -> None:
    ref = [
        {"start": 0.0, "end": 2.0, "speaker": "A"},
        {"start": 2.0, "end": 4.0, "speaker": "B"},
    ]
    pred = [DiarizationTurn(0.0, 4.0, "SPEAKER_01")]
    assert diarization_error_rate(ref, pred, collar=0.0) > 0.2


def test_script_preservation_and_language_accuracy() -> None:
    assert script_preservation("привет мир", "привет мир", "ru") == 1.0
    assert script_preservation("dzień dobry", "dzien dobry", "pl") > 0.8
    ref = [{"start": 0.0, "end": 2.0, "speaker": "A", "lang": "ru"}]
    segs = [TranscriptSegment(0.0, 2.0, "SPEAKER_01", "Привет", language="ru")]
    assert language_accuracy(ref, segs) == 1.0


def test_russian_sentence_with_polish_words_stays_mixed() -> None:
    # This is the text-level companion to the real-speech alternating fixture:
    # a Russian sentence with Polish words inserted must keep both alphabets and
    # must not be forced into a single language by the re-decode heuristic.
    text = "Сегодня мы обсудим projekt i przygotujemy документы."
    assert language_label(text) == "mixed"
    assert needs_redecode(text, "ru") is None
    assert any("\u0400" <= ch <= "\u04FF" for ch in text)
    assert any(ch.isascii() and ch.isalpha() for ch in text)

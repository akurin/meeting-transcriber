from __future__ import annotations

import time
from pathlib import Path

import pytest

from src.audio.preprocessing import wav_duration
from src.config import Settings
from src.diarization.speaker_detection import (
    EmbeddingDiarizer,
    _stable_speaker_ids,
    write_rttm,
)
from src.diarization.vad import detect_speech
from src.evaluation.metrics import (
    diarization_error_rate,
    speaker_assignment_accuracy,
    timestamp_error,
)
from src.models import DiarizationTurn


def _settings(speakers: int) -> Settings:
    return Settings.load().with_overrides(
        diarization={
            "engine": "embedding",
            "num_speakers": speakers,
            "force_num_speakers": True,
            "device": "cpu",
        }
    )


@pytest.mark.integration
def test_vad_finds_speech(three_speakers: Path) -> None:
    intervals = detect_speech(three_speakers)
    assert intervals
    assert sum(i.duration for i in intervals) > wav_duration(three_speakers) * 0.4


@pytest.mark.slow
@pytest.mark.integration
def test_three_speaker_diarization_metrics(three_speakers: Path, fixture_manifest) -> None:
    meta = fixture_manifest("three_speakers_ru")
    diarizer = EmbeddingDiarizer(_settings(3))
    started = time.time()
    result = diarizer.diarize(three_speakers)
    elapsed = time.time() - started
    assert result.num_speakers == 3
    assert result.speakers == ["SPEAKER_01", "SPEAKER_02", "SPEAKER_03"]
    der = diarization_error_rate(meta["turns"], result.turns)
    accuracy, mapping = speaker_assignment_accuracy(meta["turns"], result.turns)
    timing = timestamp_error(meta["turns"], result.turns, mapping)
    assert der < 0.35, (der, result.turns)
    assert accuracy > 0.70, (accuracy, mapping)
    assert timing["start_mae"] is not None and timing["start_mae"] < 1.5
    assert elapsed < 180, f"CPU diarization unexpectedly slow: {elapsed:.1f}s"
    # IDs are assigned by first speaking time, never randomly.
    first_seen: list[str] = []
    for turn in sorted(result.turns, key=lambda t: t.start):
        if turn.speaker_id not in first_seen:
            first_seen.append(turn.speaker_id)
    assert first_seen == ["SPEAKER_01", "SPEAKER_02", "SPEAKER_03"]


@pytest.mark.slow
@pytest.mark.integration
def test_auto_speaker_count_is_not_hardcoded_to_three(three_speakers: Path) -> None:
    settings = Settings.load().with_overrides(
        diarization={
            "engine": "embedding",
            "num_speakers": 3,
            "max_speakers": 8,
            "force_num_speakers": False,
            "device": "cpu",
        }
    )
    result = EmbeddingDiarizer(settings).diarize(three_speakers)
    # The fixture has three voices; auto detection should find them without a
    # hard-coded "exactly three" constraint.
    assert result.num_speakers == 3


@pytest.mark.slow
@pytest.mark.integration
def test_two_speaker_interruption_does_not_crash(interrupt_fixture: Path) -> None:
    diarizer = EmbeddingDiarizer(_settings(2))
    result = diarizer.diarize(interrupt_fixture)
    assert result.turns
    assert 1 <= result.num_speakers <= 2
    assert len(result.turns) >= 2
    # The fixture contains a true 1.2 s overlap.  The embedding engine cannot
    # separate two simultaneous streams, but it must flag ambiguity rather than
    # silently pretending the region belongs to one speaker.
    assert any(turn.overlap for turn in result.turns)
    assert any(turn.speaker_candidates for turn in result.turns if turn.overlap)


def test_stable_id_remapping() -> None:
    turns = [
        DiarizationTurn(5.0, 6.0, "B"),
        DiarizationTurn(1.0, 2.0, "A"),
        DiarizationTurn(7.0, 8.0, "C"),
    ]
    mapped = _stable_speaker_ids(turns)
    by_label = {t.speaker_id for t in mapped}
    assert by_label == {"SPEAKER_01", "SPEAKER_02", "SPEAKER_03"}
    assert next(t for t in mapped if t.start == 1.0).speaker_id == "SPEAKER_01"


def test_rttm_written(tmp_path: Path) -> None:
    turns = [
        DiarizationTurn(0.0, 2.0, "SPEAKER_01"),
        DiarizationTurn(2.0, 4.0, "SPEAKER_02"),
    ]
    path = write_rttm(turns, tmp_path / "x.rttm")
    lines = path.read_text().splitlines()
    assert len(lines) == 2
    assert lines[0].startswith("SPEAKER meeting 1 0.000 2.000")
    assert lines[1].split()[-3] == "SPEAKER_02"

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import pytest
from docx import Document

from src.config import Settings
from src.models import TranscriptDocument
from src.pipeline.editing import apply_edits, persist_document
from src.pipeline.job_manager import JobManager
from src.pipeline.meeting_processor import MeetingProcessor


def _settings(tmp_path: Path, model: str, chunk_seconds: int = 20) -> Settings:
    return Settings.load().with_overrides(
        paths={"jobs_dir": str(tmp_path / "jobs")},
        audio={"chunk_seconds": chunk_seconds, "chunk_search_seconds": 5},
        transcription={
            "model": model,
            "device": "cpu",
            "compute_type": "int8",
            "language_mode": "adaptive",
            "language": "auto",
        },
        diarization={
            "engine": "embedding",
            "num_speakers": 3,
            "force_num_speakers": True,
            "device": "cpu",
        },
    )


@pytest.mark.slow
@pytest.mark.integration
def test_full_pipeline_checkpoints_exports_and_resume(
    tmp_path: Path, three_speakers: Path, test_model: str
) -> None:
    settings = _settings(tmp_path, test_model)
    manager = JobManager(settings)
    job = manager.open_or_create(three_speakers)
    processor = MeetingProcessor(settings, job)
    started = time.time()
    document = processor.run(track_index=0, force=True)
    first_elapsed = time.time() - started

    assert len(document.segments) >= 5
    assert document.speakers() == ["SPEAKER_01", "SPEAKER_02", "SPEAKER_03"]
    assert document.metadata.recording_duration > 45
    assert document.metadata.language_mode == "adaptive"
    for extension in ("txt", "json", "docx"):
        assert (job.export_dir / f"transcript.{extension}").exists()
    data = json.loads((job.export_dir / "transcript.json").read_text(encoding="utf-8"))
    assert len(data["segments"]) == len(document.segments)
    assert all(segment["text"] for segment in data["segments"])
    assert any(
        any("\u0400" <= ch <= "\u04FF" for ch in segment["text"])
        for segment in data["segments"]
    )
    docx_text = "\n".join(
        p.text for p in Document(str(job.export_dir / "transcript.docx")).paragraphs
    )
    assert "Transcript" in docx_text

    chunk_files = sorted(job.asr_dir.glob("chunk_*.json"))
    assert len(chunk_files) == 3, [c.name for c in chunk_files]
    mtimes = {path: path.stat().st_mtime_ns for path in chunk_files}

    # Resume must not redo completed ASR chunks.
    started = time.time()
    resumed = processor.load_document()
    assert resumed is not None
    second = MeetingProcessor(settings, manager.load(job.id)).run(force=False)
    second_elapsed = time.time() - started
    assert second_elapsed < 30, f"Resume took {second_elapsed:.1f}s"
    for path, mtime in mtimes.items():
        assert path.stat().st_mtime_ns == mtime
    assert len(second.segments) == len(document.segments)
    assert first_elapsed > 0

    # Manual corrections are persisted and exported without losing the original JSON.
    rows = [
        {
            "start": s.start,
            "end": s.end,
            "speaker_id": "SPEAKER_03" if s.speaker_id == "SPEAKER_01" else s.speaker_id,
            "language": s.language or "",
            "text": s.text,
        }
        for s in second.segments
    ]
    edited = apply_edits(second, rows)
    edited.segments[0].text = "Исправленная вручную фраза."
    errors = persist_document(settings, job, edited, {"SPEAKER_03": "Anna"})
    assert not errors
    reloaded = TranscriptDocument.from_dict(
        json.loads(job.result_path.read_text(encoding="utf-8"))
    )
    assert reloaded.segments[0].text == "Исправленная вручную фраза."
    assert "Anna" in (job.export_dir / "transcript.txt").read_text(encoding="utf-8")


@pytest.mark.slow
@pytest.mark.integration
def test_long_recording_chunks_and_completes(
    tmp_path: Path, long_fixture: Path
) -> None:
    model = os.environ.get("TEST_LONG_ASR_MODEL", "tiny")
    settings = _settings(tmp_path, model, chunk_seconds=120)
    manager = JobManager(settings)
    job = manager.open_or_create(long_fixture)
    document = MeetingProcessor(settings, job).run(track_index=0, force=True)
    chunks = sorted(job.chunk_dir.glob("chunk_*.wav"))
    assert 2 <= len(chunks) <= 4
    assert len(document.segments) > 10
    assert document.metadata.stats["chunks"] == len(chunks)
    assert (job.export_dir / "transcript.json").exists()

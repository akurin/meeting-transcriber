from __future__ import annotations

import json
from pathlib import Path

import pytest
from docx import Document

from src.errors import ExportError
from src.export.docx_exporter import export_docx, render_docx
from src.export.json_exporter import export_json
from src.export.txt_exporter import export_txt
from src.models import TranscriptDocument, TranscriptMetadata, TranscriptSegment, Word


def _document(summary: str = "") -> TranscriptDocument:
    return TranscriptDocument(
        metadata=TranscriptMetadata(
            title="Weekly sync",
            recording_filename="obs_recording.mkv",
            recording_duration=125.4,
            participants=["Anna Kowalska", "Piotr Nowak"],
            summary=summary,
            transcriber_model="large-v3-turbo",
            diarization_engine="pyannote-embedding/agglomerative",
            source_track=2,
        ),
        segments=[
            TranscriptSegment(
                start=12.0,
                end=18.0,
                speaker_id="SPEAKER_01",
                text="Доброе утро, сегодня мы обсудим новый projekt.",
                language="ru",
                words=[
                    Word(12.0, 12.4, " Доброе", 0.95),
                    Word(12.4, 13.0, " утро", 0.93),
                ],
                confidence=0.94,
            ),
            TranscriptSegment(
                start=18.0,
                end=24.0,
                speaker_id="SPEAKER_02",
                text="Да, я уже przygotowałem необходимые документы.",
                language="mixed",
                words=[],
                confidence=0.9,
            ),
        ],
    )


def test_txt_format_matches_spec(tmp_path: Path) -> None:
    path = export_txt(_document(), tmp_path / "t.txt")
    text = path.read_text(encoding="utf-8")
    assert "[00:00:12 - 00:00:18] SPEAKER_01:" in text
    assert "Доброе утро, сегодня мы обсудим новый projekt." in text
    assert "[00:00:18 - 00:00:24] SPEAKER_02:" in text
    assert "przygotowałem" in text


def test_txt_speaker_names(tmp_path: Path) -> None:
    path = export_txt(
        _document(), tmp_path / "t.txt", speaker_names={"SPEAKER_01": "Anna"}
    )
    assert "Anna (SPEAKER_01):" in path.read_text(encoding="utf-8")


def test_json_is_utf8_and_has_required_fields(tmp_path: Path) -> None:
    path = export_json(_document(), tmp_path / "t.json")
    raw = path.read_bytes()
    assert "Доброе".encode("utf-8") in raw
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["segments"][0]["start"] == 12.0
    assert data["segments"][0]["end"] == 18.0
    assert data["segments"][0]["speaker_id"] == "SPEAKER_01"
    assert data["segments"][0]["language"] == "ru"
    assert data["segments"][0]["text"].startswith("Доброе")
    assert data["segments"][0]["words"][0]["start"] == 12.0
    assert data["segments"][0]["confidence"] == 0.94
    assert data["metadata"]["recording_filename"] == "obs_recording.mkv"


def test_docx_contains_metadata_dialogue_and_summary(tmp_path: Path) -> None:
    path = export_docx(
        _document("Обсудили проект и подготовку документов."),
        tmp_path / "t.docx",
        speaker_names={"SPEAKER_01": "Anna"},
    )
    doc = Document(str(path))
    all_text = "\n".join(p.text for p in doc.paragraphs)
    table_text = "\n".join(cell.text for table in doc.tables for row in table.rows for cell in row.cells)
    assert "Weekly sync" in all_text
    assert "obs_recording.mkv" in table_text
    assert "large-v3-turbo" in table_text
    assert "SPEAKER_01" in all_text
    assert "Anna" in all_text
    assert "Доброе утро" in all_text
    assert "Meeting summary" in all_text
    assert "Обсудили проект" in all_text
    assert doc.tables


def test_docx_without_summary_has_no_summary_section() -> None:
    data = render_docx(_document())
    assert data[:2] == b"PK"
    # Read back from bytes via a temporary file.
    import io

    doc = Document(io.BytesIO(data))
    assert "Meeting summary" not in "\n".join(p.text for p in doc.paragraphs)


def test_export_error_is_wrapped(tmp_path: Path) -> None:
    target = tmp_path / "missing" / "\0bad" / "t.txt"
    with pytest.raises(ExportError):
        export_txt(_document(), target)

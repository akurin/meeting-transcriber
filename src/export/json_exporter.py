"""Structured JSON export (UTF-8, original scripts preserved)."""

from __future__ import annotations

import json
from pathlib import Path

from src.errors import ExportError
from src.export.common import atomic_write_text
from src.models import TranscriptDocument


def build_payload(
    document: TranscriptDocument,
    speaker_names: dict[str, str] | None = None,
) -> dict:
    names = speaker_names or {}
    payload = {
        "schema_version": "1.0",
        "metadata": document.metadata.to_dict(),
        "speakers": [
            {
                "speaker_id": speaker,
                "name": names.get(speaker),
            }
            for speaker in document.speakers()
        ],
        "segments": [],
    }
    for segment in document.segments:
        data = segment.to_dict()
        data["speaker_name"] = names.get(segment.speaker_id)
        payload["segments"].append(data)
    return payload


def render_json(
    document: TranscriptDocument,
    speaker_names: dict[str, str] | None = None,
    indent: int = 2,
) -> str:
    return json.dumps(
        build_payload(document, speaker_names),
        ensure_ascii=False,
        indent=indent,
        sort_keys=False,
    )


def export_json(
    document: TranscriptDocument,
    path: str | Path,
    speaker_names: dict[str, str] | None = None,
    indent: int = 2,
) -> Path:
    target = Path(path)
    try:
        atomic_write_text(target, render_json(document, speaker_names, indent) + "\n")
    except Exception as exc:
        if isinstance(exc, ExportError):
            raise
        raise ExportError(f"Could not write JSON transcript: {exc}") from exc
    return target

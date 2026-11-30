"""Human-readable TXT export."""

from __future__ import annotations

from pathlib import Path

from src.errors import ExportError
from src.export.common import atomic_write_text, format_duration, format_timestamp, speaker_display
from src.models import TranscriptDocument


def render_txt(
    document: TranscriptDocument,
    speaker_names: dict[str, str] | None = None,
    include_header: bool = True,
) -> str:
    lines: list[str] = []
    if include_header:
        meta = document.metadata
        lines.append(meta.title or "Meeting transcript")
        if meta.recording_filename:
            lines.append(f"Recording: {meta.recording_filename}")
        if meta.recording_duration:
            lines.append(f"Duration: {format_duration(meta.recording_duration)}")
        if meta.created_at:
            lines.append(f"Created: {meta.created_at}")
        if meta.participants:
            lines.append("Participants: " + ", ".join(meta.participants))
        lines.append("")
    for segment in document.segments:
        label = speaker_display(segment.speaker_id, speaker_names)
        lines.append(
            f"[{format_timestamp(segment.start)} - {format_timestamp(segment.end)}] {label}:"
        )
        lines.append(segment.text.strip())
        lines.append("")
    if document.metadata.summary.strip():
        lines.append("Summary")
        lines.append("-------")
        lines.append(document.metadata.summary.strip())
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def export_txt(
    document: TranscriptDocument,
    path: str | Path,
    speaker_names: dict[str, str] | None = None,
    include_header: bool = True,
) -> Path:
    target = Path(path)
    try:
        atomic_write_text(
            target,
            render_txt(document, speaker_names=speaker_names, include_header=include_header),
        )
    except Exception as exc:
        raise ExportError(f"Could not write TXT transcript: {exc}") from exc
    return target

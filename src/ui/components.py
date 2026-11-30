"""Reusable Streamlit presentation helpers (kept free of model imports)."""

from __future__ import annotations

import html
from collections import defaultdict

from src.export.common import format_duration, format_timestamp
from src.models import TranscriptDocument, TranscriptSegment

SPEAKER_ACCENTS = [
    "#1f4e79",
    "#b03a2e",
    "#2e6b30",
    "#6c3483",
    "#9a6700",
    "#0e6b6b",
    "#7a3e00",
    "#3b5998",
]


def speaker_color(speaker_id: str) -> str:
    try:
        index = int(speaker_id.rsplit("_", 1)[-1]) - 1
    except (ValueError, IndexError):
        index = 0
    return SPEAKER_ACCENTS[index % len(SPEAKER_ACCENTS)]


def speaker_label(speaker_id: str, names: dict[str, str] | None = None) -> str:
    if names and names.get(speaker_id):
        return f"{names[speaker_id]} · {speaker_id}"
    return speaker_id


def render_segment_html(
    segment: TranscriptSegment,
    names: dict[str, str] | None = None,
) -> str:
    color = speaker_color(segment.speaker_id)
    text = html.escape(segment.text).replace("\n", "<br>")
    language = ""
    if segment.language and segment.language not in {"ru", "None", ""}:
        language = f'<span class="lang-tag">{html.escape(segment.language)}</span>'
    overlap = (
        '<span class="overlap-tag">possible overlap</span>'
        if segment.overlap
        else ""
    )
    return f"""
<div class="segment" style="border-left-color:{color}">
  <div class="segment-head">
    <span class="speaker" style="color:{color}">{html.escape(speaker_label(segment.speaker_id, names))}</span>
    <span class="ts">[{format_timestamp(segment.start)} – {format_timestamp(segment.end)}]</span>
    {language}{overlap}
  </div>
  <div class="segment-text">{text}</div>
</div>
"""


def render_dialogue_html(
    document: TranscriptDocument,
    names: dict[str, str] | None = None,
) -> str:
    if not document.segments:
        return '<div class="empty">No transcript segments yet.</div>'
    return "".join(render_segment_html(s, names) for s in document.segments)


def group_by_speaker(
    document: TranscriptDocument,
) -> dict[str, list[TranscriptSegment]]:
    grouped: dict[str, list[TranscriptSegment]] = defaultdict(list)
    for segment in document.segments:
        grouped[segment.speaker_id].append(segment)
    return dict(sorted(grouped.items()))


def speaker_summary(document: TranscriptDocument) -> list[dict]:
    grouped = group_by_speaker(document)
    output = []
    for speaker, segments in grouped.items():
        output.append(
            {
                "speaker_id": speaker,
                "segments": len(segments),
                "speaking": round(sum(s.end - s.start for s in segments), 1),
                "words": sum(len(s.words) or len(s.text.split()) for s in segments),
                "languages": sorted({s.language for s in segments if s.language}),
            }
        )
    return output


def segments_to_rows(document: TranscriptDocument) -> list[dict]:
    rows = []
    for segment in document.segments:
        rows.append(
            {
                "start": round(segment.start, 2),
                "end": round(segment.end, 2),
                "speaker_id": segment.speaker_id,
                "language": segment.language or "",
                "text": segment.text,
            }
        )
    return rows


def metadata_rows(document: TranscriptDocument) -> list[tuple[str, str]]:
    meta = document.metadata
    return [
        ("Title", meta.title or "—"),
        ("Recording", meta.recording_filename or "—"),
        ("Duration", format_duration(meta.recording_duration)),
        ("Created", meta.created_at),
        ("Transcription model", meta.transcriber_model or "—"),
        ("Diarization engine", meta.diarization_engine or "—"),
        ("Language strategy", meta.language_mode),
        ("Audio track", str(meta.source_track) if meta.source_track is not None else "—"),
        ("Speakers", str(len(document.speakers()))),
    ]

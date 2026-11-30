"""Manual transcript editing helpers used by the web UI."""

from __future__ import annotations

import logging
from typing import Any, Iterable

from src.config import Settings
from src.models import TranscriptDocument, TranscriptSegment
from src.pipeline.job_manager import Job
from src.pipeline.meeting_processor import export_document
from src.pipeline.transcript_merger import count_languages, speaker_statistics

logger = logging.getLogger(__name__)


def _as_float(value: Any, default: float = 0.0) -> float:
    try:
        if value is None or value == "":
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def apply_edits(
    document: TranscriptDocument,
    rows: Iterable[dict[str, Any]],
) -> TranscriptDocument:
    """Rebuild segments from UI rows.

    Word timings are preserved only when text and timing were not edited; this
    avoids exporting a word alignment that contradicts corrected text.
    """
    original = {round(s.start, 2): s for s in document.segments}
    segments: list[TranscriptSegment] = []
    for row in rows:
        text = str(row.get("text") or "").strip()
        if not text:
            continue
        start = max(0.0, _as_float(row.get("start")))
        end = max(start + 0.05, _as_float(row.get("end"), start + 0.05))
        speaker = str(row.get("speaker_id") or "UNKNOWN").strip() or "UNKNOWN"
        language = str(row.get("language") or "").strip() or None
        if language == "None" or language == "—":
            language = None
        previous = original.get(round(start, 2))
        words = []
        confidence = None
        overlap = False
        candidates: list[str] = []
        if (
            previous is not None
            and previous.text.strip() == text
            and abs(previous.end - end) < 0.05
            and abs(previous.start - start) < 0.05
        ):
            # Text and timing unchanged: keep word alignment. A speaker-only
            # correction must not destroy those timestamps.
            words = previous.words
            for word in words:
                word.speaker_id = speaker
            confidence = previous.confidence
            overlap = previous.overlap
            candidates = previous.speaker_candidates
        else:
            if previous is not None:
                confidence = previous.confidence
        segments.append(
            TranscriptSegment(
                start=round(start, 3),
                end=round(end, 3),
                speaker_id=speaker,
                text=text,
                language=language,
                words=words,
                confidence=confidence,
                overlap=overlap,
                speaker_candidates=candidates,
            )
        )
    segments.sort(key=lambda s: (s.start, s.end))
    document.segments = segments
    document.metadata.stats["final_segments"] = len(segments)
    document.metadata.stats["speaker_stats"] = speaker_statistics(segments)
    document.metadata.stats["language_counts"] = count_languages(segments)
    return document


def apply_speaker_mapping(
    document: TranscriptDocument, mapping: dict[str, str]
) -> TranscriptDocument:
    if not mapping:
        return document
    for segment in document.segments:
        target = mapping.get(segment.speaker_id)
        if target:
            segment.speaker_id = target
            for word in segment.words:
                if word.speaker_id in mapping:
                    word.speaker_id = mapping[word.speaker_id]
    document.metadata.stats["speaker_stats"] = speaker_statistics(document.segments)
    return document


def persist_document(
    settings: Settings,
    job: Job,
    document: TranscriptDocument,
    speaker_names: dict[str, str] | None = None,
) -> list[str]:
    """Save canonical JSON first, then refresh all downloads."""
    job.write_json(job.result_path, document.to_dict())
    job.state["speaker_names"] = speaker_names or {}
    job.save_state()
    paths, errors = export_document(
        document,
        job.export_dir,
        settings,
        speaker_names=speaker_names,
        basename="transcript",
    )
    document.metadata.stats["exports"] = {k: str(v) for k, v in paths.items()}
    if errors:
        document.metadata.stats["export_errors"] = errors
    job.write_json(job.result_path, document.to_dict())
    return errors

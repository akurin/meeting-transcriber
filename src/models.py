"""Domain models shared by the pipeline, exporters, tests and UI."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, TypeVar

T = TypeVar("T")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _from_dict(cls: type[T], data: dict[str, Any] | None) -> T:
    """Build a dataclass from a dict, ignoring unknown keys for forward compat."""
    if data is None:
        return cls()
    fields = {f.name for f in dataclasses.fields(cls)}
    return cls(**{k: v for k, v in data.items() if k in fields})


def _nested(cls: type[T], data: dict[str, Any] | None) -> T:
    return _from_dict(cls, data)


@dataclass
class AudioTrack:
    index: int
    codec: str = ""
    channels: int = 0
    sample_rate: int = 0
    language: str | None = None
    title: str | None = None
    bit_rate: int | None = None
    duration: float | None = None
    is_default: bool = False
    channel_layout: str | None = None

    def label(self) -> str:
        bits = [f"Track {self.index}"]
        if self.language:
            bits.append(self.language)
        if self.channels:
            bits.append("mono" if self.channels == 1 else f"{self.channels} ch")
        if self.codec:
            bits.append(self.codec)
        if self.title:
            bits.append(self.title)
        return " — ".join(bits)


@dataclass
class VideoTrack:
    index: int
    codec: str = ""
    width: int = 0
    height: int = 0
    fps: float | None = None


@dataclass
class MediaInfo:
    path: str
    duration: float = 0.0
    format_name: str = ""
    size_bytes: int = 0
    audio_tracks: list[AudioTrack] = field(default_factory=list)
    video_tracks: list[VideoTrack] = field(default_factory=list)
    has_audio: bool = False

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MediaInfo":
        return cls(
            path=data.get("path", ""),
            duration=float(data.get("duration") or 0.0),
            format_name=data.get("format_name", ""),
            size_bytes=int(data.get("size_bytes") or 0),
            audio_tracks=[_from_dict(AudioTrack, x) for x in data.get("audio_tracks", [])],
            video_tracks=[_from_dict(VideoTrack, x) for x in data.get("video_tracks", [])],
            has_audio=bool(data.get("has_audio", False)),
        )


@dataclass
class Word:
    start: float
    end: float
    word: str
    probability: float | None = None
    speaker_id: str | None = None
    language: str | None = None
    overlap: bool = False
    speaker_candidates: list[str] = field(default_factory=list)

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Word":
        return _from_dict(cls, data)


@dataclass
class TranscriptSegment:
    start: float
    end: float
    speaker_id: str
    text: str
    language: str | None = None
    words: list[Word] = field(default_factory=list)
    confidence: float | None = None
    overlap: bool = False
    speaker_candidates: list[str] = field(default_factory=list)
    source_chunk: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "start": round(self.start, 3),
            "end": round(self.end, 3),
            "speaker_id": self.speaker_id,
            "language": self.language,
            "text": self.text,
            "confidence": None if self.confidence is None else round(self.confidence, 4),
            "overlap": self.overlap,
            "speaker_candidates": list(self.speaker_candidates),
            "words": [w.to_dict() for w in self.words],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TranscriptSegment":
        words = [Word.from_dict(w) for w in data.get("words") or []]
        return cls(
            start=float(data.get("start") or 0.0),
            end=float(data.get("end") or 0.0),
            speaker_id=data.get("speaker_id") or "UNKNOWN",
            text=data.get("text") or "",
            language=data.get("language"),
            words=words,
            confidence=data.get("confidence"),
            overlap=bool(data.get("overlap", False)),
            speaker_candidates=list(data.get("speaker_candidates") or []),
            source_chunk=data.get("source_chunk"),
        )


@dataclass
class DiarizationTurn:
    start: float
    end: float
    speaker_id: str
    overlap: bool = False
    speaker_candidates: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DiarizationTurn":
        return _from_dict(cls, data)


@dataclass
class DiarizationResult:
    turns: list[DiarizationTurn] = field(default_factory=list)
    engine: str = ""
    num_speakers: int = 0
    speakers: list[str] = field(default_factory=list)
    duration: float = 0.0
    warnings: list[str] = field(default_factory=list)
    stats: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "engine": self.engine,
            "num_speakers": self.num_speakers,
            "speakers": list(self.speakers),
            "duration": round(self.duration, 3),
            "warnings": list(self.warnings),
            "stats": dict(self.stats),
            "turns": [t.to_dict() for t in self.turns],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DiarizationResult":
        return cls(
            turns=[DiarizationTurn.from_dict(t) for t in data.get("turns") or []],
            engine=data.get("engine", ""),
            num_speakers=int(data.get("num_speakers") or 0),
            speakers=list(data.get("speakers") or []),
            duration=float(data.get("duration") or 0.0),
            warnings=list(data.get("warnings") or []),
            stats=dict(data.get("stats") or {}),
        )


@dataclass
class TranscriptMetadata:
    title: str = "Meeting transcript"
    recording_filename: str = ""
    recording_duration: float = 0.0
    created_at: str = field(default_factory=utc_now)
    participants: list[str] = field(default_factory=list)
    speaker_count: int = 3
    source_track: int | None = None
    language_mode: str = "hybrid"
    transcriber_model: str = ""
    diarization_engine: str = ""
    app_version: str = "1.0.0"
    summary: str = ""
    warnings: list[str] = field(default_factory=list)
    stats: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TranscriptMetadata":
        return _from_dict(cls, data)


@dataclass
class TranscriptDocument:
    metadata: TranscriptMetadata = field(default_factory=TranscriptMetadata)
    segments: list[TranscriptSegment] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": "1.0",
            "metadata": self.metadata.to_dict(),
            "segments": [s.to_dict() for s in self.segments],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TranscriptDocument":
        return cls(
            metadata=TranscriptMetadata.from_dict(data.get("metadata") or {}),
            segments=[TranscriptSegment.from_dict(s) for s in data.get("segments") or []],
        )

    @property
    def duration(self) -> float:
        return self.metadata.recording_duration or (
            max((s.end for s in self.segments), default=0.0)
        )

    def speakers(self) -> list[str]:
        seen: list[str] = []
        for segment in sorted(self.segments, key=lambda s: s.start):
            if segment.speaker_id not in seen:
                seen.append(segment.speaker_id)
        return seen


@dataclass
class JobProgress:
    stage: str = "pending"
    fraction: float = 0.0
    message: str = ""
    updated_at: str = field(default_factory=utc_now)
    done: bool = False
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "JobProgress":
        return _from_dict(cls, data)

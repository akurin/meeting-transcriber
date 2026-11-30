"""Voice activity detection (Silero VAD) shared by ASR and diarization.

Silero is MIT-licensed, runs on CPU, and does not require a Hugging Face token.
Long files are processed in blocks with a small overlap so memory stays bounded.
"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

_MODEL_LOCK = threading.Lock()


@lru_cache(maxsize=1)
def _load_silero():
    from silero_vad import load_silero_vad

    with _MODEL_LOCK:
        return load_silero_vad()


@dataclass
class SpeechInterval:
    start: float
    end: float

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)

    def to_dict(self) -> dict:
        return {"start": round(self.start, 3), "end": round(self.end, 3)}


def _detect_block(audio: np.ndarray, sample_rate: int, **kwargs) -> list[tuple[float, float]]:
    import torch
    from silero_vad import get_speech_timestamps

    model = _load_silero()
    tensor = torch.from_numpy(audio.astype(np.float32, copy=False))
    with torch.no_grad():
        stamps = get_speech_timestamps(
            tensor,
            model,
            sampling_rate=sample_rate,
            return_seconds=False,
            **kwargs,
        )
    return [(s["start"] / sample_rate, s["end"] / sample_rate) for s in stamps]


def detect_speech(
    path: str | Path,
    sample_rate: int = 16000,
    min_speech_seconds: float = 0.25,
    min_silence_seconds: float = 0.30,
    speech_pad_seconds: float = 0.12,
    block_seconds: float = 600.0,
    progress=None,
) -> list[SpeechInterval]:
    """Return merged speech intervals in seconds."""
    import soundfile as sf

    source = Path(path)
    with sf.SoundFile(str(source)) as fh:
        if fh.samplerate != sample_rate:
            raise ValueError(
                f"VAD expects {sample_rate} Hz audio, got {fh.samplerate} Hz: {source}"
            )
        total_frames = len(fh)
        duration = total_frames / sample_rate
        block_frames = int(block_seconds * sample_rate)
        overlap_frames = int(0.5 * sample_rate)
        raw: list[tuple[float, float]] = []
        position = 0
        while position < total_frames:
            fh.seek(position)
            read_frames = min(block_frames + overlap_frames, total_frames - position)
            audio = fh.read(read_frames, dtype="float32", always_2d=True)
            if audio.size == 0:
                break
            mono = audio.mean(axis=1) if audio.shape[1] > 1 else audio[:, 0]
            offset = position / sample_rate
            try:
                pieces = _detect_block(
                    mono,
                    sample_rate,
                    threshold=0.5,
                    min_speech_duration_ms=int(min_speech_seconds * 1000),
                    min_silence_duration_ms=int(min_silence_seconds * 1000),
                    speech_pad_ms=int(speech_pad_seconds * 1000),
                )
            except Exception as exc:
                logger.error("VAD failed on block at %.1fs: %s", offset, exc)
                raise
            for start, end in pieces:
                # Ignore intervals that live entirely in the overlap of the next
                # block; the next block reports them again at its own offset.
                if position > 0 and start < 0.25:
                    continue
                raw.append((offset + start, offset + end))
            position += block_frames
            if progress:
                progress(min(1.0, position / max(1, total_frames)), "Detecting speech")

    raw = [(max(0.0, s), min(duration, e)) for s, e in raw if e > s]
    raw.sort()
    merged: list[list[float]] = []
    for start, end in raw:
        if merged and start <= merged[-1][1] + 0.05:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    intervals = [
        SpeechInterval(round(s, 3), round(e, 3))
        for s, e in merged
        if e - s >= min_speech_seconds * 0.8
    ]
    logger.info(
        "VAD: %.1fs audio, %d speech interval(s), %.1fs speech (%.0f%%)",
        duration,
        len(intervals),
        sum(i.duration for i in intervals),
        100 * sum(i.duration for i in intervals) / max(duration, 1e-9),
    )
    return intervals

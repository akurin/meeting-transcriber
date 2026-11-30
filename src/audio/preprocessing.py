"""Audio loading, chunking at silence, and small helpers.

Chunking is used for resumability and bounded memory, not for accuracy: cuts are
placed in the quietest 20 ms frame within a search window around the nominal
boundary, so a word is normally not split.  faster-whisper also applies its own
VAD inside each chunk.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator

import numpy as np
import soundfile as sf

from src.errors import AudioPreprocessingError

logger = logging.getLogger(__name__)


@dataclass
class AudioChunk:
    index: int
    path: Path
    start: float
    end: float

    @property
    def duration(self) -> float:
        return self.end - self.start

    def to_dict(self) -> dict:
        return {
            "index": self.index,
            "path": str(self.path),
            "start": self.start,
            "end": self.end,
        }


def wav_duration(path: str | Path) -> float:
    try:
        with sf.SoundFile(str(path)) as fh:
            return len(fh) / float(fh.samplerate)
    except Exception as exc:
        raise AudioPreprocessingError(f"Cannot read audio file {path}: {exc}") from exc


def load_audio(
    path: str | Path, start: float | None = None, end: float | None = None, mono: bool = True
) -> tuple[np.ndarray, int]:
    """Load a span as float32 in [-1, 1].  Spans are read lazily by SoundFile."""
    try:
        with sf.SoundFile(str(path)) as fh:
            rate = fh.samplerate
            start_frame = max(0, int(round((start or 0.0) * rate)))
            end_frame = len(fh) if end is None else min(len(fh), int(round(end * rate)))
            fh.seek(start_frame)
            data = fh.read(frames=max(0, end_frame - start_frame), dtype="float32", always_2d=True)
    except Exception as exc:
        raise AudioPreprocessingError(f"Cannot read audio span from {path}: {exc}") from exc
    if mono:
        data = data.mean(axis=1) if data.shape[1] > 1 else data[:, 0]
    return np.ascontiguousarray(data, dtype=np.float32), rate


def _frame_rms(data: np.ndarray, frame_size: int) -> np.ndarray:
    if data.size == 0:
        return np.zeros(0, dtype=np.float32)
    usable = (data.size // frame_size) * frame_size
    trimmed = data[:usable]
    if trimmed.size == 0:
        return np.array([float(np.sqrt(np.mean(data**2)))], dtype=np.float32)
    frames = trimmed.reshape(-1, frame_size)
    return np.sqrt(np.mean(frames.astype(np.float32) ** 2, axis=1)).astype(np.float32)


def _choose_cut(
    rms: np.ndarray, frame_seconds: float, nominal: float, search_seconds: float
) -> float:
    """Pick the quietest frame center in [nominal-search, nominal+search]."""
    lo = max(0, int((nominal - search_seconds) / frame_seconds))
    hi = min(len(rms), int((nominal + search_seconds) / frame_seconds) + 1)
    if hi <= lo:
        return nominal
    region = rms[lo:hi]
    if region.size == 0:
        return nominal
    best = lo + int(np.argmin(region))
    if float(region.min()) > 0.02:
        logger.debug("No clear silence near %.1fs; cutting at quietest frame (%.3f)", nominal, region.min())
    return best * frame_seconds


def split_audio(
    wav_path: str | Path,
    output_dir: str | Path,
    chunk_seconds: float = 600.0,
    search_seconds: float = 20.0,
    min_chunk_seconds: float = 30.0,
    progress: Callable[[float, str], None] | None = None,
) -> list[AudioChunk]:
    """Split a 16 kHz mono WAV into chunks that start/end near silence."""
    source = Path(wav_path)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if chunk_seconds < 5:
        raise AudioPreprocessingError("chunk_seconds must be >= 5")
    # A minimum chunk longer than the requested chunk size would make the
    # boundary search meaningless (e.g. 20 s chunks in tests).
    min_chunk_seconds = min(min_chunk_seconds, max(5.0, chunk_seconds * 0.6))

    try:
        with sf.SoundFile(str(source)) as fh:
            rate = fh.samplerate
            frames = len(fh)
            if frames == 0:
                raise AudioPreprocessingError(f"Audio file is empty: {source}")
            duration = frames / rate
            if duration <= chunk_seconds:
                target = out_dir / "chunk_0000.wav"
                if not target.exists():
                    fh.seek(0)
                    with sf.SoundFile(
                        str(target), mode="w", samplerate=rate, channels=1, subtype="PCM_16"
                    ) as out:
                        while True:
                            block = fh.read(rate * 60, dtype="float32", always_2d=True)
                            if block.size == 0:
                                break
                            out.write(block.mean(axis=1) if block.shape[1] > 1 else block[:, 0])
                if progress:
                    progress(1.0, "Audio prepared")
                return [AudioChunk(0, target, 0.0, duration)]

            # First pass: per-20ms RMS, streamed so a multi-hour WAV never has to
            # be held in RAM as float32.
            frame_seconds = 0.02
            frame_size = max(1, int(rate * frame_seconds))
            rms_parts: list[np.ndarray] = []
            fh.seek(0)
            while True:
                block = fh.read(rate * 120, dtype="float32", always_2d=False)
                if block.size == 0:
                    break
                if block.ndim > 1:
                    block = block.mean(axis=1)
                rms_parts.append(_frame_rms(block, frame_size))
            rms = np.concatenate(rms_parts) if rms_parts else np.zeros(0, dtype=np.float32)

            boundaries = [0.0]
            nominal = float(chunk_seconds)
            while nominal < duration - min_chunk_seconds:
                cut = _choose_cut(rms, frame_seconds, nominal, search_seconds)
                cut = max(boundaries[-1] + min_chunk_seconds, min(duration, cut))
                boundaries.append(float(cut))
                nominal = cut + chunk_seconds
            boundaries.append(float(duration))
            boundaries = sorted(set(round(b, 3) for b in boundaries))

            chunks: list[AudioChunk] = []
            fh.seek(0)
            current_frame = 0
            for idx in range(len(boundaries) - 1):
                start_s, end_s = boundaries[idx], boundaries[idx + 1]
                start_frame = int(round(start_s * rate))
                end_frame = int(round(end_s * rate))
                if start_frame > current_frame:
                    fh.seek(start_frame)
                target = out_dir / f"chunk_{idx:04d}.wav"
                with sf.SoundFile(
                    str(target), mode="w", samplerate=rate, channels=1, subtype="PCM_16"
                ) as out:
                    remaining = end_frame - start_frame
                    while remaining > 0:
                        block = fh.read(
                            min(rate * 60, remaining), dtype="float32", always_2d=True
                        )
                        if block.size == 0:
                            break
                        mono = block.mean(axis=1) if block.shape[1] > 1 else block[:, 0]
                        out.write(mono)
                        remaining -= len(mono)
                chunks.append(AudioChunk(idx, target, start_s, end_s))
                current_frame = end_frame
                if progress:
                    progress(
                        (idx + 1) / max(1, len(boundaries) - 1),
                        f"Preparing audio chunk {idx + 1}/{len(boundaries) - 1}",
                    )
            logger.info(
                "Split %.1fs audio into %d chunk(s): %s",
                duration,
                len(chunks),
                [(round(c.start, 1), round(c.end, 1)) for c in chunks],
            )
            return chunks
    except AudioPreprocessingError:
        raise
    except Exception as exc:
        raise AudioPreprocessingError(f"Failed to split {source}: {exc}") from exc


def iter_windows(
    path: str | Path, window_seconds: float, step_seconds: float
) -> Iterator[tuple[float, np.ndarray]]:
    """Yield overlapping windows without loading the whole recording."""
    with sf.SoundFile(str(path)) as fh:
        rate = fh.samplerate
        total = len(fh)
        win = max(1, int(round(window_seconds * rate)))
        step = max(1, int(round(step_seconds * rate)))
        pos = 0
        while pos < total:
            fh.seek(pos)
            block = fh.read(win, dtype="float32", always_2d=True)
            if block.size == 0:
                break
            mono = block.mean(axis=1) if block.shape[1] > 1 else block[:, 0]
            yield pos / rate, mono
            if pos + win >= total:
                break
            pos += step


def rms(data: np.ndarray) -> float:
    if data.size == 0:
        return 0.0
    return float(math.sqrt(float(np.mean(data.astype(np.float64) ** 2))))

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from src.audio.extractor import (
    choose_default_track,
    extract_audio,
    probe_media,
)
from src.audio.preprocessing import load_audio, split_audio
from src.errors import AudioExtractionError, MediaProbeError


def _make_two_track_mp4(path: Path) -> None:
    subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            "-f", "lavfi", "-i", "sine=frequency=440:duration=2",
            "-f", "lavfi", "-i", "sine=frequency=880:duration=2",
            "-map", "0:a", "-map", "1:a", "-c:a", "aac", str(path),
        ],
        check=True,
    )


def _dominant_frequency(audio: np.ndarray, rate: int) -> float:
    # Zero-crossing estimate is enough to distinguish 440 vs 880 Hz.
    crossings = np.where(np.diff(np.signbit(audio)))[0]
    if len(crossings) < 2:
        return 0.0
    duration = len(audio) / rate
    return len(crossings) / (2 * duration)


def test_probe_and_track_selection(tmp_path: Path) -> None:
    source = tmp_path / "obs.mp4"
    _make_two_track_mp4(source)
    info = probe_media(source)
    assert info.has_audio
    assert len(info.audio_tracks) == 2
    assert [t.index for t in info.audio_tracks] == [0, 1]
    assert abs(info.duration - 2.0) < 0.2
    selected = choose_default_track(info)
    assert selected is not None and selected.index == 0


def test_extract_second_track_is_16k_mono(tmp_path: Path) -> None:
    source = tmp_path / "obs.mp4"
    _make_two_track_mp4(source)
    output = tmp_path / "second.wav"
    progress = []
    extract_audio(source, output, track_index=1, progress=lambda f, m: progress.append(f))
    info = sf.info(output)
    assert info.samplerate == 16000
    assert info.channels == 1
    assert abs(info.duration - 2.0) < 0.2
    assert progress and progress[-1] == 1.0
    audio, rate = load_audio(output)
    assert _dominant_frequency(audio, rate) == pytest.approx(880, rel=0.1)


def test_extract_rejects_missing_track(tmp_path: Path) -> None:
    source = tmp_path / "obs.mp4"
    _make_two_track_mp4(source)
    with pytest.raises(AudioExtractionError, match="does not exist"):
        extract_audio(source, tmp_path / "x.wav", track_index=9)


def test_probe_corrupt_file(tmp_path: Path) -> None:
    bad = tmp_path / "broken.mp4"
    bad.write_text("this is definitely not a video")
    with pytest.raises(MediaProbeError):
        probe_media(bad)


def test_split_audio_covers_duration_and_cuts_quietly(tmp_path: Path) -> None:
    rate = 16000
    tone = 0.25 * np.sin(2 * np.pi * 300 * np.arange(int(rate * 2.0)) / rate).astype(np.float32)
    silence = np.zeros(int(rate * 1.0), dtype=np.float32)
    audio = np.concatenate([tone, silence, tone, silence, tone, silence, tone])
    source = tmp_path / "long.wav"
    sf.write(source, audio, rate, subtype="PCM_16")
    chunks = split_audio(source, tmp_path / "chunks", chunk_seconds=5, search_seconds=2, min_chunk_seconds=2)
    assert len(chunks) >= 2
    assert chunks[0].start == 0.0
    assert abs(chunks[-1].end - len(audio) / rate) < 0.05
    for chunk in chunks:
        assert chunk.path.exists()
        assert chunk.end > chunk.start
        # Every cut should land in a low-energy frame, not inside a tone.
        data, _ = load_audio(chunk.path)
        assert float(np.sqrt(np.mean(data[: min(len(data), 400)] ** 2))) < 0.2
    total = sum(c.duration for c in chunks)
    assert abs(total - len(audio) / rate) < 0.1


@pytest.mark.parametrize(
    ("suffix", "codec"),
    [
        (".mp3", "libmp3lame"),
        (".m4a", "aac"),
        (".mov", "aac"),
        (".mkv", "libopus"),
    ],
)
def test_supported_input_containers(tmp_path: Path, suffix: str, codec: str) -> None:
    source = tmp_path / f"recording{suffix}"
    subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            "-f", "lavfi", "-i", "sine=frequency=330:duration=1.5",
            "-c:a", codec, str(source),
        ],
        check=True,
    )
    info = probe_media(source)
    assert info.has_audio
    output = tmp_path / f"out{suffix}.wav"
    extract_audio(source, output, track_index=info.audio_tracks[0].index)
    with sf.SoundFile(str(output)) as fh:
        assert fh.samplerate == 16000
        assert fh.channels == 1
        assert abs(len(fh) / fh.samplerate - 1.5) < 0.2

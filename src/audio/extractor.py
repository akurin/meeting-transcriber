"""FFmpeg-based media inspection and audio extraction.

The original recording is never modified.  All derived files are written to a
job directory.  Track indices are absolute FFmpeg stream indices, which is what
``-map 0:<index>`` expects (OBS files frequently contain several audio tracks).
"""

from __future__ import annotations

import json
import logging
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Callable

import soundfile as sf

from src.errors import AudioExtractionError, MediaProbeError
from src.models import AudioTrack, MediaInfo, VideoTrack

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".mp4", ".mkv", ".mov", ".wav", ".mp3", ".m4a"}
ProgressCallback = Callable[[float, str], None]


def _require_tool(name: str) -> str:
    path = shutil.which(name)
    if not path:
        raise MediaProbeError(
            f"'{name}' was not found on PATH. Install FFmpeg and make sure "
            "ffmpeg/ffprobe are available in the terminal where the app runs. "
            "Windows: winget install Gyan.FFmpeg; Linux: sudo apt install ffmpeg "
            "or sudo dnf install ffmpeg-free; macOS: brew install ffmpeg."
        )
    return path


def _parse_fraction(value: str | None) -> float | None:
    if not value or value in {"0/0", "N/A"}:
        return None
    try:
        if "/" in value:
            num, den = value.split("/", 1)
            return float(num) / float(den)
        return float(value)
    except (ValueError, ZeroDivisionError):
        return None


def probe_media(path: str | Path) -> MediaInfo:
    """Inspect container streams without decoding the whole file."""
    source = Path(path)
    if not source.exists():
        raise MediaProbeError(f"Input file does not exist: {source}")
    if source.suffix.lower() not in SUPPORTED_EXTENSIONS:
        logger.warning("Unusual input extension %s; FFmpeg will still try", source.suffix)
    ffprobe = _require_tool("ffprobe")
    cmd = [
        ffprobe,
        "-v",
        "error",
        "-show_streams",
        "-show_format",
        "-of",
        "json",
        str(source),
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120, check=False)
    except subprocess.TimeoutExpired as exc:
        raise MediaProbeError(f"ffprobe timed out while inspecting {source.name}") from exc
    if proc.returncode != 0:
        raise MediaProbeError(
            f"ffprobe could not read {source.name}. The file may be corrupted or "
            f"use an unsupported codec.\n{proc.stderr.strip()[-1500:]}"
        )
    try:
        data = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise MediaProbeError("ffprobe returned invalid JSON") from exc

    fmt = data.get("format") or {}
    duration = float(fmt.get("duration") or 0.0)
    audio_tracks: list[AudioTrack] = []
    video_tracks: list[VideoTrack] = []
    for stream in data.get("streams") or []:
        codec_type = stream.get("codec_type")
        index = int(stream.get("index", -1))
        stream_duration = float(stream.get("duration") or 0.0)
        if codec_type == "audio":
            tags = stream.get("tags") or {}
            audio_tracks.append(
                AudioTrack(
                    index=index,
                    codec=stream.get("codec_name") or "",
                    channels=int(stream.get("channels") or 0),
                    sample_rate=int(stream.get("sample_rate") or 0),
                    language=tags.get("language"),
                    title=tags.get("title"),
                    bit_rate=int(stream["bit_rate"]) if stream.get("bit_rate") else None,
                    duration=stream_duration or duration or None,
                    is_default=bool(
                        (stream.get("disposition") or {}).get("default", 0)
                    ),
                    channel_layout=stream.get("channel_layout"),
                )
            )
        elif codec_type == "video":
            rate = _parse_fraction(stream.get("avg_frame_rate"))
            video_tracks.append(
                VideoTrack(
                    index=index,
                    codec=stream.get("codec_name") or "",
                    width=int(stream.get("width") or 0),
                    height=int(stream.get("height") or 0),
                    fps=round(rate, 3) if rate else None,
                )
            )
    if not duration:
        durations = [t.duration for t in audio_tracks if t.duration]
        duration = max(durations, default=0.0)

    info = MediaInfo(
        path=str(source.resolve()),
        duration=round(duration, 3),
        format_name=fmt.get("format_name") or "",
        size_bytes=int(fmt.get("size") or source.stat().st_size),
        audio_tracks=audio_tracks,
        video_tracks=video_tracks,
        has_audio=bool(audio_tracks),
    )
    logger.info(
        "Probed %s: %.1fs, %d audio track(s), %d video track(s)",
        source.name,
        info.duration,
        len(audio_tracks),
        len(video_tracks),
    )
    return info


def choose_default_track(info: MediaInfo) -> AudioTrack | None:
    """Prefer the default/first track, but warn when several tracks exist."""
    if not info.audio_tracks:
        return None
    for track in info.audio_tracks:
        if track.is_default:
            return track
    return info.audio_tracks[0]


def extract_audio(
    source: str | Path,
    output: str | Path,
    track_index: int | None = None,
    sample_rate: int = 16000,
    mono: bool = True,
    overwrite: bool = False,
    progress: ProgressCallback | None = None,
    duration_hint: float | None = None,
) -> Path:
    """Extract one audio track into PCM WAV, 16 kHz mono by default.

    Raises:
        AudioExtractionError: for missing/corrupt streams or FFmpeg failures.
    """
    src = Path(source)
    dst = Path(output)
    if not src.exists():
        raise AudioExtractionError(f"Input file does not exist: {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and not overwrite:
        logger.info("Reusing existing extracted audio: %s", dst)
        return dst

    info = probe_media(src)
    if not info.has_audio:
        raise AudioExtractionError(f"{src.name} contains no audio streams")
    if track_index is None:
        track = choose_default_track(info)
        assert track is not None
        track_index = track.index
    if track_index not in {t.index for t in info.audio_tracks}:
        available = ", ".join(str(t.index) for t in info.audio_tracks)
        raise AudioExtractionError(
            f"Audio track {track_index} does not exist in {src.name}. "
            f"Available stream indices: {available}"
        )
    if len(info.audio_tracks) > 1:
        logger.info(
            "Selected audio track %s of %s (use the UI/CLI to select another track)",
            track_index,
            [t.index for t in info.audio_tracks],
        )

    ffmpeg = _require_tool("ffmpeg")
    total_duration = duration_hint or info.duration
    tmp_output = dst.with_suffix(dst.suffix + ".part")
    tmp_output.unlink(missing_ok=True)
    # The destination is a private .part file, so -y is always safe here.  The
    # public destination is only replaced after validation.
    cmd = [
        ffmpeg,
        "-hide_banner",
        "-nostdin",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(src),
        "-map",
        f"0:{track_index}",
        "-vn",
        "-sn",
        "-dn",
        "-ac",
        "1" if mono else "2",
        "-ar",
        str(sample_rate),
        "-c:a",
        "pcm_s16le",
        "-f",
        "wav",
        "-progress",
        "pipe:1",
        "-nostats",
        str(tmp_output),
    ]

    stderr_file = tempfile.NamedTemporaryFile(
        mode="w+", suffix=".ffmpeg.log", delete=False, encoding="utf-8", errors="replace"
    )
    proc: subprocess.Popen[str] | None = None
    try:
        logger.info("Extracting audio track %s -> %s", track_index, dst.name)
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=stderr_file,
            text=True,
            bufsize=1,
        )
        assert proc.stdout is not None
        out_time_re = re.compile(r"^out_time_(?:ms|us)=(\d+)$")
        for line in proc.stdout:
            match = out_time_re.match(line.strip())
            if match and total_duration > 0 and progress:
                seconds = int(match.group(1)) / (1_000_000 if "us=" in line else 1000)
                progress(min(0.99, seconds / total_duration), "Extracting audio")
        return_code = proc.wait()
        stderr_file.flush()
        stderr_file.seek(0)
        stderr = stderr_file.read()
        if return_code != 0:
            raise AudioExtractionError(
                "FFmpeg failed to extract audio. The recording may be corrupted, "
                f"or the selected track may be damaged.\n{stderr.strip()[-2000:]}"
            )
        if not tmp_output.exists() or tmp_output.stat().st_size < 128:
            raise AudioExtractionError(
                f"FFmpeg produced no usable audio for {src.name}. "
                "Try another audio track or check the recording."
            )
        # Validate before moving into place so a partial file is never cached.
        with sf.SoundFile(str(tmp_output)) as audio_file:
            frames = len(audio_file)
            rate = audio_file.samplerate
            channels = audio_file.channels
            if frames == 0 or rate != sample_rate or (mono and channels != 1):
                raise AudioExtractionError(
                    f"Extracted audio failed validation: {frames} frames, "
                    f"{rate} Hz, {channels} channel(s)"
                )
        tmp_output.replace(dst)
        if progress:
            progress(1.0, "Audio extracted")
        logger.info(
            "Extracted %.1fs of audio at %d Hz, %d channel(s): %s",
            frames / rate,
            rate,
            channels,
            dst,
        )
        return dst
    except FileNotFoundError as exc:
        raise AudioExtractionError(
            "FFmpeg executable disappeared while processing the file"
        ) from exc
    finally:
        try:
            if proc is not None and proc.stdout is not None:
                proc.stdout.close()
        except Exception:
            pass
        stderr_file.close()
        Path(stderr_file.name).unlink(missing_ok=True)
        if tmp_output.exists() and tmp_output != dst:
            tmp_output.unlink(missing_ok=True)


def extract_all_tracks(
    source: str | Path, output_dir: str | Path
) -> dict[int, Path]:
    """Utility used by diagnostics: extract every audio track separately."""
    info = probe_media(source)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    result: dict[int, Path] = {}
    for track in info.audio_tracks:
        result[track.index] = extract_audio(
            source,
            out_dir / f"track_{track.index}.wav",
            track_index=track.index,
            overwrite=True,
        )
    return result

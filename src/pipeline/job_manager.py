"""Job directories, checkpoint fingerprints and resumable state."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.config import Settings
from src.export.common import safe_filename
from src.models import utc_now

logger = logging.getLogger(__name__)


def file_fingerprint(path: str | Path, sample_bytes: int = 4 * 1024 * 1024) -> str:
    """Content fingerprint without reading a multi-gigabyte file in full."""
    source = Path(path)
    size = source.stat().st_size
    digest = hashlib.sha256()
    digest.update(str(size).encode())
    with source.open("rb") as fh:
        digest.update(fh.read(sample_bytes))
        if size > sample_bytes * 2:
            fh.seek(size // 2)
            digest.update(fh.read(sample_bytes // 2))
        if size > sample_bytes:
            fh.seek(max(0, size - sample_bytes))
            digest.update(fh.read(sample_bytes))
    return digest.hexdigest()


def _hash_mapping(data: dict[str, Any]) -> str:
    payload = json.dumps(data, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def audio_fingerprint(
    settings: Settings, track_index: int, input_fingerprint: str = ""
) -> dict[str, Any]:
    return {
        "input_fingerprint": input_fingerprint,
        "track_index": track_index,
        "sample_rate": settings.audio.sample_rate,
        "mono": settings.audio.mono,
        "chunk_seconds": settings.audio.chunk_seconds,
        "search_seconds": settings.audio.chunk_search_seconds,
    }


def asr_fingerprint(settings: Settings, glossary_hash: str, track_index: int) -> dict[str, Any]:
    tr = settings.transcription
    return {
        "backend": tr.backend,
        "model": tr.model,
        "mlx_model": tr.mlx_model,
        "compute_type": tr.compute_type,
        "beam_size": tr.beam_size,
        "vad_filter": tr.vad_filter,
        "word_timestamps": tr.word_timestamps,
        "condition_on_previous_text": tr.condition_on_previous_text,
        "language": tr.language,
        "language_mode": tr.language_mode,
        "repair_min_duration": tr.repair_min_duration,
        "latin_ratio_threshold": tr.latin_ratio_threshold,
        "initial_prompt": tr.initial_prompt,
        "glossary_prompt": tr.glossary_prompt,
        "hotwords": tr.hotwords,
        "glossary_hash": glossary_hash,
        "track_index": track_index,
    }


def diarization_fingerprint(settings: Settings, track_index: int) -> dict[str, Any]:
    d = settings.diarization
    return {
        "engine": d.engine,
        "model": d.model,
        "embedding_model": d.embedding_model,
        "num_speakers": d.num_speakers,
        "max_speakers": d.max_speakers,
        "force_num_speakers": d.force_num_speakers,
        "window_seconds": d.window_seconds,
        "step_seconds": d.step_seconds,
        "min_speech_seconds": d.min_speech_seconds,
        "min_turn_seconds": d.min_turn_seconds,
        "min_cluster_seconds": d.min_cluster_seconds,
        "overlap_margin": d.overlap_margin,
        "track_index": track_index,
        "hf_token_available": bool(settings.hf_token()),
    }


def _atomic_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(data, fh, ensure_ascii=False, indent=2, default=str)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except Exception:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


@dataclass
class Job:
    root: Path
    state: dict[str, Any]

    # ------------------------------------------------------------------ paths
    @property
    def id(self) -> str:
        return str(self.state.get("job_id") or self.root.name)

    @property
    def state_path(self) -> Path:
        return self.root / "job.json"

    @property
    def progress_path(self) -> Path:
        return self.root / "progress.json"

    @property
    def result_path(self) -> Path:
        return self.root / "result.json"

    @property
    def log_path(self) -> Path:
        return self.root / "job.log"

    @property
    def audio_dir(self) -> Path:
        return self.root / "audio"

    @property
    def chunk_dir(self) -> Path:
        return self.audio_dir / "chunks"

    @property
    def asr_dir(self) -> Path:
        return self.root / "asr"

    @property
    def diarization_path(self) -> Path:
        return self.root / "diarization.json"

    @property
    def rttm_path(self) -> Path:
        return self.root / "diarization.rttm"

    @property
    def export_dir(self) -> Path:
        return self.root / "exports"

    @property
    def wav_path(self) -> Path:
        return self.audio_dir / "audio.wav"

    def chunk_path(self, index: int) -> Path:
        return self.chunk_dir / f"chunk_{index:04d}.wav"

    def asr_chunk_path(self, index: int) -> Path:
        return self.asr_dir / f"chunk_{index:04d}.json"

    def save_state(self) -> None:
        self.state["updated_at"] = utc_now()
        _atomic_json(self.state_path, self.state)

    def write_json(self, path: Path, data: Any) -> None:
        _atomic_json(path, data)

    @staticmethod
    def read_json(path: Path, default: Any = None) -> Any:
        try:
            with path.open("r", encoding="utf-8") as fh:
                return json.load(fh)
        except FileNotFoundError:
            return default
        except (json.JSONDecodeError, OSError) as exc:
            logger.warning("Ignoring unreadable checkpoint %s: %s", path, exc)
            return default

    def write_progress(self, stage: str, fraction: float, message: str, done: bool = False, error: str | None = None) -> None:
        data = {
            "stage": stage,
            "fraction": round(max(0.0, min(1.0, fraction)), 4),
            "message": message,
            "done": done,
            "error": error,
            "updated_at": utc_now(),
        }
        _atomic_json(self.progress_path, data)

    def read_progress(self) -> dict:
        return self.read_json(self.progress_path, {}) or {}

    def clear_derived(self, keep_audio: bool = True, keep_asr: bool = False, keep_diarization: bool = False) -> None:
        if not keep_asr:
            shutil.rmtree(self.asr_dir, ignore_errors=True)
        if not keep_diarization:
            self.diarization_path.unlink(missing_ok=True)
            self.rttm_path.unlink(missing_ok=True)
        if not keep_audio:
            shutil.rmtree(self.audio_dir, ignore_errors=True)
        self.result_path.unlink(missing_ok=True)
        shutil.rmtree(self.export_dir, ignore_errors=True)


class JobManager:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.jobs_dir = settings.jobs_dir
        self.jobs_dir.mkdir(parents=True, exist_ok=True)

    def open_or_create(
        self,
        input_path: str | Path,
        track_index: int | None = None,
        job_id: str | None = None,
    ) -> Job:
        source = Path(input_path)
        if not source.exists():
            raise FileNotFoundError(f"Input recording not found: {source}")
        fingerprint = file_fingerprint(source)
        if job_id:
            root = self.jobs_dir / safe_filename(job_id)
        else:
            stem = safe_filename(source.stem, "meeting")
            root = self.jobs_dir / f"{stem}-{fingerprint[:10]}"
        root.mkdir(parents=True, exist_ok=True)
        state_path = root / "job.json"
        state: dict[str, Any] = {}
        if state_path.exists():
            state = Job.read_json(state_path, {}) or {}
        state.update(
            {
                "job_id": root.name,
                "input_path": str(source.resolve()),
                "input_filename": source.name,
                "input_size": source.stat().st_size,
                "input_fingerprint": fingerprint,
                "track_index": track_index,
                "app_version": "1.0.0",
                "settings_snapshot": self.settings.to_dict(),
            }
        )
        state.setdefault("created_at", utc_now())
        job = Job(root, state)
        job.save_state()
        logger.info("Job %s at %s", job.id, root)
        return job

    def prepare(
        self,
        job: Job,
        track_index: int,
        media_info: dict | None = None,
        glossary_hash: str = "",
    ) -> Job:
        """Invalidate checkpoints whose inputs changed; keep everything else."""
        audio_fp = _hash_mapping(
            audio_fingerprint(
                self.settings, track_index, job.state.get("input_fingerprint", "")
            )
        )
        asr_fp = _hash_mapping(asr_fingerprint(self.settings, glossary_hash, track_index))
        diar_fp = _hash_mapping(diarization_fingerprint(self.settings, track_index))
        old_audio = job.state.get("audio_fingerprint")
        old_asr = job.state.get("asr_fingerprint")
        old_diar = job.state.get("diarization_fingerprint")
        if old_audio != audio_fp:
            if old_audio is not None:
                logger.info("Audio settings changed; clearing audio/ASR/diarization checkpoints")
                job.clear_derived(keep_audio=False)
            job.state["audio_fingerprint"] = audio_fp
        else:
            if old_asr != asr_fp:
                if old_asr is not None:
                    logger.info("Transcription settings changed; clearing ASR checkpoints")
                    job.clear_derived(keep_audio=True, keep_asr=False, keep_diarization=True)
            if old_diar != diar_fp:
                if old_diar is not None:
                    logger.info("Diarization settings changed; clearing diarization checkpoint")
                    job.clear_derived(keep_audio=True, keep_asr=True, keep_diarization=False)
        job.state["asr_fingerprint"] = asr_fp
        job.state["diarization_fingerprint"] = diar_fp
        job.state["track_index"] = track_index
        if media_info:
            job.state["media_info"] = media_info
        job.save_state()
        return job

    def list_jobs(self, limit: int = 50) -> list[dict[str, Any]]:
        jobs: list[dict[str, Any]] = []
        for state_path in self.jobs_dir.glob("*/job.json"):
            state = Job.read_json(state_path, {}) or {}
            progress = Job.read_json(state_path.parent / "progress.json", {}) or {}
            jobs.append(
                {
                    "job_id": state.get("job_id") or state_path.parent.name,
                    "root": str(state_path.parent),
                    "input_filename": state.get("input_filename", ""),
                    "created_at": state.get("created_at", ""),
                    "updated_at": state.get("updated_at", ""),
                    "stage": progress.get("stage", "pending"),
                    "fraction": progress.get("fraction", 0),
                    "done": progress.get("done", False),
                    "error": progress.get("error"),
                    "has_result": (state_path.parent / "result.json").exists(),
                }
            )
        jobs.sort(key=lambda j: j.get("updated_at") or "", reverse=True)
        return jobs[:limit]

    def load(self, job_id: str) -> Job:
        root = self.jobs_dir / safe_filename(job_id)
        state = Job.read_json(root / "job.json", None)
        if not state:
            raise FileNotFoundError(f"Job not found: {job_id}")
        return Job(root, state)

    @staticmethod
    def delete(job: Job) -> None:
        shutil.rmtree(job.root, ignore_errors=True)

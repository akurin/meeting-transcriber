"""Typed configuration loading for the meeting transcriber.

The YAML file is the single source of truth for defaults.  The UI creates a
modified copy of :class:`Settings` for one job; the YAML file is never mutated.
"""

from __future__ import annotations

import copy
import os
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.yaml"


def _merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = value
    return out


@dataclass
class ProjectSettings:
    name: str = "Meeting Transcriber"


@dataclass
class PathSettings:
    models_dir: str = "models"
    jobs_dir: str = "jobs"


@dataclass
class AudioSettings:
    sample_rate: int = 16000
    mono: bool = True
    chunk_seconds: int = 600
    chunk_search_seconds: int = 20


@dataclass
class TranscriptionSettings:
    # auto -> MLX on Apple Silicon when installed, otherwise faster-whisper CPU
    backend: str = "auto"  # auto | faster-whisper | mlx
    model: str = "large-v3-turbo"
    # Optional HF repo/path for the MLX-converted model. Empty maps common
    # Whisper names to mlx-community repositories.
    mlx_model: str = ""
    device: str = "auto"
    compute_type: str = "auto"
    beam_size: int = 5
    vad_filter: bool = True
    word_timestamps: bool = True
    condition_on_previous_text: bool = False
    language: str = "auto"
    language_mode: str = "adaptive"
    repair_min_duration: float = 1.0
    latin_ratio_threshold: float = 0.60
    initial_prompt: str = ""
    glossary_prompt: bool = True
    hotwords: bool = False
    download_root: str = "models/whisper"
    cpu_threads: int = 0
    num_workers: int = 1


@dataclass
class DiarizationSettings:
    engine: str = "auto"
    model: str = "pyannote/speaker-diarization-3.1"
    embedding_model: str = "pyannote/wespeaker-voxceleb-resnet34-LM"
    # Expected/hint count. When force_num_speakers is false the engine estimates
    # the number of voices up to max_speakers.
    num_speakers: int = 3
    max_speakers: int = 8
    force_num_speakers: bool = False
    device: str = "auto"
    window_seconds: float = 2.5
    step_seconds: float = 0.5
    min_speech_seconds: float = 0.25
    min_turn_seconds: float = 0.35
    min_cluster_seconds: float = 4.0
    overlap_margin: float = 0.27
    hf_token_env: str = "HF_TOKEN"


@dataclass
class AlignmentSettings:
    use_whisperx: bool = False
    whisperx_model_ru: str = "jonatasgrosman/wav2vec2-large-xlsr-53-russian"
    whisperx_model_pl: str = "jonatasgrosman/wav2vec2-large-xlsr-53-polish"


@dataclass
class GlossarySettings:
    fuzzy_threshold: float = 0.82
    min_term_length: int = 4


@dataclass
class ExportSettings:
    docx_page_size: str = "A4"


@dataclass
class LoggingSettings:
    level: str = "INFO"


@dataclass
class Settings:
    project: ProjectSettings = field(default_factory=ProjectSettings)
    paths: PathSettings = field(default_factory=PathSettings)
    audio: AudioSettings = field(default_factory=AudioSettings)
    transcription: TranscriptionSettings = field(default_factory=TranscriptionSettings)
    diarization: DiarizationSettings = field(default_factory=DiarizationSettings)
    alignment: AlignmentSettings = field(default_factory=AlignmentSettings)
    glossary: GlossarySettings = field(default_factory=GlossarySettings)
    export: ExportSettings = field(default_factory=ExportSettings)
    logging: LoggingSettings = field(default_factory=LoggingSettings)

    @classmethod
    def load(cls, path: str | Path | None = None) -> "Settings":
        config_path = Path(path) if path else DEFAULT_CONFIG_PATH
        data: dict[str, Any] = {}
        if config_path.exists():
            with config_path.open("r", encoding="utf-8") as fh:
                loaded = yaml.safe_load(fh) or {}
            if not isinstance(loaded, dict):
                raise ValueError(f"Config root must be a mapping: {config_path}")
            data = loaded
        return cls.from_dict(data)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Settings":
        def make(dc_type, section: str):
            raw = data.get(section) or {}
            if not isinstance(raw, dict):
                raise ValueError(f"Config section '{section}' must be a mapping")
            allowed = {f.name for f in dc_type.__dataclass_fields__.values()}
            unknown = set(raw) - allowed
            if unknown:
                raise ValueError(
                    f"Unknown keys in config section '{section}': {sorted(unknown)}"
                )
            return dc_type(**raw)

        return cls(
            project=make(ProjectSettings, "project"),
            paths=make(PathSettings, "paths"),
            audio=make(AudioSettings, "audio"),
            transcription=make(TranscriptionSettings, "transcription"),
            diarization=make(DiarizationSettings, "diarization"),
            alignment=make(AlignmentSettings, "alignment"),
            glossary=make(GlossarySettings, "glossary"),
            export=make(ExportSettings, "export"),
            logging=make(LoggingSettings, "logging"),
        )

    def to_dict(self) -> dict[str, Any]:
        import dataclasses

        return dataclasses.asdict(self)

    def with_overrides(self, **sections: dict[str, Any]) -> "Settings":
        """Return a copy with nested section overrides (validated by dataclass)."""
        mapping = {
            "project": (self.project, ProjectSettings),
            "paths": (self.paths, PathSettings),
            "audio": (self.audio, AudioSettings),
            "transcription": (self.transcription, TranscriptionSettings),
            "diarization": (self.diarization, DiarizationSettings),
            "alignment": (self.alignment, AlignmentSettings),
            "glossary": (self.glossary, GlossarySettings),
            "export": (self.export, ExportSettings),
            "logging": (self.logging, LoggingSettings),
        }
        updates: dict[str, Any] = {}
        for section, overrides in sections.items():
            if section not in mapping:
                raise ValueError(f"Unknown config section: {section}")
            current, dc_type = mapping[section]
            allowed = {f.name for f in dc_type.__dataclass_fields__.values()}
            unknown = set(overrides) - allowed
            if unknown:
                raise ValueError(f"Unknown keys in '{section}': {sorted(unknown)}")
            updates[section] = replace(current, **overrides)
        return replace(self, **updates)

    def resolve_path(self, value: str) -> Path:
        path = Path(value).expanduser()
        return path if path.is_absolute() else (PROJECT_ROOT / path)

    @property
    def models_dir(self) -> Path:
        return self.resolve_path(self.paths.models_dir)

    @property
    def jobs_dir(self) -> Path:
        return self.resolve_path(self.paths.jobs_dir)

    def hf_token(self) -> str | None:
        return os.environ.get(self.diarization.hf_token_env) or None

    def ensure_directories(self) -> None:
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.jobs_dir.mkdir(parents=True, exist_ok=True)


def resolve_device(requested: str, torch_module=None) -> str:
    """Resolve 'auto' to cuda when usable, otherwise cpu."""
    requested = (requested or "auto").lower()
    if requested in {"cuda", "gpu"}:
        return "cuda"
    if requested == "cpu":
        return "cpu"
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"

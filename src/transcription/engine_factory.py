"""Choose the ASR backend without importing Apple-only packages on other OSes."""

from __future__ import annotations

import importlib.util
import logging
import platform
import sys

from src.config import Settings
from src.errors import ConfigurationError, TranscriptionError
from src.transcription.whisper_engine import WhisperEngine

logger = logging.getLogger(__name__)


def mlx_supported() -> bool:
    """True only on Apple Silicon macOS with mlx-whisper installed."""
    if sys.platform != "darwin":
        return False
    if platform.machine().lower() not in {"arm64", "aarch64"}:
        return False
    if importlib.util.find_spec("mlx_whisper") is None:
        return False
    try:
        import mlx_whisper  # type: ignore  # noqa: F401

        return True
    except Exception:
        return False


def create_transcription_engine(settings: Settings):
    backend = (settings.transcription.backend or "auto").lower()
    if backend not in {"auto", "mlx", "faster-whisper"}:
        raise ConfigurationError(
            f"Unknown transcription.backend '{backend}' "
            "(expected auto, mlx or faster-whisper)"
        )
    if backend == "faster-whisper":
        return WhisperEngine(settings)
    if backend == "mlx":
        if not mlx_supported():
            raise TranscriptionError(
                "transcription.backend=mlx requires macOS on Apple Silicon and "
                "the mlx-whisper package. Run `uv sync --extra mac` on the Mac."
            )
        from src.transcription.mlx_engine import MLXWhisperEngine

        return MLXWhisperEngine(settings)

    # auto: prefer MLX on Apple Silicon, but never let an import problem break
    # the verified CPU path.
    # Only auto-select MLX for model names we can map, or when an explicit
    # MLX repo/path was supplied.  A local CTranslate2 model directory is not
    # an MLX model, so it must stay on faster-whisper.
    if mlx_supported() and (
        settings.transcription.mlx_model.strip()
        or settings.transcription.model in {"large-v3-turbo", "large-v3", "medium", "small", "base", "tiny"}
        or settings.transcription.model.startswith("mlx-community/")
    ):
        try:
            from src.transcription.mlx_engine import MLXWhisperEngine

            engine = MLXWhisperEngine(settings)
            engine.ensure_available()
            return engine
        except Exception as exc:
            logger.warning("MLX backend unavailable; falling back to faster-whisper: %s", exc)
    return WhisperEngine(settings)

from __future__ import annotations

import pytest

from src.config import Settings
from src.errors import TranscriptionError
from src.transcription.engine_factory import (
    create_transcription_engine,
    mlx_supported,
)
from src.transcription.mlx_engine import resolve_mlx_model
from src.transcription.whisper_engine import WhisperEngine


def test_mlx_model_mapping() -> None:
    assert resolve_mlx_model("large-v3-turbo") == "mlx-community/whisper-large-v3-turbo"
    assert resolve_mlx_model("large-v3") == "mlx-community/whisper-large-v3-mlx"
    assert resolve_mlx_model("medium") == "mlx-community/whisper-medium-mlx"
    assert resolve_mlx_model("custom/model") == "custom/model"
    assert resolve_mlx_model("large-v3-turbo", "local/turbo") == "local/turbo"


def test_forced_faster_whisper_backend() -> None:
    settings = Settings.load().with_overrides(transcription={"backend": "faster-whisper"})
    engine = create_transcription_engine(settings)
    assert isinstance(engine, WhisperEngine)
    assert engine.ensure_loaded is not None


def test_auto_backend_on_this_platform() -> None:
    settings = Settings.load().with_overrides(transcription={"backend": "auto"})
    engine = create_transcription_engine(settings)
    # On Linux/Windows the auto path must be the verified CPU backend.
    if not mlx_supported():
        assert isinstance(engine, WhisperEngine)
    else:
        assert engine.__class__.__name__ == "MLXWhisperEngine"


def test_forced_mlx_requires_supported_platform() -> None:
    if mlx_supported():
        pytest.skip("This machine actually supports MLX")
    settings = Settings.load().with_overrides(transcription={"backend": "mlx"})
    with pytest.raises(TranscriptionError, match="Apple Silicon"):
        create_transcription_engine(settings)

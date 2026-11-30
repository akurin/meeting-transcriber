from __future__ import annotations

import sys
import types

import numpy as np

from src.config import Settings
from src.transcription.mlx_engine import MLXWhisperEngine


def test_mlx_output_parsing_preserves_offsets_words_and_scripts(monkeypatch) -> None:
    """Exercise the MLX adapter without importing Apple-only MLX itself."""
    calls = {}

    def fake_transcribe(audio, **kwargs):
        calls.update(kwargs)
        return {
            "language": "ru",
            "segments": [
                {
                    "start": 0.5,
                    "end": 1.5,
                    "text": " Доброе утро, projekt.",
                    "avg_logprob": -0.1,
                    "no_speech_prob": 0.01,
                    "words": [
                        {"word": " Доброе", "start": 0.5, "end": 0.9, "probability": 0.95},
                        {"word": " утро,", "start": 0.9, "end": 1.2, "probability": 0.94},
                        {"word": " projekt.", "start": 1.2, "end": 1.5, "probability": 0.90},
                    ],
                }
            ],
        }

    fake = types.SimpleNamespace(transcribe=fake_transcribe)
    monkeypatch.setitem(sys.modules, "mlx_whisper", fake)
    settings = Settings.load().with_overrides(transcription={"backend": "mlx"})
    engine = MLXWhisperEngine(settings)
    result = engine.transcribe_audio(np.zeros(16000, dtype=np.float32), offset=10.0)

    assert calls["task"] == "transcribe"
    assert calls["word_timestamps"] is True
    assert "beam_size" not in calls  # mlx-whisper 0.4.x has no beam decoder
    assert result.detected_language == "ru"
    assert result.segments[0].start == 10.5
    assert result.segments[0].end == 11.5
    assert result.segments[0].language == "mixed"
    assert len(result.segments[0].words) == 3
    assert result.segments[0].words[-1].word == " projekt."
    assert result.segments[0].confidence == 0.93

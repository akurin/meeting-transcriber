"""Apple Silicon MLX Whisper backend.

MLX runs Whisper on the Apple GPU via unified memory.  This module is imported
only on machines where MLX is installed; importing it on Linux/Windows is safe
because ``mlx_whisper`` itself is imported lazily.

The backend implements the same public surface as
:class:`src.transcription.whisper_engine.WhisperEngine`: ``transcribe_chunk``,
``transcribe_audio``, ``transcribe_file_span`` and ``ensure_loaded``.  When
``mlx-whisper`` is unavailable, ``create_transcription_engine`` falls back to
faster-whisper (or reports a clear error if MLX was explicitly forced).

MLX Whisper does not expose a separate language-detection call, so ``adaptive``
decodes each VAD utterance with ``language=None`` and reads the language chosen
by the model for that utterance.  This is the same per-utterance routing used by
the faster-whisper backend.
"""

from __future__ import annotations

import logging
import math
import time
from pathlib import Path
from typing import Callable

import numpy as np

from src.audio.preprocessing import load_audio
from src.config import Settings
from src.errors import TranscriptionError
from src.transcription import language_detection as langdet
from src.transcription.glossary import Glossary
from src.transcription.whisper_engine import (
    AsrResult,
    AsrSegment,
    AsrWord,
    _looks_hallucinated,
)

logger = logging.getLogger(__name__)

ProgressCallback = Callable[[float, str], None]

MLX_REPOS = {
    "large-v3-turbo": "mlx-community/whisper-large-v3-turbo",
    "large-v3": "mlx-community/whisper-large-v3-mlx",
    "medium": "mlx-community/whisper-medium-mlx",
    "small": "mlx-community/whisper-small-mlx",
    "base": "mlx-community/whisper-base-mlx",
    "tiny": "mlx-community/whisper-tiny-mlx",
}


def resolve_mlx_model(model_name: str, override: str = "") -> str:
    """Map a familiar Whisper name to an MLX-converted Hugging Face repo."""
    if override.strip():
        return override.strip()
    name = model_name.strip()
    if name in MLX_REPOS:
        return MLX_REPOS[name]
    if name.startswith("mlx-community/"):
        return name
    if Path(name).expanduser().exists():
        return name
    # Allow any explicit HF repo or a local directory to pass through.  For an
    # unknown short name, use the common mlx-community convention.
    if "/" in name or name.endswith(".mlx"):
        return name
    return f"mlx-community/whisper-{name}-mlx"


class MLXWhisperEngine:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.model_name = settings.transcription.model
        self.repo = resolve_mlx_model(
            self.model_name, settings.transcription.mlx_model
        )
        self.warnings: list[str] = []
        self._imported = False

    def ensure_available(self) -> None:
        """Verify that mlx_whisper imports, without downloading a model."""
        self._ensure_import()

    def ensure_loaded(self) -> None:
        """Import MLX and download the converted model without decoding audio."""
        self._ensure_import()
        local = Path(self.repo).expanduser()
        if local.exists():
            return
        try:
            from huggingface_hub import snapshot_download

            snapshot_download(repo_id=self.repo)
        except Exception as exc:
            raise TranscriptionError(
                f"Could not download the MLX model '{self.repo}'. Check the model "
                f"name and network/cache access. Original error: {exc}"
            ) from exc

    def _ensure_import(self):
        if self._imported:
            import mlx_whisper  # type: ignore

            return mlx_whisper
        try:
            import mlx_whisper  # type: ignore
        except ImportError as exc:
            raise TranscriptionError(
                "The MLX backend is not installed. On an Apple Silicon Mac run "
                "`uv sync --extra mac`, then select "
                "backend=mlx or leave backend=auto. MLX requires macOS on arm64.\n"
                f"Original error: {exc}"
            ) from exc
        self._imported = True
        logger.info("Using MLX Whisper repo %s", self.repo)
        return mlx_whisper

    # ------------------------------------------------------------------
    def _prompt(self, glossary: Glossary | None, language: str | None) -> str | None:
        parts: list[str] = []
        if self.settings.transcription.initial_prompt:
            parts.append(self.settings.transcription.initial_prompt.strip())
        if glossary and self.settings.transcription.glossary_prompt:
            if language in {"ru", "pl"}:
                text = glossary.prompt_for(language)
            else:
                # MLX detects language internally per call.  A Russian-language
                # lead sentence would bias a Polish utterance, so keep the
                # auto-detection prompt neutral and only provide the vocabulary.
                terms = ", ".join(glossary.all_terms())
                text = f"Terms and names: {terms}." if terms else ""
            if text:
                parts.append(text)
        prompt = ". ".join(p for p in parts if p)
        return prompt[:900] if prompt else None

    def _language_argument(self, language: str | None) -> str | None:
        value = language or self.settings.transcription.language
        if not value or value.lower() in {"auto", "none"}:
            return None
        return value.lower()

    def transcribe_audio(
        self,
        audio: np.ndarray,
        offset: float = 0.0,
        language: str | None = None,
        glossary: Glossary | None = None,
        progress: ProgressCallback | None = None,
        progress_end: float = 1.0,
    ) -> AsrResult:
        if audio is None or audio.size == 0:
            return AsrResult(duration=0.0)
        mlx_whisper = self._ensure_import()
        audio = np.ascontiguousarray(audio, dtype=np.float32)
        language_arg = self._language_argument(language)
        prompt = self._prompt(glossary, language_arg)
        started = time.time()
        try:
            output = mlx_whisper.transcribe(
                audio,
                path_or_hf_repo=self.repo,
                language=language_arg,
                task="transcribe",
                # mlx-whisper 0.4.x implements greedy decoding only; passing
                # beam_size raises NotImplementedError.  The CPU backend keeps
                # Whisper's beam search.
                temperature=(0.0, 0.2, 0.4),
                condition_on_previous_text=self.settings.transcription.condition_on_previous_text,
                initial_prompt=prompt,
                word_timestamps=self.settings.transcription.word_timestamps,
                no_speech_threshold=0.6,
                compression_ratio_threshold=2.4,
                logprob_threshold=-1.0,
                verbose=None,
            )
        except Exception as exc:
            raise TranscriptionError(
                f"MLX Whisper failed to transcribe audio: {exc}. Check that MLX "
                "is installed on macOS arm64 and that the model can be downloaded."
            ) from exc

        duration = len(audio) / 16000
        detected = output.get("language")
        segments: list[AsrSegment] = []
        for raw in output.get("segments") or []:
            text = (raw.get("text") or "").strip()
            if not text:
                continue
            start = float(raw.get("start") or 0.0)
            end = float(raw.get("end") or start)
            if _looks_hallucinated(
                text,
                max(0.0, end - start),
                raw.get("no_speech_prob"),
                raw.get("avg_logprob"),
            ):
                continue
            words: list[AsrWord] = []
            for word in raw.get("words") or []:
                if word.get("start") is None or word.get("end") is None:
                    continue
                token = word.get("word") or ""
                if not token.strip():
                    continue
                words.append(
                    AsrWord(
                        float(word["start"]) + offset,
                        float(word["end"]) + offset,
                        token,
                        float(word["probability"]) if word.get("probability") is not None else None,
                    )
                )
            probabilities = [w.probability for w in words if w.probability is not None]
            if probabilities:
                confidence = float(sum(probabilities) / len(probabilities))
            else:
                avg_log = raw.get("avg_logprob")
                confidence = float(math.exp(avg_log)) if avg_log is not None else None
            segments.append(
                AsrSegment(
                    start=start + offset,
                    end=end + offset,
                    text=text,
                    language=langdet.language_label(text, detected),
                    words=words,
                    confidence=confidence,
                    avg_logprob=raw.get("avg_logprob"),
                    no_speech_prob=raw.get("no_speech_prob"),
                )
            )
            if progress and duration > 0:
                progress(
                    min(progress_end, progress_end * min(1.0, end / duration)),
                    "Transcribing (MLX/Metal)",
                )
        elapsed = time.time() - started
        result = AsrResult(
            segments=segments,
            detected_language=detected,
            language_probability=None,
            duration=duration,
            elapsed=elapsed,
            stats={
                "backend": "mlx",
                "repo": self.repo,
                "audio_seconds": round(duration, 2),
                "elapsed_seconds": round(elapsed, 2),
                "realtime_factor": round(elapsed / duration, 3) if duration else None,
                "segment_count": len(segments),
                "word_count": sum(len(s.words) for s in segments),
            },
        )
        logger.info(
            "MLX ASR pass: %.1fs audio in %.1fs (RTF %.2f), lang=%s",
            duration,
            elapsed,
            elapsed / duration if duration else 0,
            detected,
        )
        return result

    def transcribe_file_span(
        self,
        path: str | Path,
        start: float,
        end: float,
        language: str | None,
        glossary: Glossary | None = None,
        absolute_offset: float | None = None,
    ) -> AsrResult:
        audio, rate = load_audio(path, start, end)
        if rate != 16000:
            raise TranscriptionError(f"Expected 16 kHz audio, got {rate} Hz")
        return self.transcribe_audio(
            audio,
            offset=start if absolute_offset is None else absolute_offset,
            language=language,
            glossary=glossary,
        )

    # ------------------------------------------------------------------
    def transcribe_chunk(
        self,
        chunk_path: str | Path,
        chunk_start: float,
        chunk_end: float,
        glossary: Glossary | None = None,
        mode: str | None = None,
        progress: ProgressCallback | None = None,
    ) -> AsrResult:
        mode = (mode or self.settings.transcription.language_mode).lower()
        if mode not in {"auto", "adaptive", "hybrid", "per_segment", "fixed"}:
            raise TranscriptionError(
                f"Unknown language_mode '{mode}' for MLX backend"
            )
        started = time.time()
        if mode in {"adaptive", "per_segment"}:
            result = self._transcribe_utterances(
                chunk_path, chunk_start, chunk_end, glossary, progress
            )
        else:
            audio, rate = load_audio(chunk_path)
            if rate != 16000:
                raise TranscriptionError(f"Expected 16 kHz audio, got {rate} Hz")
            fixed = None
            if mode == "fixed":
                fixed = self._language_argument(None)
                if not fixed:
                    raise TranscriptionError(
                        "language_mode='fixed' requires transcription.language to be ru, pl or en"
                    )
            result = self.transcribe_audio(
                audio,
                offset=chunk_start,
                language=fixed,
                glossary=glossary,
                progress=progress,
            )
            if mode == "hybrid":
                self._repair_switches(chunk_path, chunk_start, result, glossary)
        result.elapsed = time.time() - started
        result.stats.setdefault("language_mode", mode)
        result.stats.setdefault("backend", "mlx")
        result.stats.setdefault("chunk_start", round(chunk_start, 3))
        result.stats.setdefault("chunk_end", round(chunk_end, 3))
        result.stats["elapsed_seconds"] = round(result.elapsed, 2)
        result.stats["realtime_factor"] = round(
            result.elapsed / max(0.001, chunk_end - chunk_start), 3
        )
        return result

    def _transcribe_utterances(
        self,
        chunk_path: str | Path,
        chunk_start: float,
        chunk_end: float,
        glossary: Glossary | None,
        progress: ProgressCallback | None,
    ) -> AsrResult:
        from src.diarization.vad import detect_speech

        intervals = detect_speech(
            chunk_path,
            min_speech_seconds=0.20,
            min_silence_seconds=0.25,
            progress=(
                (lambda f, m: progress(0.02 + 0.10 * f, "Detecting speech"))
                if progress
                else None
            ),
        )
        chunk_duration = max(0.001, chunk_end - chunk_start)
        if not intervals:
            return AsrResult(duration=chunk_duration, stats={"backend": "mlx"})
        groups = self._group_intervals(intervals, 12.0, 0.6)
        all_segments: list[AsrSegment] = []
        votes: dict[str, float] = {}
        for index, (start, end) in enumerate(groups):
            span_start = max(0.0, start - 0.08)
            span_end = min(chunk_duration, end + 0.08)
            audio, rate = load_audio(chunk_path, span_start, span_end)
            if audio.size == 0:
                continue
            partial = self.transcribe_audio(
                audio,
                offset=chunk_start + span_start,
                language=None,
                glossary=glossary,
            )
            all_segments.extend(partial.segments)
            if partial.detected_language:
                votes[partial.detected_language] = votes.get(
                    partial.detected_language, 0.0
                ) + (end - start)
            if progress:
                progress(
                    0.12 + 0.85 * (index + 1) / len(groups),
                    f"Transcribing utterance {index + 1}/{len(groups)} (MLX)",
                )
        all_segments.sort(key=lambda s: s.start)
        dominant = max(votes, key=votes.get) if votes else None
        return AsrResult(
            segments=all_segments,
            detected_language=dominant,
            language_probability=None,
            duration=chunk_duration,
            stats={
                "backend": "mlx",
                "adaptive_groups": len(groups),
                "language_votes_seconds": {k: round(v, 2) for k, v in votes.items()},
            },
        )

    @staticmethod
    def _group_intervals(intervals, max_group_seconds: float, max_gap_seconds: float):
        groups: list[list[float]] = []
        for interval in intervals:
            if (
                groups
                and interval.start - groups[-1][1] <= max_gap_seconds
                and interval.end - groups[-1][0] <= max_group_seconds
            ):
                groups[-1][1] = interval.end
            else:
                groups.append([interval.start, interval.end])
        return [(float(a), float(b)) for a, b in groups]

    def _repair_switches(
        self,
        chunk_path: str | Path,
        chunk_start: float,
        result: AsrResult,
        glossary: Glossary | None,
    ) -> None:
        cfg = self.settings.transcription
        repaired: list[AsrSegment] = []
        count = 0
        for segment in result.segments:
            target = langdet.needs_redecode(
                segment.text, result.detected_language, cfg.latin_ratio_threshold
            )
            if not target or segment.duration < cfg.repair_min_duration:
                repaired.append(segment)
                continue
            cyr, lat = langdet.script_ratios(segment.text)
            if max(cyr, lat) < 0.80:
                repaired.append(segment)
                continue
            rel_start = max(0.0, segment.start - chunk_start - 0.15)
            rel_end = segment.end - chunk_start + 0.15
            try:
                replacement = self.transcribe_file_span(
                    chunk_path,
                    rel_start,
                    rel_end,
                    language=target,
                    glossary=glossary,
                    absolute_offset=chunk_start + rel_start,
                )
            except Exception as exc:
                logger.warning("MLX re-decode failed at %.1fs: %s", segment.start, exc)
                repaired.append(segment)
                continue
            new_text = " ".join(s.text for s in replacement.segments).strip()
            new_cyr, new_lat = langdet.script_ratios(new_text)
            old = cyr if target == "ru" else lat
            new = new_cyr if target == "ru" else new_lat
            if new_text and new - old > 0.05:
                repaired.extend(replacement.segments)
                count += 1
            else:
                repaired.append(segment)
        result.segments = sorted(repaired, key=lambda s: s.start)
        result.stats["code_switch_repairs"] = count

    def detect_language(self, audio: np.ndarray) -> tuple[str, float, list[tuple[str, float]]]:
        mlx_whisper = self._ensure_import()
        output = mlx_whisper.transcribe(
            np.ascontiguousarray(audio, dtype=np.float32),
            path_or_hf_repo=self.repo,
            language=None,
            task="transcribe",
            word_timestamps=False,
            verbose=None,
        )
        return output.get("language") or "ru", 0.0, []

"""faster-whisper transcription with configurable multilingual strategies.

Primary model: Whisper large-v3-turbo via CTranslate2.  No audio leaves the
machine.  The engine exposes three strategies:

* ``auto``        one pass per chunk with Whisper language detection.
* ``adaptive``    VAD utterances are language-detected independently, adjacent
                  same-language utterances are grouped, and each group is
                  transcribed in its own language.  This is the recommended
                  default for Russian meetings containing whole Polish
                  sentences/phrases; it avoids one bad chunk-level detection
                  forcing the wrong language onto the whole recording.
* ``hybrid``      one auto pass + targeted re-decoding when the produced script
                  contradicts the chunk language (cheap, useful when the chunk
                  language is correct).
* ``per_segment`` each VAD utterance is decoded independently (slowest).

The task is always ``transcribe`` -- never ``translate``.
"""

from __future__ import annotations

import logging
import math
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from src.audio.preprocessing import load_audio
from src.config import Settings, resolve_device
from src.errors import TranscriptionError
from src.models import Word
from src.transcription import language_detection as langdet
from src.transcription.glossary import Glossary

logger = logging.getLogger(__name__)

ProgressCallback = Callable[[float, str], None]
_MODEL_CACHE: dict[tuple, object] = {}
_MODEL_LOCK = threading.Lock()

_HALLUCINATION_PATTERNS = re.compile(
    r"^(субтитры|продолжение следует|спасибо за просмотр|подписывайтесь|"
    r"thank you for watching|subscribe|napisy|dziękuję za uwagę)[.! ]*$",
    re.IGNORECASE,
)


@dataclass
class AsrWord:
    start: float
    end: float
    word: str
    probability: float | None = None

    def shifted(self, offset: float) -> "AsrWord":
        return AsrWord(self.start + offset, self.end + offset, self.word, self.probability)

    def to_model(self) -> Word:
        return Word(
            start=round(self.start, 3),
            end=round(self.end, 3),
            word=self.word,
            probability=None if self.probability is None else round(self.probability, 4),
        )


@dataclass
class AsrSegment:
    start: float
    end: float
    text: str
    language: str | None = None
    words: list[AsrWord] = field(default_factory=list)
    confidence: float | None = None
    avg_logprob: float | None = None
    no_speech_prob: float | None = None

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)

    def shifted(self, offset: float) -> "AsrSegment":
        return AsrSegment(
            start=self.start + offset,
            end=self.end + offset,
            text=self.text,
            language=self.language,
            words=[w.shifted(offset) for w in self.words],
            confidence=self.confidence,
            avg_logprob=self.avg_logprob,
            no_speech_prob=self.no_speech_prob,
        )

    def to_dict(self) -> dict:
        return {
            "start": round(self.start, 3),
            "end": round(self.end, 3),
            "text": self.text,
            "language": self.language,
            "confidence": self.confidence,
            "words": [
                {
                    "start": round(w.start, 3),
                    "end": round(w.end, 3),
                    "word": w.word,
                    "probability": w.probability,
                }
                for w in self.words
            ],
        }

    @classmethod
    def from_dict(cls, data: dict) -> "AsrSegment":
        return cls(
            start=float(data.get("start") or 0.0),
            end=float(data.get("end") or 0.0),
            text=data.get("text") or "",
            language=data.get("language"),
            words=[
                AsrWord(
                    float(w.get("start") or 0.0),
                    float(w.get("end") or 0.0),
                    w.get("word") or "",
                    w.get("probability"),
                )
                for w in data.get("words") or []
            ],
            confidence=data.get("confidence"),
            avg_logprob=data.get("avg_logprob"),
            no_speech_prob=data.get("no_speech_prob"),
        )


@dataclass
class AsrResult:
    segments: list[AsrSegment] = field(default_factory=list)
    detected_language: str | None = None
    language_probability: float | None = None
    duration: float = 0.0
    elapsed: float = 0.0
    warnings: list[str] = field(default_factory=list)
    stats: dict = field(default_factory=dict)
    repairs: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "segments": [s.to_dict() for s in self.segments],
            "detected_language": self.detected_language,
            "language_probability": self.language_probability,
            "duration": self.duration,
            "elapsed": self.elapsed,
            "warnings": self.warnings,
            "stats": self.stats,
            "repairs": self.repairs,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "AsrResult":
        return cls(
            segments=[AsrSegment.from_dict(s) for s in data.get("segments") or []],
            detected_language=data.get("detected_language"),
            language_probability=data.get("language_probability"),
            duration=float(data.get("duration") or 0.0),
            elapsed=float(data.get("elapsed") or 0.0),
            warnings=list(data.get("warnings") or []),
            stats=dict(data.get("stats") or {}),
            repairs=list(data.get("repairs") or []),
        )


def _normalise_for_repeat(text: str) -> str:
    return re.sub(r"\s+", " ", text.casefold()).strip(" .,!?;:")


def _looks_hallucinated(text: str, duration: float, no_speech_prob: float | None, avg_logprob: float | None) -> bool:
    clean = _normalise_for_repeat(text)
    if not clean:
        return True
    if _HALLUCINATION_PATTERNS.match(clean) and (avg_logprob is None or avg_logprob < -0.35):
        return True
    tokens = clean.split()
    if len(tokens) >= 8 and len(set(tokens)) <= max(2, len(tokens) // 6):
        return True
    if (
        duration < 1.0
        and no_speech_prob is not None
        and no_speech_prob > 0.75
        and (avg_logprob is None or avg_logprob < -0.9)
    ):
        return True
    return False


class WhisperEngine:
    def __init__(
        self,
        settings: Settings,
        model_name: str | None = None,
        device: str | None = None,
        compute_type: str | None = None,
    ) -> None:
        self.settings = settings
        self.model_name = model_name or settings.transcription.model
        self.device = resolve_device(device or settings.transcription.device)
        self.requested_compute = compute_type or settings.transcription.compute_type
        self.compute_type = self._resolve_compute_type(self.device, self.requested_compute)
        self.download_root = settings.resolve_path(settings.transcription.download_root)
        self.download_root.mkdir(parents=True, exist_ok=True)
        self._model = None
        self.warnings: list[str] = []

    @staticmethod
    def _resolve_compute_type(device: str, requested: str) -> str:
        requested = (requested or "auto").lower()
        if requested == "auto":
            return "float16" if device == "cuda" else "int8"
        if requested in {"float16", "int8_float16"} and device == "cpu":
            logger.warning("compute_type=%s is not efficient on CPU; using int8", requested)
            return "int8"
        return requested

    @property
    def model(self):
        key = (
            self.model_name,
            self.device,
            self.compute_type,
            str(self.download_root),
            self.settings.transcription.cpu_threads,
        )
        with _MODEL_LOCK:
            if key in _MODEL_CACHE:
                return _MODEL_CACHE[key]
            from faster_whisper import WhisperModel

            logger.info(
                "Loading faster-whisper model '%s' on %s (%s)",
                self.model_name,
                self.device,
                self.compute_type,
            )
            kwargs = dict(
                device=self.device,
                compute_type=self.compute_type,
                download_root=str(self.download_root),
                cpu_threads=self.settings.transcription.cpu_threads,
                num_workers=self.settings.transcription.num_workers,
            )
            try:
                model = WhisperModel(self.model_name, **kwargs)
            except Exception as exc:
                if self.device == "cuda":
                    self.warnings.append(f"CUDA model load failed, falling back to CPU: {exc}")
                    logger.warning(self.warnings[-1])
                    self.device = "cpu"
                    self.compute_type = "int8"
                    key = (self.model_name, "cpu", "int8", str(self.download_root), 0)
                    try:
                        model = WhisperModel(self.model_name, device="cpu", compute_type="int8", download_root=str(self.download_root))
                    except Exception as exc2:
                        raise TranscriptionError(self._load_error(exc2)) from exc2
                else:
                    raise TranscriptionError(self._load_error(exc)) from exc
            _MODEL_CACHE[key] = model
            return model

    def _load_error(self, exc: Exception) -> str:
        return (
            f"Could not load Whisper model '{self.model_name}'. The first run "
            f"downloads the model (large-v3-turbo is about 1.6 GB) and needs "
            f"internet access. Check the model name and the download directory "
            f"'{self.download_root}'.\nOriginal error: {exc}"
        )

    def ensure_loaded(self) -> None:
        """Eagerly load/download the CTranslate2 model (used for progress UX)."""
        _ = self.model

    # --------------------------------------------------------------- prompts
    def _build_prompt(self, glossary: Glossary | None, language_hint: str | None) -> str | None:
        parts: list[str] = []
        if self.settings.transcription.initial_prompt:
            parts.append(self.settings.transcription.initial_prompt.strip())
        if glossary and self.settings.transcription.glossary_prompt:
            gloss_prompt = glossary.prompt_for(language_hint if language_hint in {"ru", "pl"} else None)
            if gloss_prompt:
                parts.append(gloss_prompt)
        prompt = ". ".join(p for p in parts if p)
        return prompt[:900] if prompt else None

    def _hotwords(self, glossary: Glossary | None) -> str | None:
        if not glossary or not self.settings.transcription.hotwords:
            return None
        words = glossary.hotwords()
        return words or None

    # ------------------------------------------------------------- transcribe
    def _language_argument(self, language: str | None) -> str | None:
        lang = language or self.settings.transcription.language
        if not lang or lang.lower() in {"auto", "none"}:
            return None
        return lang.lower()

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
        language_arg = self._language_argument(language)
        prompt = self._build_prompt(glossary, language_arg)
        hotwords = self._hotwords(glossary)
        started = time.time()
        try:
            segments_iter, info = self.model.transcribe(
                audio,
                language=language_arg,
                task="transcribe",
                beam_size=self.settings.transcription.beam_size,
                best_of=self.settings.transcription.beam_size,
                temperature=[0.0, 0.2, 0.4],
                condition_on_previous_text=self.settings.transcription.condition_on_previous_text,
                initial_prompt=prompt,
                hotwords=hotwords,
                word_timestamps=self.settings.transcription.word_timestamps,
                vad_filter=self.settings.transcription.vad_filter,
                vad_parameters={
                    "min_silence_duration_ms": 300,
                    "speech_pad_ms": 200,
                },
                language_detection_threshold=0.5,
                language_detection_segments=1,
                no_speech_threshold=0.6,
                compression_ratio_threshold=2.4,
                log_prob_threshold=-1.0,
            )
            duration = float(getattr(info, "duration", 0.0) or len(audio) / 16000)
            segments: list[AsrSegment] = []
            for segment in segments_iter:
                text = (segment.text or "").strip()
                if not text:
                    continue
                duration_s = max(0.0, float(segment.end) - float(segment.start))
                if _looks_hallucinated(
                    text, duration_s, getattr(segment, "no_speech_prob", None), getattr(segment, "avg_logprob", None)
                ):
                    logger.debug("Dropped probable hallucination at %.1fs: %r", segment.start, text)
                    continue
                words: list[AsrWord] = []
                for word in getattr(segment, "words", None) or []:
                    if word.start is None or word.end is None or not (word.word or "").strip():
                        continue
                    words.append(
                        AsrWord(
                            float(word.start) + offset,
                            float(word.end) + offset,
                            word.word,
                            getattr(word, "probability", None),
                        )
                    )
                probabilities = [w.probability for w in words if w.probability is not None]
                if probabilities:
                    confidence = float(sum(probabilities) / len(probabilities))
                else:
                    avg_log = getattr(segment, "avg_logprob", None)
                    confidence = float(math.exp(avg_log)) if avg_log is not None else None
                segment_language = langdet.language_label(text, getattr(info, "language", None))
                segments.append(
                    AsrSegment(
                        start=float(segment.start) + offset,
                        end=float(segment.end) + offset,
                        text=text,
                        language=segment_language,
                        words=words,
                        confidence=confidence,
                        avg_logprob=getattr(segment, "avg_logprob", None),
                        no_speech_prob=getattr(segment, "no_speech_prob", None),
                    )
                )
                if progress and duration > 0:
                    progress(
                        min(progress_end, progress_end * min(1.0, float(segment.end) / duration)),
                        "Transcribing",
                    )
        except Exception as exc:
            if isinstance(exc, TranscriptionError):
                raise
            raise TranscriptionError(
                f"Whisper failed to transcribe audio: {exc}. If the recording is "
                "very long, try CPU int8 or a smaller model to rule out memory "
                "pressure."
            ) from exc

        elapsed = time.time() - started
        result = AsrResult(
            segments=segments,
            detected_language=getattr(info, "language", None),
            language_probability=getattr(info, "language_probability", None),
            duration=duration,
            elapsed=elapsed,
            stats={
                "audio_seconds": round(duration, 2),
                "elapsed_seconds": round(elapsed, 2),
                "realtime_factor": round(elapsed / duration, 3) if duration else None,
                "segment_count": len(segments),
                "word_count": sum(len(s.words) for s in segments),
            },
        )
        logger.info(
            "ASR pass: %.1fs audio in %.1fs (RTF %.2f), lang=%s p=%.2f, %d segments",
            duration,
            elapsed,
            elapsed / duration if duration else 0,
            result.detected_language,
            result.language_probability or 0,
            len(segments),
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
        result = self.transcribe_audio(
            audio,
            offset=start if absolute_offset is None else absolute_offset,
            language=language,
            glossary=glossary,
        )
        return result

    # ---------------------------------------------------------- chunk-level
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
                "Unknown language_mode '%s' (expected auto, adaptive, hybrid, "
                "per_segment or fixed)" % mode
            )
        started = time.time()
        if mode == "adaptive":
            result = self._transcribe_adaptive(
                chunk_path, chunk_start, chunk_end, glossary, progress
            )
        elif mode == "per_segment":
            result = self._transcribe_per_segment(chunk_path, chunk_start, chunk_end, glossary, progress)
        else:
            audio, rate = load_audio(chunk_path)
            if rate != 16000:
                raise TranscriptionError(f"Expected 16 kHz audio, got {rate} Hz")
            fixed_language = None
            if mode == "fixed":
                fixed_language = self._language_argument(None)
                if not fixed_language:
                    raise TranscriptionError(
                        "language_mode='fixed' requires transcription.language to be ru or pl"
                    )
            result = self.transcribe_audio(
                audio,
                offset=chunk_start,
                language=fixed_language,
                glossary=glossary,
                progress=progress,
            )
            if mode == "hybrid":
                self._repair_code_switches(chunk_path, chunk_start, result, glossary)
        result.elapsed = time.time() - started
        result.stats.setdefault("language_mode", mode)
        result.stats.setdefault("chunk_start", round(chunk_start, 3))
        result.stats.setdefault("chunk_end", round(chunk_end, 3))
        result.stats["elapsed_seconds"] = round(result.elapsed, 2)
        result.stats["realtime_factor"] = round(
            result.elapsed / max(0.001, chunk_end - chunk_start), 3
        )
        return result

    # ----------------------------------------------------- adaptive strategy
    @staticmethod
    def _group_intervals(
        intervals: list,
        max_group_seconds: float,
        max_gap_seconds: float,
    ) -> list[tuple[float, float]]:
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

    def _transcribe_adaptive(
        self,
        chunk_path: str | Path,
        chunk_start: float,
        chunk_end: float,
        glossary: Glossary | None,
        progress: ProgressCallback | None,
    ) -> AsrResult:
        """Detect language per utterance, then transcribe language runs.

        This is the strategy that handles full Polish sentences embedded in a
        Russian meeting.  A single chunk-level detection can pick the wrong
        language and transliterate every Russian word into Polish phonetics
        (and vice versa); detecting each VAD utterance avoids that failure.
        """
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
            return AsrResult(
                duration=chunk_duration,
                stats={"adaptive_groups": 0, "language_votes": {}},
            )
        groups = self._group_intervals(intervals, max_group_seconds=12.0, max_gap_seconds=0.6)
        primary = (
            self.settings.transcription.language
            if self.settings.transcription.language in {"ru", "pl"}
            else "ru"
        )
        detected: list[tuple[float, float, str, float]] = []
        previous_language: str | None = None
        for index, (start, end) in enumerate(groups):
            language = previous_language or primary
            probability = 0.0
            if end - start >= 0.9:
                try:
                    audio, _rate = load_audio(chunk_path, max(0.0, start - 0.05), min(chunk_duration, end + 0.05))
                    lang, prob, _scores = self.detect_language(audio)
                    # Switching away from the meeting's primary language needs
                    # stronger evidence than staying in it.  This prevents a
                    # single ambiguous Russian utterance from being decoded as
                    # Polish (and vice versa) while still catching whole Polish
                    # sentences (typically detected at >0.9 confidence).
                    required = 0.55 if lang == primary else 0.65
                    if prob >= required and lang in {"ru", "pl", "en"}:
                        language, probability = lang, float(prob)
                    else:
                        logger.info(
                            "Low-confidence language detection at %.1fs (%.2f); using %s",
                            chunk_start + start,
                            prob,
                            language,
                        )
                except Exception as exc:
                    logger.warning("Language detection failed at %.1fs: %s", chunk_start + start, exc)
            previous_language = language
            detected.append((start, end, language, probability))
            if progress:
                progress(
                    0.12 + 0.15 * (index + 1) / len(groups),
                    "Detecting language",
                )

        # Merge consecutive utterances of the same language, preserving context
        # while never crossing a language boundary.
        merged: list[list] = []
        for start, end, language, probability in detected:
            if (
                merged
                and merged[-1][2] == language
                and start - merged[-1][1] <= 0.7
                and end - merged[-1][0] <= 30.0
            ):
                merged[-1][1] = end
                merged[-1][3] = max(merged[-1][3], probability)
            else:
                merged.append([start, end, language, probability])

        all_segments: list[AsrSegment] = []
        votes: dict[str, float] = {}
        probability_by_language: dict[str, list[float]] = {}
        for index, (start, end, language, probability) in enumerate(merged):
            padding = 0.08
            span_start = max(0.0, start - padding)
            span_end = min(chunk_duration, end + padding)
            audio, rate = load_audio(chunk_path, span_start, span_end)
            if audio.size == 0:
                continue
            partial = self.transcribe_audio(
                audio,
                offset=chunk_start + span_start,
                language=language,
                glossary=glossary,
            )
            all_segments.extend(partial.segments)
            votes[language] = votes.get(language, 0.0) + (end - start)
            if probability:
                probability_by_language.setdefault(language, []).append(probability)
            if progress:
                progress(
                    0.28 + 0.70 * (index + 1) / len(merged),
                    f"Transcribing {language} segment {index + 1}/{len(merged)}",
                )
        all_segments.sort(key=lambda s: s.start)
        dominant = max(votes, key=votes.get) if votes else None
        probabilities = probability_by_language.get(dominant or "", [])
        return AsrResult(
            segments=all_segments,
            detected_language=dominant,
            language_probability=(sum(probabilities) / len(probabilities) if probabilities else None),
            duration=chunk_duration,
            stats={
                "adaptive_groups": len(merged),
                "language_votes_seconds": {k: round(v, 2) for k, v in votes.items()},
                "language_votes": votes,
            },
        )

    # --------------------------------------------------------- hybrid repair
    def _repair_code_switches(
        self,
        chunk_path: str | Path,
        chunk_start: float,
        result: AsrResult,
        glossary: Glossary | None,
    ) -> None:
        cfg = self.settings.transcription
        if not result.segments:
            return
        original_detected = result.detected_language
        new_segments: list[AsrSegment] = []
        repairs = 0
        for segment in result.segments:
            target = langdet.needs_redecode(
                segment.text,
                original_detected,
                latin_threshold=cfg.latin_ratio_threshold,
            )
            if not target or segment.duration < cfg.repair_min_duration:
                new_segments.append(segment)
                continue
            # Do not fight a genuinely mixed sentence: re-decoding the whole span
            # in one language can erase the other language.  Only repair when one
            # script dominates strongly.
            cyr, lat = langdet.script_ratios(segment.text)
            dominant = max(cyr, lat)
            if dominant < 0.80:
                new_segments.append(segment)
                continue
            try:
                rel_start = max(0.0, segment.start - chunk_start - 0.15)
                rel_end = segment.end - chunk_start + 0.15
                replacement = self.transcribe_file_span(
                    chunk_path,
                    rel_start,
                    rel_end,
                    language=target,
                    glossary=glossary,
                    absolute_offset=chunk_start + rel_start,
                )
            except Exception as exc:
                logger.warning("Code-switch re-decode failed at %.1fs: %s", segment.start, exc)
                new_segments.append(segment)
                continue
            old_cyr, old_lat = cyr, lat
            new_text = " ".join(s.text for s in replacement.segments).strip()
            new_cyr, new_lat = langdet.script_ratios(new_text)
            improved = (new_cyr - old_cyr) if target == "ru" else (new_lat - old_lat)
            detected_ok = replacement.detected_language == target
            if new_text and (improved > 0.05 or (detected_ok and improved > -0.02)):
                # Preserve absolute timing; replacement already has offsets.
                new_segments.extend(replacement.segments)
                repairs += 1
                result.repairs.append(
                    {
                        "start": round(segment.start, 2),
                        "end": round(segment.end, 2),
                        "target_language": target,
                        "old_text": segment.text,
                        "new_text": new_text,
                        "script_improvement": round(improved, 3),
                    }
                )
                logger.info(
                    "Re-decoded %.1f-%.1fs as %s (script improvement %.2f): %r -> %r",
                    segment.start,
                    segment.end,
                    target,
                    improved,
                    segment.text[:80],
                    new_text[:80],
                )
            else:
                new_segments.append(segment)
        result.segments = sorted(new_segments, key=lambda s: s.start)
        result.stats["code_switch_repairs"] = repairs

    # ------------------------------------------------------ per-segment mode
    def _transcribe_per_segment(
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
        )
        # Group short utterances so each decode has some context, but never more
        # than ~15 s (Whisper's window).
        groups: list[tuple[float, float]] = []
        for interval in intervals:
            if groups and interval.start - groups[-1][1] <= 0.5 and interval.end - groups[-1][0] <= 15:
                groups[-1] = (groups[-1][0], interval.end)
            else:
                groups.append((interval.start, interval.end))
        if not groups:
            return AsrResult(duration=chunk_end - chunk_start, stats={"per_segment_groups": 0})
        all_segments: list[AsrSegment] = []
        language_votes: dict[str, int] = {}
        total_duration = max(0.001, chunk_end - chunk_start)
        for index, (start, end) in enumerate(groups):
            audio, rate = load_audio(chunk_path, max(0.0, start - 0.1), min(chunk_end - chunk_start, end + 0.1))
            if audio.size == 0:
                continue
            partial = self.transcribe_audio(
                audio,
                offset=chunk_start + max(0.0, start - 0.1),
                language=None,
                glossary=glossary,
            )
            all_segments.extend(partial.segments)
            if partial.detected_language:
                language_votes[partial.detected_language] = language_votes.get(partial.detected_language, 0) + 1
            if progress:
                progress(min(0.99, (end - chunk_start) / total_duration), "Transcribing utterances")
        all_segments.sort(key=lambda s: s.start)
        detected = max(language_votes, key=language_votes.get) if language_votes else None
        return AsrResult(
            segments=all_segments,
            detected_language=detected,
            language_probability=None,
            duration=chunk_end - chunk_start,
            stats={
                "per_segment_groups": len(groups),
                "language_votes": language_votes,
            },
        )

    # ------------------------------------------------------------ utilities
    def detect_language(self, audio: np.ndarray) -> tuple[str, float, list[tuple[str, float]]]:
        try:
            return self.model.detect_language(audio)
        except Exception as exc:
            raise TranscriptionError(f"Language detection failed: {exc}") from exc

"""End-to-end meeting processing with checkpoints, resume and exports."""

from __future__ import annotations

import hashlib
import json
import logging
import time
from pathlib import Path
from typing import Callable

from src.alignment.word_alignment import segments_from_asr
from src.audio.extractor import choose_default_track, extract_audio, probe_media
from src.audio.preprocessing import AudioChunk, split_audio, wav_duration
from src.config import Settings, resolve_device
from src.diarization.speaker_detection import create_diarizer, write_rttm
from src.errors import (
    AudioExtractionError,
    DiarizationError,
    ExportError,
    TranscriptionError,
)
from src.export.docx_exporter import export_docx
from src.export.json_exporter import export_json
from src.export.txt_exporter import export_txt
from src.logging_utils import attach_job_logger
from src.models import (
    DiarizationResult,
    TranscriptDocument,
    TranscriptMetadata,
    TranscriptSegment,
    utc_now,
)
from src.pipeline.job_manager import Job, JobManager
from src.pipeline.transcript_merger import (
    count_languages,
    merge_transcript,
    speaker_statistics,
)
from src.transcription.glossary import Correction, Glossary
from src.transcription.engine_factory import create_transcription_engine
from src.transcription.whisper_engine import AsrResult

logger = logging.getLogger(__name__)

StatusCallback = Callable[[float, str], None]

_STAGE_RANGES = {
    "probe": (0.00, 0.01),
    "extract": (0.01, 0.06),
    "chunks": (0.06, 0.09),
    "transcribe": (0.09, 0.80),
    "diarize": (0.80, 0.94),
    "merge": (0.94, 0.97),
    "export": (0.97, 1.00),
    "done": (1.00, 1.00),
}


class ProgressReporter:
    def __init__(self, job: Job, callback: StatusCallback | None = None) -> None:
        self.job = job
        self.callback = callback
        self.stage = "probe"
        self.overall = 0.0
        self._last_write = 0.0

    def update(self, stage: str, fraction: float, message: str) -> None:
        low, high = _STAGE_RANGES.get(stage, (0.0, 1.0))
        overall = low + (high - low) * max(0.0, min(1.0, fraction))
        self.stage = stage
        self.overall = overall
        now = time.time()
        if now - self._last_write >= 0.4 or overall >= 1.0 or overall == 0.0:
            self.job.write_progress(stage, overall, message)
            self._last_write = now
        if self.callback:
            self.callback(overall, message)

    def error(self, error: Exception) -> None:
        self.job.write_progress(self.stage, self.overall, "Processing failed", error=str(error))

    def done(self, message: str = "Completed") -> None:
        self.job.write_progress("done", 1.0, message, done=True)
        if self.callback:
            self.callback(1.0, message)


def glossary_fingerprint(glossary: Glossary | None) -> str:
    if glossary is None:
        return ""
    payload = {
        "participants": [(p.name, p.role, p.aliases) for p in glossary.participants],
        "entries": [
            (e.canonical, e.aliases, e.category) for e in glossary.entries
        ],
        "threshold": glossary.fuzzy_threshold,
        "min_length": glossary.min_term_length,
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()


def export_document(
    document: TranscriptDocument,
    output_dir: str | Path,
    settings: Settings,
    speaker_names: dict[str, str] | None = None,
    basename: str = "transcript",
) -> tuple[dict[str, Path], list[str]]:
    """Export all formats, independently.  A failed format never deletes JSON."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    errors: list[str] = []
    exporters = {
        "json": lambda p: export_json(document, p, speaker_names=speaker_names),
        "txt": lambda p: export_txt(document, p, speaker_names=speaker_names),
        "docx": lambda p: export_docx(
            document,
            p,
            speaker_names=speaker_names,
            page_size=settings.export.docx_page_size,
        ),
    }
    for extension, exporter in exporters.items():
        target = out / f"{basename}.{extension}"
        try:
            paths[extension] = exporter(target)
            logger.info("Exported %s -> %s", extension.upper(), target)
        except Exception as exc:
            message = f"{extension.upper()} export failed: {exc}"
            logger.error(message)
            errors.append(message)
    if not paths:
        raise ExportError("All export formats failed; the transcript is still saved as result.json")
    return paths, errors


class MeetingProcessor:
    def __init__(
        self,
        settings: Settings,
        job: Job,
        glossary: Glossary | None = None,
        hf_token: str | None = None,
        speaker_names: dict[str, str] | None = None,
        status_callback: StatusCallback | None = None,
        summary: str = "",
        title: str = "",
    ) -> None:
        self.settings = settings
        self.job = job
        self.glossary = glossary
        self.hf_token = hf_token
        self.speaker_names = speaker_names or {}
        self.reporter = ProgressReporter(job, status_callback)
        self.summary = summary
        self.title = title.strip()
        self.warnings: list[str] = []
        self.manager = JobManager(settings)

    # ------------------------------------------------------------------ run
    def run(
        self,
        input_path: str | Path | None = None,
        track_index: int | None = None,
        force: bool = False,
    ) -> TranscriptDocument:
        started = time.time()
        attach_job_logger(self.job.log_path, self.settings.logging.level)
        self.job.state["summary"] = self.summary
        if self.title:
            self.job.state["title"] = self.title
        elif self.job.state.get("title"):
            self.title = self.job.state["title"]
        source = Path(input_path or self.job.state.get("input_path", ""))
        if not source.exists():
            raise AudioExtractionError(f"Recording not found: {source}")
        try:
            return self._run(source, track_index, force, started)
        except Exception as exc:
            logger.exception("Job %s failed", self.job.id)
            self.reporter.error(exc)
            self.job.state["last_error"] = str(exc)
            self.job.save_state()
            raise

    def _run(self, source: Path, track_index: int | None, force: bool, started: float) -> TranscriptDocument:
        self.reporter.update("probe", 0.1, "Inspecting recording")
        media = probe_media(source)
        if not media.has_audio:
            raise AudioExtractionError(f"{source.name} has no audio stream")
        if track_index is None:
            track_index = self.job.state.get("track_index")
            if track_index not in {t.index for t in media.audio_tracks}:
                default = choose_default_track(media)
                track_index = default.index if default else None
        if track_index is None:
            raise AudioExtractionError("No selectable audio track found")
        chosen = next((t for t in media.audio_tracks if t.index == track_index), None)
        if chosen is None:
            raise AudioExtractionError(
                f"Track {track_index} is not available. Available: "
                f"{[t.index for t in media.audio_tracks]}"
            )
        logger.info(
            "Processing %s (%.1fs), audio track %s of %s",
            source.name,
            media.duration,
            track_index,
            [t.index for t in media.audio_tracks],
        )
        glossary_hash = glossary_fingerprint(self.glossary)
        self.job = self.manager.prepare(
            self.job, track_index, media.to_dict(), glossary_hash
        )
        combined_fp = hashlib.sha256(
            f"{self.job.state.get('asr_fingerprint')}|{self.job.state.get('diarization_fingerprint')}".encode()
        ).hexdigest()

        if (
            not force
            and self.job.result_path.exists()
            and self.job.state.get("result_fingerprint") == combined_fp
        ):
            logger.info("Result checkpoint is current; loading existing transcript")
            document = self.load_document()
            if document is not None:
                if self.summary:
                    document.metadata.summary = self.summary
                if self.title:
                    document.metadata.title = self.title
                self.reporter.update("export", 0.2, "Refreshing exports")
                self._export(document)
                self.reporter.done("Loaded completed transcript")
                return document

        if force:
            logger.info("Force reprocess requested; clearing derived checkpoints")
            self.job.clear_derived(keep_audio=True)
            self.job.state["result_fingerprint"] = None
            self.job.save_state()

        # ---------------------------------------------------------- audio
        self.reporter.update("extract", 0.0, "Extracting audio")
        if self.job.wav_path.exists() and not force:
            try:
                duration = wav_duration(self.job.wav_path)
                logger.info("Reusing extracted audio (%.1fs)", duration)
                self.reporter.update("extract", 1.0, "Audio already extracted")
            except Exception:
                logger.warning("Cached WAV is unreadable; extracting again")
                self.job.wav_path.unlink(missing_ok=True)
        if not self.job.wav_path.exists():
            extract_audio(
                source,
                self.job.wav_path,
                track_index=track_index,
                sample_rate=self.settings.audio.sample_rate,
                mono=self.settings.audio.mono,
                progress=lambda f, m: self.reporter.update(
                    "extract", f, m
                ),
                duration_hint=media.duration,
            )

        # ---------------------------------------------------------- chunks
        self.reporter.update("chunks", 0.0, "Preparing audio chunks")
        chunks = self._chunks(force)
        logger.info(
            "Using %d chunk(s): %s", len(chunks), [(c.start, c.end) for c in chunks]
        )

        # ------------------------------------------------------ transcription
        engine = create_transcription_engine(self.settings)
        needs_model = force or any(
            not (
                (cached := (None if force else self.job.read_json(self.job.asr_chunk_path(chunk.index))))
                and cached.get("fingerprint") == self.job.state.get("asr_fingerprint")
                and cached.get("result")
            )
            for chunk in chunks
        )
        if needs_model:
            self.reporter.update("transcribe", 0.0, "Loading Whisper model (first run downloads it)")
            engine.ensure_loaded()  # download/load failures surface here
        if engine.warnings:
            self.warnings.extend(engine.warnings)
        results: list[AsrResult] = []
        total_chunks = max(1, len(chunks))
        for position, chunk in enumerate(chunks):
            cache_path = self.job.asr_chunk_path(chunk.index)
            cached = None if force else self.job.read_json(cache_path)
            if (
                cached
                and cached.get("fingerprint") == self.job.state.get("asr_fingerprint")
                and cached.get("result")
            ):
                logger.info("Reusing ASR checkpoint for chunk %d", chunk.index)
                results.append(AsrResult.from_dict(cached["result"]))
                self.reporter.update(
                    "transcribe",
                    (position + 1) / total_chunks,
                    f"Loaded transcript chunk {position + 1}/{total_chunks}",
                )
                continue
            self.reporter.update(
                "transcribe",
                position / total_chunks,
                f"Transcribing chunk {position + 1}/{total_chunks}",
            )

            def chunk_progress(fraction: float, message: str, position=position):
                self.reporter.update(
                    "transcribe",
                    (position + fraction) / total_chunks,
                    f"{message} — chunk {position + 1}/{total_chunks}",
                )

            result = engine.transcribe_chunk(
                chunk.path,
                chunk.start,
                chunk.end,
                glossary=self.glossary,
                progress=chunk_progress,
            )
            results.append(result)
            self.job.write_json(
                cache_path,
                {
                    "fingerprint": self.job.state.get("asr_fingerprint"),
                    "chunk": chunk.to_dict(),
                    "result": result.to_dict(),
                    "saved_at": utc_now(),
                },
            )
            logger.info(
                "Chunk %d/%d done: %d segments, lang=%s, RTF=%.2f",
                position + 1,
                total_chunks,
                len(result.segments),
                result.detected_language,
                result.stats.get("realtime_factor") or 0,
            )
        self.warnings.extend(w for r in results for w in r.warnings)
        total_asr_seconds = sum(r.elapsed for r in results)

        # -------------------------------------------------------- diarization
        diarization = self._diarize(force)
        if diarization.warnings:
            self.warnings.extend(diarization.warnings)
        turns = diarization.turns
        if not turns:
            self.warnings.append(
                "Diarization produced no speaker turns. The transcript is kept, but "
                "speaker labels are UNKNOWN. Try the embedding engine or a longer recording."
            )
        elif diarization.num_speakers != self.settings.diarization.num_speakers:
            self.warnings.append(
                f"Detected {diarization.num_speakers} speaker(s); "
                f"{self.settings.diarization.num_speakers} were expected. Check the "
                "speaker assignments manually."
            )

        # -------------------------------------------------------------- merge
        self.reporter.update("merge", 0.1, "Aligning words with speakers")
        all_segments: list[TranscriptSegment] = []
        for chunk_number, result in enumerate(results):
            language_hint = result.detected_language
            use_align = (
                self.settings.alignment.use_whisperx
                and language_hint in {"ru", "pl"}
            )
            converted = segments_from_asr(
                result,
                align=use_align,
                audio_path=str(self.job.wav_path) if use_align else None,
                language=language_hint,
                whisperx_model=(
                    self.settings.alignment.whisperx_model_pl
                    if language_hint == "pl"
                    else self.settings.alignment.whisperx_model_ru
                ),
                device=resolve_device(self.settings.transcription.device),
            )
            for segment in converted:
                segment.source_chunk = chunk_number
            all_segments.extend(converted)

        corrections: list[Correction] = []
        if self.glossary is not None:
            corrections = self.glossary.correct_segments(all_segments)
            if corrections:
                logger.info("Glossary corrected %d token(s)", len(corrections))

        merged = merge_transcript(all_segments, turns)
        if not merged:
            raise TranscriptionError(
                "No speech was transcribed. Check the selected audio track and the "
                "recording; the transcription checkpoints were kept for inspection."
            )
        language_counts = count_languages(merged)
        speaker_stats = speaker_statistics(merged)

        metadata = TranscriptMetadata(
            title=self.title or source.stem or "Meeting transcript",
            recording_filename=source.name,
            recording_duration=round(media.duration or wav_duration(self.job.wav_path), 3),
            created_at=utc_now(),
            participants=self.glossary.participant_names() if self.glossary else [],
            speaker_count=self.settings.diarization.num_speakers,
            source_track=track_index,
            language_mode=self.settings.transcription.language_mode,
            transcriber_model=self.settings.transcription.model,
            diarization_engine=diarization.engine,
            summary=self.summary,
            warnings=list(dict.fromkeys(self.warnings)),
            stats={
                "total_elapsed_seconds": round(time.time() - started, 2),
                "asr_elapsed_seconds": round(total_asr_seconds, 2),
                "audio_seconds": round(metadata_duration(media.duration, self.job.wav_path), 2),
                "chunks": len(chunks),
                "asr_segments": len(all_segments),
                "final_segments": len(merged),
                "language_counts": language_counts,
                "speaker_stats": speaker_stats,
                "code_switch_repairs": sum(
                    int(r.stats.get("code_switch_repairs") or 0) for r in results
                ),
                "glossary_corrections": len(corrections),
                "correction_examples": [c.to_dict() for c in corrections[:30]],
                "diarization": diarization.stats,
                "warnings": list(dict.fromkeys(self.warnings)),
            },
        )
        document = TranscriptDocument(metadata=metadata, segments=merged)
        self._save(document)
        self.job.state["result_fingerprint"] = combined_fp
        self.job.state["completed_at"] = utc_now()
        self.job.save_state()
        self.reporter.update("export", 0.1, "Writing TXT, DOCX and JSON")
        self._export(document)
        self.reporter.done("Completed")
        logger.info(
            "Finished: %.1fs audio, %d segments, speakers=%s, languages=%s, elapsed=%.1fs",
            metadata.recording_duration,
            len(merged),
            sorted({s.speaker_id for s in merged}),
            language_counts,
            time.time() - started,
        )
        return document

    # -------------------------------------------------------------- helpers
    def _chunks(self, force: bool) -> list[AudioChunk]:
        manifest_path = self.job.audio_dir / "chunks.json"
        if not force:
            manifest = self.job.read_json(manifest_path)
            if (
                manifest
                and manifest.get("audio_fingerprint") == self.job.state.get("audio_fingerprint")
                and manifest.get("chunks")
            ):
                chunks = [
                    AudioChunk(
                        int(c["index"]),
                        Path(c["path"]),
                        float(c["start"]),
                        float(c["end"]),
                    )
                    for c in manifest["chunks"]
                ]
                if all(c.path.exists() for c in chunks):
                    logger.info("Reusing %d audio chunk(s) from manifest", len(chunks))
                    return chunks
        chunks = split_audio(
            self.job.wav_path,
            self.job.chunk_dir,
            chunk_seconds=self.settings.audio.chunk_seconds,
            search_seconds=self.settings.audio.chunk_search_seconds,
            progress=lambda f, m: self.reporter.update("chunks", f, m),
        )
        self.job.write_json(
            manifest_path,
            {
                "audio_fingerprint": self.job.state.get("audio_fingerprint"),
                "chunks": [c.to_dict() for c in chunks],
                "saved_at": utc_now(),
            },
        )
        return chunks

    def _diarize(self, force: bool) -> DiarizationResult:
        cached = None if force else self.job.read_json(self.job.diarization_path)
        if (
            cached
            and cached.get("fingerprint") == self.job.state.get("diarization_fingerprint")
            and cached.get("result")
        ):
            logger.info("Reusing diarization checkpoint")
            result = DiarizationResult.from_dict(cached["result"])
            self.reporter.update("diarize", 1.0, "Loaded speaker timeline")
            return result
        try:
            diarizer = create_diarizer(self.settings, token=self.hf_token)
            result = diarizer.diarize(
                self.job.wav_path,
                progress=lambda f, m: self.reporter.update("diarize", f, m),
            )
        except DiarizationError as exc:
            logger.error("Diarization failed; transcript will use UNKNOWN speakers: %s", exc)
            self.warnings.append(f"Speaker diarization failed: {exc}")
            result = DiarizationResult(
                engine="unavailable",
                duration=wav_duration(self.job.wav_path),
                warnings=["Diarization failed; speaker labels are UNKNOWN."],
            )
        # Never cache an engine failure: a later retry (after installing a model
        # or fixing the token) must be able to run again.
        if result.engine != "unavailable":
            self.job.write_json(
                self.job.diarization_path,
                {
                    "fingerprint": self.job.state.get("diarization_fingerprint"),
                    "result": result.to_dict(),
                    "saved_at": utc_now(),
                },
            )
        if result.turns:
            write_rttm(result.turns, self.job.rttm_path, recording_id=self.job.id)
        self.reporter.update("diarize", 1.0, "Speaker timeline ready")
        return result

    def _save(self, document: TranscriptDocument) -> None:
        self.job.write_json(self.job.result_path, document.to_dict())

    def load_document(self) -> TranscriptDocument | None:
        data = self.job.read_json(self.job.result_path)
        if not data:
            return None
        return TranscriptDocument.from_dict(data)

    def _export(self, document: TranscriptDocument) -> None:
        try:
            paths, errors = export_document(
                document,
                self.job.export_dir,
                self.settings,
                speaker_names=self.speaker_names,
                basename="transcript",
            )
        except ExportError as exc:
            logger.error("Export failed, transcript remains in result.json: %s", exc)
            errors = [str(exc)]
            paths = {}
        document.metadata.stats["exports"] = {k: str(v) for k, v in paths.items()}
        if errors:
            document.metadata.stats["export_errors"] = errors
            document.metadata.warnings = list(
                dict.fromkeys([*document.metadata.warnings, *errors])
            )
        self._save(document)
        if errors:
            logger.warning("Some exports failed: %s", errors)


def metadata_duration(media_duration: float, wav_path: Path) -> float:
    if media_duration:
        return media_duration
    try:
        return wav_duration(wav_path)
    except Exception:
        return 0.0


def resume_job(
    settings: Settings,
    job_id: str,
    glossary: Glossary | None = None,
    hf_token: str | None = None,
    speaker_names: dict[str, str] | None = None,
    status_callback: StatusCallback | None = None,
    force: bool = False,
) -> tuple[Job, TranscriptDocument]:
    manager = JobManager(settings)
    job = manager.load(job_id)
    processor = MeetingProcessor(
        settings,
        job,
        glossary=glossary,
        hf_token=hf_token,
        speaker_names=speaker_names,
        status_callback=status_callback,
        summary=job.state.get("summary", ""),
    )
    document = processor.run(force=force)
    return processor.job, document

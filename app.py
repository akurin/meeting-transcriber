"""Local Streamlit interface for the Russian–Polish meeting transcriber.

Everything runs on localhost.  Uploaded media is stored in ./uploads and processed
by local models; no cloud API is used.
"""

from __future__ import annotations

import hashlib
import html
import os
import shutil
from pathlib import Path

import pandas as pd
import streamlit as st

from src.audio.extractor import choose_default_track, probe_media
from src.config import PROJECT_ROOT, Settings
from src.export.common import format_duration, format_timestamp, safe_filename
from src.export.docx_exporter import render_docx
from src.export.json_exporter import render_json
from src.export.txt_exporter import render_txt
from src.logging_utils import configure_logging
from src.models import TranscriptDocument
from src.pipeline.editing import (
    apply_edits,
    apply_speaker_mapping,
    persist_document,
)
from src.pipeline.job_manager import Job, JobManager
from src.pipeline.meeting_processor import MeetingProcessor
from src.transcription.glossary import Glossary
from src.ui.components import (
    group_by_speaker,
    metadata_rows,
    render_dialogue_html,
    segments_to_rows,
    speaker_color,
    speaker_label,
    speaker_summary,
)

st.set_page_config(
    page_title="Meeting Transcriber · RU/PL",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

CSS = """
<style>
.block-container {padding-top: 1.2rem; padding-bottom: 3rem; max-width: 1200px;}
h1, h2, h3 {letter-spacing: -0.01em;}
.hero {padding: 1.1rem 1.3rem; border: 1px solid #dbe3ef; border-radius: 14px;
       background: linear-gradient(120deg,#f7faff,#eef5ff); margin-bottom: 1rem;}
.hero h1 {margin: 0 0 .2rem 0; font-size: 1.8rem;}
.hero p {margin: 0; color: #4a5568;}
.segment {border-left: 4px solid #1f4e79; background: #fbfcfe; padding: .55rem .8rem;
          margin: .45rem 0; border-radius: 0 8px 8px 0;}
.segment-head {display:flex; align-items:baseline; gap:.6rem; flex-wrap:wrap; margin-bottom:.2rem;}
.segment .speaker {font-weight:700; font-size:.92rem;}
.segment .ts {font-size:.78rem; color:#6b7280; font-variant-numeric: tabular-nums;}
.segment .lang-tag {font-size:.68rem; background:#eef2ff; color:#3730a3; padding:.05rem .35rem;
                    border-radius: 999px; text-transform: uppercase;}
.segment .overlap-tag {font-size:.68rem; background:#fff7e6; color:#9a6700; padding:.05rem .35rem;
                       border-radius: 999px;}
.segment-text {font-size:1rem; line-height:1.5; white-space:pre-wrap;}
.empty {padding:1.5rem; text-align:center; color:#6b7280;}
.small-note {font-size:.82rem; color:#6b7280;}
.track-card {background:#f8fafc;border:1px solid #e2e8f0;border-radius:10px;padding:.7rem .9rem;}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

COMMON_MODELS = ["large-v3-turbo", "large-v3", "medium", "small", "base", "tiny"]
LANGUAGE_MODES = ["adaptive", "hybrid", "auto", "per_segment", "fixed"]
LANGUAGES = ["auto", "ru", "pl", "en"]
UPLOAD_DIR = PROJECT_ROOT / "uploads"


def get_settings() -> Settings:
    if "settings" not in st.session_state:
        settings = Settings.load()
        configure_logging(settings.logging.level)
        settings.ensure_directories()
        st.session_state["settings"] = settings
    return st.session_state["settings"]


def _save_upload(upload) -> Path:
    """Copy the Streamlit upload to disk in chunks (large OBS files)."""
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    temporary = UPLOAD_DIR / f".incoming-{os.getpid()}-{safe_filename(upload.name, 'upload')}"
    upload.seek(0)
    with temporary.open("wb") as fh:
        while True:
            chunk = upload.read(8 * 1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
            fh.write(chunk)
    upload.seek(0)
    name = safe_filename(upload.name, "recording")
    target = UPLOAD_DIR / f"{digest.hexdigest()[:16]}_{name}"
    if target.exists():
        temporary.unlink(missing_ok=True)
    else:
        temporary.replace(target)
    return target


def _load_glossary(path: str | Path, settings: Settings) -> Glossary | None:
    try:
        return Glossary.load(
            path,
            fuzzy_threshold=settings.glossary.fuzzy_threshold,
            min_term_length=settings.glossary.min_term_length,
        )
    except Exception as exc:
        st.error(f"Could not read glossary: {exc}")
        return None


def _job_glossary(job: Job, settings: Settings) -> Glossary | None:
    path = job.state.get("glossary_path")
    if path and Path(path).exists():
        return _load_glossary(path, settings)
    return None


def _build_settings() -> Settings:
    settings = get_settings()
    backend = st.session_state.get("backend", settings.transcription.backend)
    model_choice = st.session_state.get("model_choice", settings.transcription.model)
    if model_choice == "custom":
        model = st.session_state.get("custom_model", settings.transcription.model).strip()
    else:
        model = model_choice
    mode = st.session_state.get("language_mode", settings.transcription.language_mode)
    language = st.session_state.get("language", settings.transcription.language)
    device = st.session_state.get("device", settings.transcription.device)
    compute_type = st.session_state.get("compute_type", settings.transcription.compute_type)
    speakers = int(st.session_state.get("speakers", settings.diarization.num_speakers))
    max_speakers = int(st.session_state.get("max_speakers", settings.diarization.max_speakers))
    engine = st.session_state.get("diar_engine", settings.diarization.engine)
    chunk_minutes = float(st.session_state.get("chunk_minutes", settings.audio.chunk_seconds / 60))
    beam_size = int(st.session_state.get("beam_size", settings.transcription.beam_size))
    word_timestamps = bool(st.session_state.get("word_timestamps", True))
    force_speakers = bool(st.session_state.get("force_speakers", settings.diarization.force_num_speakers))
    return settings.with_overrides(
        audio={"chunk_seconds": int(max(1, chunk_minutes) * 60)},
        transcription={
            "backend": backend,
            "model": model,
            "mlx_model": st.session_state.get("mlx_model", settings.transcription.mlx_model),
            "device": device,
            "compute_type": compute_type,
            "language_mode": mode,
            "language": language,
            "beam_size": beam_size,
            "word_timestamps": word_timestamps,
        },
        diarization={
            "engine": engine,
            "num_speakers": speakers,
            "max_speakers": max_speakers,
            "force_num_speakers": force_speakers,
            "device": device,
        },
    )


def _render_header() -> None:
    st.markdown(
        """
<div class="hero">
  <h1>Meeting Transcriber</h1>
  <p>Local Russian–Polish meeting transcription · speaker diarization · word timestamps.
  Audio never leaves this computer.</p>
</div>
""",
        unsafe_allow_html=True,
    )


def _render_sidebar(settings: Settings) -> None:
    with st.sidebar:
        st.title("Settings")
        st.caption("Models run locally. The first run downloads them once.")

        st.subheader("Model")
        backend = st.selectbox(
            "ASR backend",
            ["auto", "mlx", "faster-whisper"],
            index=["auto", "mlx", "faster-whisper"].index(settings.transcription.backend)
            if settings.transcription.backend in {"auto", "mlx", "faster-whisper"}
            else 0,
            key="backend",
            help="auto = MLX (Apple GPU) on Apple Silicon when installed, otherwise faster-whisper CPU. "
            "mlx requires: uv sync --extra mac. faster-whisper is the verified CPU fallback.",
        )
        try:
            from src.transcription.engine_factory import mlx_supported

            mlx_ready = mlx_supported()
        except Exception:
            mlx_ready = False
        if backend == "mlx" and not mlx_ready:
            st.warning("MLX is not available here. On an Apple Silicon Mac run `uv sync --extra mac`.")
        elif backend == "auto" and mlx_ready:
            st.caption("MLX is installed — auto will use Metal on this Mac.")
        elif backend == "auto" and not mlx_ready:
            st.caption("MLX not installed — auto uses faster-whisper on CPU.")
        default_model = settings.transcription.model
        options = COMMON_MODELS + ([] if default_model in COMMON_MODELS else [default_model]) + ["custom"]
        index = options.index(default_model) if default_model in options else 0
        st.selectbox("Whisper model", options, index=index, key="model_choice")
        if st.session_state.get("model_choice") == "custom":
            st.text_input(
                "Custom model name / local path",
                value=settings.transcription.model,
                key="custom_model",
                help="Any faster-whisper model name or a local CTranslate2 model directory.",
            )

        try:
            import torch

            cuda = torch.cuda.is_available()
            gpu_name = torch.cuda.get_device_name(0) if cuda else None
        except Exception:
            cuda, gpu_name = False, None
        st.selectbox(
            "Device",
            ["auto", "cpu", "cuda"],
            index=["auto", "cpu", "cuda"].index(settings.transcription.device)
            if settings.transcription.device in {"auto", "cpu", "cuda"}
            else 0,
            key="device",
            help=f"CUDA detected: {gpu_name}" if cuda else "No CUDA GPU detected. macOS uses MLX (if installed) or CPU for ASR.",
        )
        st.selectbox(
            "Compute precision",
            ["auto", "int8", "float16", "float32", "int8_float16"],
            index=["auto", "int8", "float16", "float32", "int8_float16"].index(
                settings.transcription.compute_type
            )
            if settings.transcription.compute_type in {"auto", "int8", "float16", "float32", "int8_float16"}
            else 0,
            key="compute_type",
            help="auto = float16 on CUDA, int8 on CPU. float16 on CPU is automatically changed to int8.",
        )

        st.subheader("Language handling")
        st.selectbox(
            "Strategy",
            LANGUAGE_MODES,
            index=LANGUAGE_MODES.index(settings.transcription.language_mode),
            key="language_mode",
            help=(
                "adaptive detects each utterance's language and transcribes Russian and "
                "Polish runs separately. hybrid is faster but assumes one chunk-level "
                "language. fixed forces one language."
            ),
        )
        st.selectbox(
            "Fallback / fixed language",
            LANGUAGES,
            index=LANGUAGES.index(settings.transcription.language)
            if settings.transcription.language in LANGUAGES
            else 0,
            key="language",
        )
        if (
            st.session_state.get("language_mode") == "fixed"
            and st.session_state.get("language") == "auto"
        ):
            st.warning("Fixed strategy needs a concrete language (ru, pl or en).")
        st.number_input(
            "Expected speakers",
            min_value=1,
            max_value=10,
            value=settings.diarization.num_speakers,
            step=1,
            key="speakers",
            help="A hint when auto-detection is enabled. Turn on forcing when you know the exact count.",
        )
        st.checkbox(
            "Force exactly this many speakers",
            value=settings.diarization.force_num_speakers,
            key="force_speakers",
            help="Off = estimate 2..max_speakers voices. On = require exactly the number above.",
        )
        st.selectbox(
            "Diarization engine",
            ["auto", "embedding", "pyannote"],
            index=["auto", "embedding", "pyannote"].index(settings.diarization.engine),
            key="diar_engine",
            help="pyannote needs a Hugging Face token and accepted model conditions. "
            "embedding uses the ungated pyannote WeSpeaker model and works offline after download.",
        )
        st.text_input(
            "Hugging Face token (optional)",
            type="password",
            key="hf_token",
            help="Only needed for pyannote/speaker-diarization-3.1. Not saved to disk.",
        )

        with st.expander("Advanced"):
            st.number_input(
                "Maximum speakers when auto-detecting",
                min_value=2,
                max_value=10,
                value=settings.diarization.max_speakers,
                step=1,
                key="max_speakers",
                help="Only used when 'Force exactly this many speakers' is off.",
            )
            st.number_input(
                "Chunk length (minutes)",
                min_value=1.0,
                max_value=60.0,
                value=max(1.0, settings.audio.chunk_seconds / 60),
                step=1.0,
                key="chunk_minutes",
            )
            st.number_input(
                "Beam size",
                min_value=1,
                max_value=10,
                value=settings.transcription.beam_size,
                step=1,
                key="beam_size",
                help="Used by faster-whisper. MLX Whisper 0.4.x uses greedy decoding and ignores this value.",
            )
            st.checkbox("Word-level timestamps", value=True, key="word_timestamps")
            if st.session_state.get("backend") == "mlx":
                st.text_input(
                    "MLX model repo/path (optional)",
                    value=settings.transcription.mlx_model,
                    key="mlx_model",
                    help="Empty uses mlx-community/whisper-large-v3-turbo for the default model.",
                )
            st.checkbox("Reprocess from scratch (ignore checkpoints)", value=False, key="force")

        st.divider()
        st.subheader("Previous jobs")
        manager = JobManager(settings)
        jobs = manager.list_jobs()
        if not jobs:
            st.caption("No jobs yet.")
        else:
            labels = {
                f"{j['input_filename']}  ·  {j['stage']} {int(j['fraction']*100)}%  ·  {j['updated_at'][:16]}": j
                for j in jobs
            }
            choice = st.selectbox("Open a job", ["—"] + list(labels), key="job_choice")
            if st.button("Open selected job", use_container_width=True) and choice != "—":
                selected = labels[choice]
                st.session_state["pending_job_id"] = selected["job_id"]
                try:
                    job = manager.load(selected["job_id"])
                    data = job.read_json(job.result_path)
                    if data:
                        st.session_state["document"] = TranscriptDocument.from_dict(data)
                        st.session_state["job_id"] = job.id
                        st.session_state["speaker_names"] = job.state.get("speaker_names") or {}
                        st.session_state["pending_job_id"] = None
                        st.success(f"Loaded {job.id}")
                    else:
                        st.info("Job has no completed transcript yet. Use Resume in the main panel.")
                except Exception as exc:
                    st.error(f"Could not open job: {exc}")

        st.divider()
        st.caption(
            "Privacy: no cloud transcription. FFmpeg + faster-whisper + pyannote "
            "run in this process. Models are cached in ./models."
        )


def _render_start_panel(settings: Settings) -> None:
    _render_header()
    st.subheader("1 · Choose a recording")
    upload = st.file_uploader(
        "OBS recording (MP4, MKV, MOV, WAV, MP3, M4A)",
        type=["mp4", "mkv", "mov", "wav", "mp3", "m4a"],
        accept_multiple_files=False,
    )
    if upload is not None:
        try:
            path = _save_upload(upload)
            if st.session_state.get("uploaded_path") != str(path):
                info = probe_media(path)
                st.session_state["uploaded_path"] = str(path)
                st.session_state["media_info"] = info
                st.session_state["document"] = None
                st.session_state["job_id"] = None
                # Reset widgets whose options/values belong to the old file.
                st.session_state["meeting_title"] = Path(path).stem.replace("_", " ")
                st.session_state["meeting_summary"] = ""
                default = choose_default_track(info)
                if default is not None:
                    st.session_state["audio_track"] = default.index
        except Exception as exc:
            st.error(f"Could not read the upload: {exc}")
            return

    uploaded_path = st.session_state.get("uploaded_path")
    if not uploaded_path:
        st.info(
            "Upload an OBS recording to begin. The original file is preserved; "
            "audio is extracted to 16 kHz mono WAV in a job folder."
        )
        _render_format_help()
        return
    media = st.session_state.get("media_info")
    if media is None:
        try:
            media = probe_media(uploaded_path)
            st.session_state["media_info"] = media
        except Exception as exc:
            st.error(str(exc))
            return

    st.markdown(
        f"""<div class="track-card"><b>{html.escape(media.path.split('/')[-1])}</b><br>
        Duration: {format_duration(media.duration)} · Audio tracks: {len(media.audio_tracks)} ·
        Video: {'yes' if media.video_tracks else 'no'}</div>""",
        unsafe_allow_html=True,
    )
    if not media.audio_tracks:
        st.error("This file has no audio streams.")
        return
    default_track = choose_default_track(media)
    track_indices = [t.index for t in media.audio_tracks]
    selected_track = st.selectbox(
        "Audio track",
        track_indices,
        index=track_indices.index(default_track.index) if default_track else 0,
        format_func=lambda idx: next(t.label() for t in media.audio_tracks if t.index == idx),
        key="audio_track",
        help="OBS can record multiple tracks (microphone, desktop, mix). Choose the one containing the participants.",
    )

    st.subheader("2 · Meeting details")
    col1, col2 = st.columns([2, 1])
    with col1:
        title = st.text_input(
            "Meeting title",
            value=Path(uploaded_path).stem.replace("_", " "),
            key="meeting_title",
        )
        summary = st.text_area(
            "Optional meeting summary (shown as a separate DOCX section)",
            placeholder="Paste or write a summary. The app does not invent one.",
            height=90,
            key="meeting_summary",
        )
    with col2:
        glossary_file = st.file_uploader(
            "Glossary (optional)",
            type=["yaml", "yml", "json", "csv", "txt"],
            key="glossary_upload",
            help="Participant names, companies, technical terms and expressions.",
        )
    glossary = None
    if glossary_file is not None:
        glossary_dir = UPLOAD_DIR / "glossaries"
        glossary_dir.mkdir(parents=True, exist_ok=True)
        digest = hashlib.sha256(glossary_file.getbuffer()).hexdigest()[:12]
        glossary_path = glossary_dir / f"{digest}_{safe_filename(glossary_file.name, 'glossary')}"
        if not glossary_path.exists():
            glossary_path.write_bytes(bytes(glossary_file.getbuffer()))
        glossary = _load_glossary(glossary_path, settings)
        if glossary:
            st.caption(
                f"Glossary loaded: {len(glossary.all_terms())} terms, "
                f"{len(glossary.participants)} participant(s). Corrections are conservative."
            )
        st.session_state["glossary_path"] = str(glossary_path)
    else:
        st.session_state.pop("glossary_path", None)

    with st.expander("Glossary format"):
        st.code(
            """participants:
  - name: Anna Kowalska
    role: product owner
    aliases: [Анна, Ania]
companies: [Acme Sp. z o.o.]
terms:
  - term: przygotowanie
  - canonical: интеграция
    aliases: [интеграцыя, integracja]
expressions:
  - "na koniec dnia"
""",
            language="yaml",
        )
        st.caption(
            "TXT: one term per line, optional aliases after a colon "
            "(`Piotr: Пётр, Петр`). CSV columns: term, aliases, category."
        )

    st.subheader("3 · Process")
    if st.button("Start transcription", type="primary", use_container_width=True):
        _start_new_job(settings, uploaded_path, selected_track, title, summary, glossary)

    pending = st.session_state.get("pending_job_id")
    if pending:
        st.warning(f"Job `{pending}` is not complete yet.")
        if st.button("Resume processing", type="secondary"):
            _resume_job(settings, pending)
    _render_format_help()


def _render_format_help() -> None:
    with st.expander("What the app does (and does not do)"):
        st.markdown(
            """
- Extracts the selected audio track with FFmpeg to **16 kHz mono WAV** and keeps the original file.
- Transcribes locally with **faster-whisper large-v3-turbo** in `transcribe` mode. Nothing is translated.
- Separates voices with **pyannote.audio** and assigns stable `SPEAKER_01..N` IDs.
- Aligns words to speakers and exports **TXT, DOCX, JSON**.
- Speaker IDs are voice clusters, not real identities. Names are only shown when you supply them.
- A summary is only included if you write/paste one; the app does not fabricate meeting content.
"""
        )


def _run_processor(
    settings: Settings,
    job: Job,
    track_index: int,
    glossary: Glossary | None,
    summary: str,
    force: bool,
    title: str = "",
) -> TranscriptDocument | None:
    hf_token = st.session_state.get("hf_token") or None
    if hf_token:
        os.environ["HF_TOKEN"] = hf_token
    progress_bar = st.progress(0.0)
    status = st.empty()
    details = st.empty()

    def callback(fraction: float, message: str) -> None:
        progress_bar.progress(min(1.0, max(0.0, float(fraction))))
        status.info(message)
        details.caption(f"Job: {job.id} · {int(fraction*100)}%")

    processor = MeetingProcessor(
        settings,
        job,
        glossary=glossary,
        hf_token=hf_token,
        speaker_names=st.session_state.get("speaker_names") or {},
        status_callback=callback,
        summary=summary,
        title=title,
    )
    try:
        document = processor.run(track_index=track_index, force=force)
        progress_bar.progress(1.0)
        status.success(f"Completed · {len(document.segments)} segments · "
                       f"speakers: {', '.join(document.speakers())}")
        st.session_state["document"] = document
        st.session_state["job_id"] = processor.job.id
        st.session_state["pending_job_id"] = None
        st.session_state["speaker_names"] = processor.speaker_names
        return document
    except Exception as exc:
        status.error(f"Processing failed: {exc}")
        st.exception(exc) if os.environ.get("MEETING_DEBUG") else None
        existing = processor.load_document()
        if existing:
            st.warning(
                "The transcript checkpoint was preserved and is shown below. "
                "Fix the error and resume; completed chunks will not be recomputed."
            )
            st.session_state["document"] = existing
            st.session_state["job_id"] = processor.job.id
            st.session_state["pending_job_id"] = processor.job.id
            return existing
        return None


def _start_new_job(
    settings: Settings,
    uploaded_path: str,
    track_index: int,
    title: str,
    summary: str,
    glossary: Glossary | None,
) -> None:
    try:
        active = _build_settings()
        manager = JobManager(active)
        job = manager.open_or_create(uploaded_path, track_index=track_index)
        if glossary and st.session_state.get("glossary_path"):
            source = Path(st.session_state["glossary_path"])
            target = job.root / f"glossary{source.suffix}"
            shutil.copyfile(source, target)
            job.state["glossary_path"] = str(target)
            job.state["glossary_original"] = str(source)
            job.save_state()
        job.state["summary"] = summary
        job.state["title"] = title
        job.save_state()
        st.session_state["speaker_names"] = st.session_state.get("speaker_names") or {}
        _run_processor(
            active,
            job,
            track_index,
            glossary,
            summary,
            bool(st.session_state.get("force", False)),
            title=title,
        )
    except Exception as exc:
        st.error(f"Could not start the job: {exc}")


def _resume_job(settings: Settings, job_id: str) -> None:
    manager = JobManager(settings)
    job = manager.load(job_id)
    active = _build_settings()
    if job.state.get("settings_snapshot") != active.to_dict():
        st.warning(
            "Current settings differ from the original job settings. Changed phases "
            "will be reprocessed; unchanged checkpoints are reused."
        )
    glossary = _job_glossary(job, active)
    summary = job.state.get("summary", "")
    title = job.state.get("title", "")
    track = job.state.get("track_index")
    _run_processor(active, job, track, glossary, summary, False, title=title)


def _render_transcript(settings: Settings) -> None:
    document: TranscriptDocument | None = st.session_state.get("document")
    if document is None:
        pending = st.session_state.get("pending_job_id")
        if pending:
            st.info(f"Job `{pending}` is waiting. Use Resume processing above.")
        return
    names: dict[str, str] = st.session_state.get("speaker_names") or {}
    job_id = st.session_state.get("job_id")
    manager = JobManager(settings)
    job = None
    if job_id:
        try:
            job = manager.load(job_id)
        except Exception:
            job = None

    meta = document.metadata
    cols = st.columns(4)
    cols[0].metric("Duration", format_duration(meta.recording_duration))
    cols[1].metric("Segments", len(document.segments))
    cols[2].metric("Speakers", len(document.speakers()))
    cols[3].metric("Languages", ", ".join(sorted({s.language for s in document.segments if s.language})) or "—")
    if meta.warnings:
        with st.expander(f"Processing notes ({len(meta.warnings)})", expanded=False):
            for warning in meta.warnings:
                st.warning(warning)

    tabs = st.tabs(["Dialogue", "By speaker", "Edit", "Word timings", "Metadata", "Downloads"])
    with tabs[0]:
        st.markdown(render_dialogue_html(document, names), unsafe_allow_html=True)
    with tabs[1]:
        summary_rows = speaker_summary(document)
        if summary_rows:
            st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)
        grouped = group_by_speaker(document)
        for speaker, segments in grouped.items():
            st.markdown(
                f"### <span style='color:{speaker_color(speaker)}'>{html.escape(speaker_label(speaker, names))}</span>",
                unsafe_allow_html=True,
            )
            speaking = sum(s.end - s.start for s in segments)
            st.caption(f"{len(segments)} segment(s) · {format_duration(speaking)} speaking")
            for segment in segments:
                st.markdown(
                    f"**[{format_timestamp(segment.start)} – {format_timestamp(segment.end)}]** "
                    f"{segment.text}"
                )
    with tabs[2]:
        _render_editor(settings, document, names, job)
    with tabs[3]:
        _render_words(document)
    with tabs[4]:
        _render_metadata(settings, document, names, job)
    with tabs[5]:
        _render_downloads(settings, document, names)


def _render_editor(
    settings: Settings,
    document: TranscriptDocument,
    names: dict[str, str],
    job: Job | None,
) -> None:
    st.caption(
        "Edit text or choose a different speaker. Changing text clears that "
        "segment's word timings so the exported alignment stays consistent. "
        "Saving rewrites result.json first, then all exports."
    )
    speaker_options = sorted(set(document.speakers()) | {f"SPEAKER_{i:02d}" for i in range(1, 11)} | {"UNKNOWN"})
    rows = segments_to_rows(document)
    df = pd.DataFrame(rows)
    edited = st.data_editor(
        df,
        use_container_width=True,
        hide_index=True,
        num_rows="dynamic",
        key=f"transcript_editor_{job.id if job else 'session'}",
        column_config={
            "start": st.column_config.NumberColumn("Start (s)", min_value=0.0, format="%.2f", width="small"),
            "end": st.column_config.NumberColumn("End (s)", min_value=0.0, format="%.2f", width="small"),
            "speaker_id": st.column_config.SelectboxColumn("Speaker", options=speaker_options, required=True, width="medium"),
            "language": st.column_config.SelectboxColumn(
                "Language", options=["", "ru", "pl", "mixed", "en"], width="small"
            ),
            "text": st.column_config.TextColumn("Text", width="large", required=True),
        },
    )
    col1, col2 = st.columns([1, 2])
    with col1:
        if st.button("Save edits", type="primary", use_container_width=True):
            document = apply_edits(document, edited.to_dict("records"))
            if job is not None:
                errors = persist_document(settings, job, document, names)
                if errors:
                    st.warning("Saved, but some exports failed: " + "; ".join(errors))
                else:
                    st.success("Saved and re-exported TXT, DOCX and JSON.")
            else:
                st.success("Edits applied to this session.")
            st.session_state["document"] = document
            st.rerun()
    with col2:
        with st.popover("Bulk speaker relabel"):
            mapping: dict[str, str] = {}
            for speaker in document.speakers():
                target = st.selectbox(
                    f"Replace {speaker} with",
                    ["—"] + speaker_options,
                    key=f"map_{job.id if job else 'session'}_{speaker}",
                )
                if target != "—" and target != speaker:
                    mapping[speaker] = target
            if st.button("Apply relabel") and mapping:
                document = apply_speaker_mapping(document, mapping)
                if job is not None:
                    persist_document(settings, job, document, names)
                st.session_state["document"] = document
                st.rerun()


def _render_words(document: TranscriptDocument) -> None:
    with_words = [(i, s) for i, s in enumerate(document.segments) if s.words]
    if not with_words:
        st.info("No word-level timestamps are available for this transcript.")
        return
    labels = {
        i: f"{i+1:04d} · {format_timestamp(s.start)} · {s.speaker_id} · {s.text[:60]}"
        for i, s in with_words
    }
    selected = st.selectbox("Segment", list(labels), format_func=lambda i: labels[i])
    segment = document.segments[selected]
    df = pd.DataFrame(
        [
            {
                "word": w.word.strip(),
                "start": round(w.start, 3),
                "end": round(w.end, 3),
                "probability": round(w.probability, 3) if w.probability is not None else None,
                "speaker": w.speaker_id,
                "overlap": w.overlap,
            }
            for w in segment.words
        ]
    )
    st.dataframe(df, use_container_width=True, hide_index=True)
    st.caption(
        "Word timings come from faster-whisper's DTW alignment. If WhisperX is "
        "installed and enabled in config.yaml, it is used as a refinement."
    )


def _render_metadata(
    settings: Settings,
    document: TranscriptDocument,
    names: dict[str, str],
    job: Job | None,
) -> None:
    st.subheader("Recording and processing")
    st.table(pd.DataFrame(metadata_rows(document), columns=["Field", "Value"]))
    st.subheader("Speaker names (optional)")
    st.caption(
        "Diarization only knows voices. Enter a name only if you have confirmed who "
        "the speaker is; names are shown in DOCX/TXT/JSON exports."
    )
    updated: dict[str, str] = {}
    for speaker in document.speakers():
        updated[speaker] = st.text_input(
            f"Name for {speaker}",
            value=names.get(speaker, ""),
            key=f"speaker_name_{job.id if job else 'session'}_{speaker}",
            placeholder="not identified",
        ).strip()
    if st.button("Save speaker names"):
        st.session_state["speaker_names"] = {k: v for k, v in updated.items() if v}
        if job is not None:
            persist_document(settings, job, document, st.session_state["speaker_names"])
        st.success("Speaker names saved and exports refreshed.")
        st.rerun()

    st.subheader("Meeting summary (optional)")
    summary = st.text_area(
        "This text appears as a separate DOCX section. The app never generates a summary.",
        value=document.metadata.summary or "",
        height=120,
        key=f"summary_edit_{job.id if job else 'session'}",
    )
    if st.button("Save summary and re-export"):
        document.metadata.summary = summary.strip()
        if job is not None:
            persist_document(settings, job, document, names)
            job.state["summary"] = document.metadata.summary
            job.save_state()
        st.session_state["document"] = document
        st.success("Summary saved and TXT/DOCX/JSON refreshed.")
        st.rerun()

    st.subheader("Statistics")
    st.json(document.metadata.stats)


def _render_downloads(
    settings: Settings,
    document: TranscriptDocument,
    names: dict[str, str],
) -> None:
    base = safe_filename(document.metadata.title or "transcript", "transcript")
    st.caption("Every format preserves the original Cyrillic/Latin text. No translation is applied.")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.download_button(
            "⬇️ TXT",
            data=render_txt(document, speaker_names=names).encode("utf-8"),
            file_name=f"{base}.txt",
            mime="text/plain",
            use_container_width=True,
        )
    with col2:
        st.download_button(
            "⬇️ JSON",
            data=(render_json(document, speaker_names=names) + "\n").encode("utf-8"),
            file_name=f"{base}.json",
            mime="application/json",
            use_container_width=True,
        )
    with col3:
        try:
            docx_bytes = render_docx(
                document,
                speaker_names=names,
                page_size=settings.export.docx_page_size,
            )
            st.download_button(
                "⬇️ DOCX",
                data=docx_bytes,
                file_name=f"{base}.docx",
                mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                use_container_width=True,
            )
        except Exception as exc:
            st.error(f"DOCX generation failed: {exc}")
    if st.session_state.get("job_id"):
        st.caption(
            f"Files are also written to `jobs/{st.session_state['job_id']}/exports/`."
        )


def main() -> None:
    settings = get_settings()
    _render_sidebar(settings)
    _render_start_panel(settings)
    st.divider()
    _render_transcript(settings)


if __name__ == "__main__":
    main()

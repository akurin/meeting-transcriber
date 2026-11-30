"""Headless CLI for batch/local processing.

Examples:
    python scripts/transcribe_cli.py meeting.mkv
    python scripts/transcribe_cli.py meeting.mkv --track 2 --model large-v3-turbo
    python scripts/transcribe_cli.py meeting.mkv --glossary glossary.yaml --speakers 3
    python scripts/transcribe_cli.py --resume JOB_ID
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import Settings  # noqa: E402
from src.logging_utils import configure_logging  # noqa: E402
from src.pipeline.job_manager import JobManager  # noqa: E402
from src.pipeline.meeting_processor import MeetingProcessor  # noqa: E402
from src.transcription.glossary import Glossary  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Local Russian–Polish meeting transcriber")
    parser.add_argument("input", nargs="?", help="OBS recording (mp4/mkv/mov/wav/mp3/m4a)")
    parser.add_argument("--resume", metavar="JOB_ID", help="Resume an existing job")
    parser.add_argument("--track", type=int, help="Absolute FFmpeg audio stream index")
    parser.add_argument("--model", default=None, help="faster-whisper model (default: config)")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default=None)
    parser.add_argument("--compute-type", default=None)
    parser.add_argument(
        "--language-mode",
        choices=["adaptive", "auto", "hybrid", "per_segment", "fixed"],
        default=None,
    )
    parser.add_argument("--language", choices=["auto", "ru", "pl", "en"], default=None)
    parser.add_argument("--speakers", type=int, default=None)
    parser.add_argument("--glossary", help="YAML/JSON/CSV/TXT glossary")
    parser.add_argument("--summary", default="", help="Optional summary for DOCX")
    parser.add_argument("--hf-token", default=os.environ.get("HF_TOKEN"))
    parser.add_argument("--title", default="", help="Meeting title (UI/document metadata)")
    parser.add_argument("--force", action="store_true", help="Ignore checkpoints")
    parser.add_argument("--config", default=None, help="Alternative config.yaml")
    args = parser.parse_args()

    settings = Settings.load(args.config)
    configure_logging(settings.logging.level)
    overrides = {}
    if args.model:
        overrides.setdefault("transcription", {})["model"] = args.model
    if args.device:
        overrides.setdefault("transcription", {})["device"] = args.device
        overrides.setdefault("diarization", {})["device"] = args.device
    if args.compute_type:
        overrides.setdefault("transcription", {})["compute_type"] = args.compute_type
    if args.language_mode:
        overrides.setdefault("transcription", {})["language_mode"] = args.language_mode
    if args.language:
        overrides.setdefault("transcription", {})["language"] = args.language
    if args.speakers:
        overrides.setdefault("diarization", {})["num_speakers"] = args.speakers
    if overrides:
        settings = settings.with_overrides(**overrides)

    glossary = None
    if args.glossary:
        glossary = Glossary.load(
            args.glossary,
            fuzzy_threshold=settings.glossary.fuzzy_threshold,
            min_term_length=settings.glossary.min_term_length,
        )

    manager = JobManager(settings)
    if args.resume:
        job = manager.load(args.resume)
        glossary_path = job.state.get("glossary_path")
        if glossary is None and glossary_path and Path(glossary_path).exists():
            glossary = Glossary.load(
                glossary_path,
                fuzzy_threshold=settings.glossary.fuzzy_threshold,
                min_term_length=settings.glossary.min_term_length,
            )
        track = args.track if args.track is not None else job.state.get("track_index")
        summary = args.summary or job.state.get("summary", "")
        title = args.title or job.state.get("title", "")
    else:
        if not args.input:
            parser.error("input is required unless --resume is used")
        job = manager.open_or_create(args.input, track_index=args.track)
        track = args.track
        summary = args.summary
        title = args.title
        job.state["title"] = title
        job.save_state()
        if glossary and args.glossary:
            import shutil

            target = job.root / f"glossary{Path(args.glossary).suffix}"
            shutil.copyfile(args.glossary, target)
            job.state["glossary_path"] = str(target)
            job.save_state()

    print(f"Job: {job.id}")
    print(f"Directory: {job.root}")
    processor = MeetingProcessor(
        settings,
        job,
        glossary=glossary,
        hf_token=args.hf_token,
        status_callback=lambda fraction, message: print(
            f"\r{int(fraction * 100):3d}%  {message[:100]:<100}", end="", flush=True
        ),
        summary=summary,
        title=title,
    )
    document = processor.run(track_index=track, force=args.force)
    print()
    print(f"Completed: {len(document.segments)} segments, speakers {document.speakers()}")
    for extension in ("txt", "docx", "json"):
        path = job.export_dir / f"transcript.{extension}"
        print(f"  {extension.upper():4s} {path}")


if __name__ == "__main__":
    main()

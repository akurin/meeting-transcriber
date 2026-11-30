"""Benchmark the real pipeline on real Russian/Polish speech.

Usage:
    python scripts/evaluate.py --model large-v3-turbo
    python scripts/evaluate.py --model large-v3-turbo --long
    python scripts/evaluate.py --model small --skip-auto   # faster smoke run

The fixtures are built by scripts/build_test_fixtures.py from Google FLEURS
(real human speech, CC-BY-4.0).  Results are written to reports/.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


from src.audio.preprocessing import wav_duration  # noqa: E402
from src.config import Settings  # noqa: E402
from src.evaluation.metrics import (  # noqa: E402
    diarization_error_rate,
    language_accuracy,
    script_preservation,
    speaker_assignment_accuracy,
    text_metrics,
    timestamp_error,
)
from src.models import TranscriptSegment  # noqa: E402
from src.pipeline.job_manager import JobManager  # noqa: E402
from src.pipeline.meeting_processor import MeetingProcessor  # noqa: E402
from src.transcription.engine_factory import create_transcription_engine  # noqa: E402

FIXTURES = ROOT / "data" / "fixtures"
REPORTS = ROOT / "reports"


def load_manifest(name: str) -> dict:
    return json.loads((FIXTURES / f"{name}.json").read_text(encoding="utf-8"))


def asr_settings(model: str, mode: str, backend: str = "auto") -> Settings:
    return Settings.load().with_overrides(
        transcription={
            "backend": backend,
            "model": model,
            "device": "cpu",
            "compute_type": "int8",
            "language_mode": mode,
            "language": "auto",
        }
    )


def segment_objects(result) -> list[TranscriptSegment]:
    return [
        TranscriptSegment(s.start, s.end, "UNKNOWN", s.text, language=s.language)
        for s in result.segments
    ]


def per_language_wer(meta: dict, result) -> dict:
    output = {}
    for lang in ("ru", "pl"):
        refs = " ".join(t["reference"] for t in meta["turns"] if t.get("lang") == lang)
        if not refs:
            continue
        hyps = " ".join(
            s.text
            for s in result.segments
            if any(
                min(s.end, t["end"]) - max(s.start, t["start"]) > 0.2
                for t in meta["turns"]
                if t.get("lang") == lang
            )
        )
        output[lang] = text_metrics(refs, hyps)
    return output


def evaluate_asr(name: str, model: str, mode: str, backend: str = "auto") -> dict:
    meta = load_manifest(name)
    path = FIXTURES / f"{name}.wav"
    engine = create_transcription_engine(asr_settings(model, mode, backend))
    started = time.time()
    result = engine.transcribe_chunk(path, 0, wav_duration(path), mode=mode)
    elapsed = time.time() - started
    hypothesis = " ".join(s.text for s in result.segments)
    metrics = text_metrics(meta["reference_text"], hypothesis)
    languages = per_language_wer(meta, result)
    expected = meta["turns"][0].get("lang", "ru") if meta.get("turns") else "ru"
    return {
        "fixture": name,
        "mode": mode,
        "model": model,
        "backend": backend,
        "duration_seconds": round(wav_duration(path), 1),
        "elapsed_seconds": round(elapsed, 1),
        "realtime_factor": round(elapsed / max(0.1, wav_duration(path)), 2),
        **metrics,
        "per_language_wer": languages,
        "language_accuracy": language_accuracy(meta["turns"], segment_objects(result)),
        "script_preservation": script_preservation(
            meta["reference_text"], hypothesis, expected
        ),
        "segments": len(result.segments),
        "detected_language": result.detected_language,
        "repairs": result.stats.get("code_switch_repairs"),
        "language_votes": result.stats.get("language_votes_seconds")
        or result.stats.get("language_votes"),
        "sample_hypothesis": hypothesis[:500],
    }


def evaluate_pipeline(
    name: str, model: str, speakers: int, skip_overlap: bool = False, backend: str = "auto"
) -> dict:
    meta = load_manifest(name)
    settings = Settings.load().with_overrides(
        paths={"jobs_dir": str(ROOT / "jobs" / "evaluation")},
        audio={"chunk_seconds": 30},
        transcription={
            "backend": backend,
            "model": model,
            "device": "cpu",
            "compute_type": "int8",
            "language_mode": "adaptive",
            "language": "auto",
        },
        diarization={
            "engine": "embedding",
            "num_speakers": speakers,
            "force_num_speakers": True,
            "device": "cpu",
        },
    )
    manager = JobManager(settings)
    job = manager.open_or_create(FIXTURES / f"{name}.wav")
    started = time.time()
    document = MeetingProcessor(settings, job).run(track_index=0, force=True)
    elapsed = time.time() - started
    hypothesis = " ".join(s.text for s in document.segments)
    diar_data = json.loads(job.diarization_path.read_text(encoding="utf-8"))["result"]
    from src.models import DiarizationResult

    diarization = DiarizationResult.from_dict(diar_data)
    der = diarization_error_rate(meta["turns"], diarization.turns, skip_overlap=skip_overlap)
    accuracy, mapping = speaker_assignment_accuracy(meta["turns"], diarization.turns)
    timing = timestamp_error(meta["turns"], diarization.turns, mapping)
    return {
        "fixture": name,
        "model": model,
        "mode": "adaptive",
        "backend": backend,
        "duration_seconds": round(wav_duration(FIXTURES / f"{name}.wav"), 1),
        "elapsed_seconds": round(elapsed, 1),
        "realtime_factor": round(elapsed / max(0.1, meta["duration"]), 2),
        **text_metrics(meta["reference_text"], hypothesis),
        "der": der,
        "der_skip_overlap": skip_overlap,
        "speaker_accuracy": accuracy,
        "speaker_mapping": mapping,
        "timestamp_start_mae": timing["start_mae"],
        "timestamp_end_mae": timing["end_mae"],
        "language_accuracy": language_accuracy(meta["turns"], document.segments),
        "predicted_speakers": document.speakers(),
        "overlap_segments": sum(1 for s in document.segments if s.overlap),
        "warnings": document.metadata.warnings,
        "job_id": job.id,
    }


def evaluate_long(model: str, backend: str = "auto") -> dict:
    meta = load_manifest("long_ru_pl")
    settings = Settings.load().with_overrides(
        paths={"jobs_dir": str(ROOT / "jobs" / "evaluation")},
        audio={"chunk_seconds": 120},
        transcription={
            "backend": backend,
            "model": model,
            "device": "cpu",
            "compute_type": "int8",
            "language_mode": "adaptive",
            "language": "auto",
        },
        diarization={"engine": "embedding", "num_speakers": 3, "device": "cpu"},
    )
    manager = JobManager(settings)
    job = manager.open_or_create(FIXTURES / "long_ru_pl.wav")
    started = time.time()
    document = MeetingProcessor(settings, job).run(track_index=0, force=True)
    elapsed = time.time() - started
    return {
        "fixture": "long_ru_pl",
        "model": model,
        "duration_seconds": round(meta["duration"], 1),
        "elapsed_seconds": round(elapsed, 1),
        "realtime_factor": round(elapsed / max(0.1, meta["duration"]), 2),
        "chunks": document.metadata.stats.get("chunks"),
        "segments": len(document.segments),
        "speakers": document.speakers(),
    }


def environment() -> dict:
    import faster_whisper
    import pyannote.audio
    import torch

    info = {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "faster_whisper": faster_whisper.__version__,
        "pyannote_audio": pyannote.audio.__version__,
        "cpu_count": os.cpu_count(),
    }
    if torch.cuda.is_available():
        info["gpu"] = torch.cuda.get_device_name(0)
    return info


def markdown(results: dict) -> str:
    lines = ["# Evaluation report", ""]
    lines.append(f"Generated: {results['environment']['timestamp']}")
    lines.append("")
    lines.append(
        f"Environment: {results['environment']['platform']} · "
        f"{results['environment']['cpu_count']} CPUs · "
        f"CUDA: {results['environment']['cuda_available']} · "
        f"torch {results['environment']['torch']}"
    )
    lines.append("")
    lines.append("## ASR")
    lines.append("")
    lines.append("| Fixture | Mode | Duration | WER | CER | RU WER | PL WER | Lang acc | RTF |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for item in results.get("asr", []):
        pl = item.get("per_language_wer", {}).get("pl", {}).get("wer", "—")
        ru = item.get("per_language_wer", {}).get("ru", {}).get("wer", "—")
        lines.append(
            f"| {item['fixture']} | {item['mode']} | {item['duration_seconds']}s | "
            f"{item['wer']:.3f} | {item['cer']:.3f} | {ru} | {pl} | "
            f"{item['language_accuracy']:.2f} | {item['realtime_factor']} |"
        )
    lines.append("")
    if "pipeline" in results:
        lines.append("## Diarization + full pipeline")
        lines.append("")
        lines.append("| Fixture | Speakers | DER | Speaker acc | Start MAE | End MAE | WER | RTF |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for item in results["pipeline"]:
            lines.append(
                f"| {item['fixture']} | {len(item['predicted_speakers'])} | "
                f"{item['der']:.3f} | {item['speaker_accuracy']:.2f} | "
                f"{item['timestamp_start_mae']} | {item['timestamp_end_mae']} | "
                f"{item['wer']:.3f} | {item['realtime_factor']} |"
            )
    if "long" in results:
        item = results["long"]
        lines.append("")
        lines.append("## Long recording")
        lines.append("")
        lines.append(
            f"- {item['duration_seconds']}s audio, {item['chunks']} chunks, "
            f"{item['segments']} segments, {item['elapsed_seconds']}s elapsed "
            f"(RTF {item['realtime_factor']})"
        )
    lines.append("")
    lines.append(
        "Metrics are computed against FLEURS reference transcripts. Russian-only "
        "accuracy does not prove code-switch handling; the alternating fixture is "
        "the important one."
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=os.environ.get("TEST_ASR_MODEL", "large-v3-turbo"))
    parser.add_argument(
        "--backend",
        choices=["auto", "mlx", "faster-whisper"],
        default=os.environ.get("TEST_ASR_BACKEND", "auto"),
        help="ASR backend; use mlx on Apple Silicon to benchmark Metal",
    )
    parser.add_argument("--skip-auto", action="store_true", help="Skip the auto-mode comparison")
    parser.add_argument("--long", action="store_true", help="Include the 255s long recording")
    parser.add_argument("--long-model", default=os.environ.get("TEST_LONG_ASR_MODEL", "small"))
    parser.add_argument("--output", default=str(REPORTS / "evaluation.json"))
    args = parser.parse_args()

    if not (FIXTURES / "ru_single.wav").exists():
        raise SystemExit("Run python scripts/build_test_fixtures.py first")

    results: dict = {"environment": environment(), "asr": [], "pipeline": []}
    for name in ("ru_single", "pl_single"):
        print(f"[ASR] {name} adaptive", flush=True)
        results["asr"].append(evaluate_asr(name, args.model, "adaptive", args.backend))
    print("[ASR] ru_pl_alternating adaptive", flush=True)
    results["asr"].append(evaluate_asr("ru_pl_alternating", args.model, "adaptive", args.backend))
    if not args.skip_auto:
        print("[ASR] ru_pl_alternating auto (comparison)", flush=True)
        results["asr"].append(evaluate_asr("ru_pl_alternating", args.model, "auto", args.backend))

    print("[PIPELINE] three_speakers_ru", flush=True)
    results["pipeline"].append(evaluate_pipeline("three_speakers_ru", args.model, 3, backend=args.backend))
    print("[PIPELINE] two_speakers_interrupt", flush=True)
    results["pipeline"].append(
        evaluate_pipeline("two_speakers_interrupt", args.model, 2, skip_overlap=True, backend=args.backend)
    )
    if args.long:
        print("[LONG] long_ru_pl", flush=True)
        results["long"] = evaluate_long(args.long_model, args.backend)

    REPORTS.mkdir(exist_ok=True)
    Path(args.output).write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    markdown_path = Path(args.output).with_suffix(".md")
    markdown_path.write_text(markdown(results), encoding="utf-8")
    print("\n" + markdown(results))
    print(f"Wrote {args.output} and {markdown_path}")


if __name__ == "__main__":
    main()

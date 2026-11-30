"""Build short, real-speech test fixtures from Google FLEURS.

The FLEURS clips are real human recordings with reference transcripts and
speaker IDs (CC-BY-4.0).  We stream only the first part of the official test
archives, which is enough for dozens of clips and avoids a ~1 GB parquet
download.  The generated fixtures are *not* committed; run this script once.

    python scripts/build_test_fixtures.py

Outputs:
    data/fixtures/ru_single.wav / .json
    data/fixtures/pl_single.wav / .json
    data/fixtures/three_speakers_ru.wav / .json
    data/fixtures/ru_pl_alternating.wav / .json
    data/fixtures/two_speakers_interrupt.wav / .json
    data/fixtures/long_ru_pl.wav / .json
"""

from __future__ import annotations

import csv
import glob
import json
import subprocess
import urllib.request
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "fleurs_raw"
FIX = ROOT / "data" / "fixtures"
BASE = "https://huggingface.co/datasets/google/fleurs/resolve/main/data"
SAMPLE_RATE = 16000
MAX_PARTIAL_BYTES = 25_000_000


def download(url: str, target: Path, byte_range: str | None = None) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and target.stat().st_size > 0:
        return
    print(f"downloading {url}")
    request = urllib.request.Request(url)
    if byte_range:
        request.add_header("Range", f"bytes={byte_range}")
    with urllib.request.urlopen(request, timeout=120) as response, target.open("wb") as fh:
        while True:
            chunk = response.read(1024 * 1024)
            if not chunk:
                break
            fh.write(chunk)


def ensure_fleurs(lang: str) -> tuple[list[dict], dict[str, Path]]:
    RAW.mkdir(parents=True, exist_ok=True)
    tsv = RAW / f"{lang}.tsv"
    download(f"{BASE}/{lang}/test.tsv", tsv)
    audio_dir = RAW / f"{lang.split('_')[0]}_audio" / "test"
    files = glob.glob(str(audio_dir / "*.wav"))
    if len(files) < 8:
        archive = RAW / f"{lang}_partial.tar.gz"
        download(f"{BASE}/{lang}/audio/test.tar.gz", archive, f"0-{MAX_PARTIAL_BYTES - 1}")
        audio_dir.mkdir(parents=True, exist_ok=True)
        # A truncated gzip stream still yields all complete members before the
        # cut; tar returns an error when it reaches the truncation point.
        subprocess.run(
            ["tar", "-xzf", str(archive), "-C", str(audio_dir.parent)],
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        files = glob.glob(str(audio_dir / "*.wav"))
    rows = list(
        csv.DictReader(
            tsv.open(encoding="utf-8"),
            delimiter="\t",
            fieldnames=["speaker", "file", "raw", "text", "chars", "duration", "gender"],
        )
    )
    available = {Path(p).name: Path(p) for p in files}
    usable = [r for r in rows if r["file"] in available]
    if len(usable) < 4:
        raise SystemExit(
            f"Not enough FLEURS {lang} clips extracted ({len(usable)}). "
            "Check network access or increase MAX_PARTIAL_BYTES."
        )
    return usable, available


def pick(rows: list[dict], available: dict[str, Path], count: int, lang: str) -> list[dict]:
    selected = []
    seen_speakers = set()
    for row in rows:
        info = sf.info(available[row["file"]])
        if not (4.0 <= info.duration <= 10.0):
            continue
        if row["speaker"] in seen_speakers:
            continue
        selected.append({**row, "lang": lang, "path": available[row["file"]], "duration": info.duration})
        seen_speakers.add(row["speaker"])
        if len(selected) >= count:
            break
    return selected


def write_dialogue(clips: list[dict], target: Path, gap: float = 0.6) -> dict:
    pieces: list[np.ndarray] = []
    turns: list[dict] = []
    cursor = 0.0
    for index, clip in enumerate(clips):
        data, rate = sf.read(clip["path"], dtype="float32")
        if rate != SAMPLE_RATE:
            raise SystemExit(f"Unexpected sample rate {rate} for {clip['path']}")
        if index:
            silence = np.zeros(int(round(gap * SAMPLE_RATE)), dtype=np.float32)
            pieces.append(silence)
            cursor += gap
        start = cursor
        pieces.append(data)
        cursor += len(data) / SAMPLE_RATE
        turns.append(
            {
                "start": round(start, 3),
                "end": round(cursor, 3),
                "speaker": clip["speaker"],
                "lang": clip["lang"],
                "reference": clip["raw"],
                "file": clip["file"],
            }
        )
    target.parent.mkdir(parents=True, exist_ok=True)
    sf.write(target, np.concatenate(pieces), SAMPLE_RATE, subtype="PCM_16")
    manifest = {
        "audio": str(target),
        "duration": round(cursor, 3),
        "sample_rate": SAMPLE_RATE,
        "turns": turns,
        "reference_text": " ".join(t["reference"] for t in turns),
    }
    target.with_suffix(".json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"wrote {target} ({cursor:.1f}s, {len(turns)} turns)")
    return manifest


def write_overlap(clips: list[dict], target: Path) -> dict:
    """Two speakers: alternating turns then 1.2 s of true overlap."""
    a, b = clips[0], clips[1]
    da, sr = sf.read(a["path"], dtype="float32")
    db, _ = sf.read(b["path"], dtype="float32")
    gap = np.zeros(int(0.25 * sr), dtype=np.float32)
    overlap = np.zeros(int(1.2 * sr), dtype=np.float32)
    overlap[: min(len(da), len(db), len(overlap))] = (
        da[: len(overlap)] + db[: len(overlap)]
    ) / 2
    parts = [da, gap, db, gap, overlap, gap, da[: int(3 * sr)]]
    audio = np.concatenate(parts)
    start_b = len(da) / sr + 0.25
    overlap_start = start_b + len(db) / sr + 0.25
    overlap_end = overlap_start + 1.2
    turns = [
        {"start": 0.0, "end": len(da) / sr, "speaker": a["speaker"], "lang": a["lang"], "reference": a["raw"]},
        {"start": start_b, "end": start_b + len(db) / sr, "speaker": b["speaker"], "lang": b["lang"], "reference": b["raw"]},
        {"start": overlap_start, "end": overlap_end, "speaker": a["speaker"], "lang": a["lang"], "reference": a["raw"], "overlap": True},
        {"start": overlap_start, "end": overlap_end, "speaker": b["speaker"], "lang": b["lang"], "reference": b["raw"], "overlap": True},
    ]
    target.parent.mkdir(parents=True, exist_ok=True)
    sf.write(target, audio, SAMPLE_RATE, subtype="PCM_16")
    manifest = {
        "audio": str(target),
        "duration": round(len(audio) / sr, 3),
        "sample_rate": SAMPLE_RATE,
        "turns": turns,
        "reference_text": " ".join(t["reference"] for t in turns),
        "note": "Turns 3-4 are a synthetic acoustic overlap created by mixing two real clips.",
    }
    target.with_suffix(".json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"wrote {target} ({len(audio)/sr:.1f}s)")
    return manifest


def main() -> None:
    FIX.mkdir(parents=True, exist_ok=True)
    ru_rows, ru_files = ensure_fleurs("ru_ru")
    pl_rows, pl_files = ensure_fleurs("pl_pl")
    ru = pick(ru_rows, ru_files, 8, "ru")
    pl = pick(pl_rows, pl_files, 8, "pl")
    if len(ru) < 4 or len(pl) < 4:
        raise SystemExit("Could not select enough clips")

    write_dialogue([ru[0]], FIX / "ru_single.wav")
    write_dialogue([pl[0]], FIX / "pl_single.wav")
    # Exactly three distinct voices, each speaking twice.
    three = [ru[0], ru[1], ru[2], ru[2], ru[1], ru[0]]
    write_dialogue(three, FIX / "three_speakers_ru.wav")
    alternating = []
    for i in range(4):
        alternating.extend([ru[i + 2], pl[i + 2]])
    write_dialogue(alternating, FIX / "ru_pl_alternating.wav", gap=0.45)
    write_overlap([ru[5], ru[6]], FIX / "two_speakers_interrupt.wav")
    long_clips = []
    for _ in range(4):
        long_clips.extend(alternating)
    write_dialogue(long_clips, FIX / "long_ru_pl.wav", gap=0.35)


if __name__ == "__main__":
    main()

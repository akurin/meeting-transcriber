# Implementation phases and verification log

This is the development record for the delivered application. Each phase was
kept runnable, exercised on this machine, and followed by documentation updates.

## Phase 1 — Environment and OBS extraction

- Inspected the host: ARM64 Fedora VM, Python 3.13 via `uv`, 10 CPUs, 15 GB RAM,
  no CUDA, FFmpeg installed from the Fedora repositories.
- Implemented FFprobe stream inspection, absolute audio-stream selection,
  FFmpeg extraction to 16 kHz mono PCM WAV, validation and clear failures.
- Verified with a synthetic two-audio-track MP4: both tracks probed, the second
  track extracted at 440 vs 880 Hz, corrupt input rejected.
- Limitation: a single OBS track with several people panned across channels is
  downmixed to mono, as required for standard ASR. Use the separate microphone
  track when OBS recorded one.

## Phase 2 — Whisper transcription and code-switching

- Integrated faster-whisper large-v3-turbo (CTranslate2, int8 on CPU, float16 on
  CUDA), word timestamps, VAD and hallucination filtering.
- Implemented `auto`, `adaptive`, `hybrid`, `per_segment` and `fixed` language
  strategies. `adaptive` detects each utterance and transcribes language runs
  independently.
- Built real FLEURS fixtures (Russian, Polish, alternating RU/PL) and measured
  WER/CER and script preservation.
- Key finding: chunk-level `auto` decoded a whole mixed recording as Polish,
  turning Russian into Polish-looking text (RU WER 0.964). `adaptive` reduced
  overall WER to 0.024 with 1.00 language accuracy.
- Limitation: natural intra-sentence code-switching is reviewed manually; the
  fixture is concatenated real speech, not a naturally recorded mixed meeting.

## Phase 3 — pyannote diarization

- Implemented the gated pyannote end-to-end pipeline path (token required) and
  an always-available ungated pyannote WeSpeaker embedding engine with Silero
  VAD and constrained cosine clustering.
- Tested with three speakers forced; the shipped default auto-detects up to
  `max_speakers=8`. Stable IDs are assigned by first speaking time, global
  timeline, overlap flags and candidate speakers.
- Verified on a real three-voice fixture: DER 0.216 and 100% frame-level speaker
  accuracy; two-voice overlap fixture: DER 0.278 with overlap turns flagged.
  The reference turns include clip-level leading/trailing silence, so DER is a
  conservative upper bound; speaker-label accuracy is 1.00.
- Limitation: the embedding engine cannot separate simultaneous streams; the
  gated pipeline has better native overlap support. Words are never discarded.

## Phase 4 — Alignment and merging

- Used faster-whisper DTW word timestamps; added optional WhisperX refinement
  with graceful fallback.
- Implemented sweep-line word-to-turn assignment (long turns included), overlap
  candidates, sentence grouping, and a segment-level fallback when word coverage
  is below 80%.
- Verified no words are lost on synthetic turn boundaries and on real pipeline
  runs.

## Phase 5 — Editing and export

- Canonical `result.json` saved before exports; atomic TXT/JSON/DOCX writes.
- DOCX metadata, participant/voice list, per-speaker colors, optional summary,
  timestamps, warnings and optional word appendix.
- UI data editor for text/speaker corrections, bulk relabel, speaker names,
  re-export. Verified with Streamlit AppTest and browser screenshots.

## Phase 6 — Local web interface

- Streamlit app with upload, track selection, model/device/precision, language
  strategy, speaker count, glossary upload, progress, transcript grouped by
  speaker, editing and downloads.
- Set localhost binding, 8 GB upload limit and disabled usage telemetry.
- Verified pages load and an existing job displays three speakers and editable
  dialogue.

## Phase 7 — Tests, benchmark and docs

- 54 automated tests pass, including real-model transcription and diarization.
- Long 255 s test completes with chunk checkpoints; resume avoids recomputing
  ASR.
- `scripts/evaluate.py` produced the report in `reports/evaluation.md`.
- Limitation summary is in the README and `docs/TESTING.md`.

## Phase 8 — Apple Silicon acceleration

- Added an optional MLX Whisper backend (`mlx-whisper`) using Metal/unified
  memory, with the same adaptive RU/PL routing, glossary prompt, word timestamps
  and export pipeline as faster-whisper.
- Added backend selection (`auto`, `mlx`, `faster-whisper`), automatic model
  repository mapping (`mlx-community/whisper-large-v3-turbo`), MLX availability
  detection, Mac launcher extra installation, and a verified CPU fallback.
- Added adapter tests using a stub because this development host is Linux and
  cannot execute MLX. The backend must be validated on the target Mac with real
  Russian/Polish recordings before relying on its accuracy numbers.
- The CPU integration suite remains green; backend/adapter/auto-count tests
  bring the total to 54.

## Final measured snapshot

See `reports/evaluation.md` for the authoritative table. On this CPU-only
machine: RU WER 0.000, PL WER 0.312 (proper names), RU/PL adaptive WER 0.024,
auto RU/PL WER 0.455, three-speaker DER 0.216, overlap DER 0.278.

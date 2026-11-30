# Testing and validation

## No-mock policy

The application never uses mock transcription results. Unit tests build domain
objects to test algorithms (merging, exporting, metrics), but all integration
tests run real models on real human speech. If a fixture or model is missing the
test is skipped with an instruction, never replaced with canned text.

## Fixtures

`scripts/build_test_fixtures.py` downloads the official Google FLEURS TSVs and
the first 25 MB of each test audio archive, then extracts tens of real Russian
and Polish utterances. FLEURS is real human read speech with reference
transcripts and speaker IDs, licensed CC-BY-4.0.

Generated files (`data/fixtures/`):

| Fixture | Purpose |
|---|---|
| `ru_single.wav` | Russian-only WER/CER and script preservation |
| `pl_single.wav` | Polish-only WER/CER and script preservation |
| `ru_pl_alternating.wav` | 8 alternating real sentences, 4 Russian + 4 Polish; language accuracy and per-language WER |
| `three_speakers_ru.wav` | three distinct voices speaking twice; DER, speaker accuracy, timestamp MAE |
| `two_speakers_interrupt.wav` | two voices, including a 1.2 s true overlap made by mixing two real clips |
| `long_ru_pl.wav` | 255 s, chunking/checkpoint/resume and long-recording completion |

**Honest limitation:** the mixed fixture is constructed by concatenating real
Russian and Polish sentences; it is not a naturally recorded intra-sentence
code-switch meeting. It tests the wrong-language-chunk failure and per-utterance
language routing, which is the dominant observed failure. Natural mid-sentence
switching remains a review item and should be validated on your own recordings.
The app's glossary and manual editing exist for that review.

## Commands

```bash
# Fast unit tests
uv run pytest -m "not slow" -q

# Everything (real models, ~5–10 min on CPU; first run downloads models)
uv run python scripts/build_test_fixtures.py
uv run pytest -q

# Benchmark report with WER/CER/DER
uv run python scripts/evaluate.py --model large-v3-turbo --long
```

Environment variables:

- `TEST_ASR_MODEL` (default `large-v3-turbo`) — model for integration tests.
- `TEST_LONG_ASR_MODEL` (default `tiny`) — model for the long-recording
  functional test; accuracy is intentionally not asserted there.

Use a smaller model only for functional smoke tests, not for accuracy claims.

## Test files

- `test_audio.py` — four input formats, multi-track inspection, extraction,
  corrupt input and silence-aware chunking.
- `test_transcription.py` — real Russian, Polish and alternating RU/PL speech;
  WER/CER, script preservation, language accuracy and per-language WER.
- `test_diarization.py` — real three-speaker DER, speaker accuracy, timestamp
  MAE, true-overlap fixture, stable IDs and auto speaker-count detection.
- `test_pipeline.py` — full pipeline, chunk checkpoints, exports, resume and a
  255 s recording.
- `test_glossary.py`, `test_merger.py`, `test_export.py`,
  `test_language_metrics.py` — algorithms, conservative glossary correction,
  exports and metrics.
- `test_backend.py` and `test_mlx_engine.py` — backend selection, MLX model
  mapping and an MLX adapter parser test with a stub. The real MLX backend must
  be validated on an Apple Silicon Mac; it cannot run on this Linux host.

## Metrics

- **WER** — word-level Levenshtein over normalized text (casefolded, punctuation
  removed, whitespace collapsed).
- **CER** — character-level Levenshtein on the same normalization.
- **DER** — `pyannote.metrics.diarization.DiarizationErrorRate` with a 0.25 s
  collar. It computes miss, false alarm and speaker-confusion errors with optimal
  label mapping. Overlap is skipped only where explicitly noted. The synthetic
  dialogue references span whole clips (including their short leading/trailing
  silence), while the diarizer emits speech-only turns; the reported DER is a
  conservative upper bound. Speaker-assignment accuracy is reported separately.
- **Speaker assignment accuracy** — 100 ms frame accuracy after Hungarian
  one-to-one mapping of predicted clusters to reference speakers.
- **Timestamp MAE** — mean absolute error of matched turn start/end boundaries.
- **Language accuracy** — for each reference turn, the language label of the
  overlapping transcript segment; `mixed` counts for both Russian and Polish.
- **Script preservation** — fraction of expected Cyrillic (or Latin) letters
  that remain in that script. This catches transliteration, which WER alone can
  miss when words are phonetically plausible.

## Thresholds

The integration tests use deliberately loose but meaningful thresholds:

- Russian-only WER < 0.40, Polish-only WER < 0.45.
- Mixed WER < 0.25 overall, each language WER < 0.50, language accuracy ≥ 0.75.
- Three-speaker DER < 0.35, speaker accuracy > 0.70, turn start MAE < 1.5 s.
- Resume must take < 30 s and must not rewrite completed ASR checkpoints.

Tighten them only after validating on your own recordings. Report the model,
hardware, language strategy and fixture version with any number you publish.

## Adding your own recording

Create a reference JSON next to a WAV:

```json
{
  "audio": "my_meeting.wav",
  "duration": 300.0,
  "sample_rate": 16000,
  "turns": [
    {"start": 0.0, "end": 8.2, "speaker": "Anna", "lang": "ru", "reference": "..."},
    {"start": 8.5, "end": 15.0, "speaker": "Piotr", "lang": "pl", "reference": "..."}
  ],
  "reference_text": "..."
}
```

Then call the functions in `src/evaluation/metrics.py` or adapt
`scripts/evaluate.py`. Keep the recording and personal data out of version
control.

# Architecture and design decisions

## Data flow

```
OBS recording
    │
    ▼
ffprobe ──► track list ──► user selects track
    │
    ▼
ffmpeg ──► audio/audio.wav (16 kHz, mono, PCM s16le)
    │
    ▼
silence-aware split ──► audio/chunks/chunk_NNNN.wav (10 min default)
    │
    ▼
faster-whisper per chunk (adaptive language strategy)
    │        │
    │        └──► asr/chunk_NNNN.json  (checkpoint after each chunk)
    ▼
ASR segments + word timings
    │
    ▼
pyannote diarization (whole file, global)
    │        │
    │        └──► diarization.json + diarization.rttm
    ▼
speaker turns (SPEAKER_01..03, stable by first appearance)
    │
    ▼
word↔turn overlap assignment ──► sentence merge ──► glossary correction
    │
    ▼
result.json (saved before any export)
    │
    ├──► exports/transcript.txt
    ├──► exports/transcript.docx
    └──► exports/transcript.json
```

## ASR backends

- **faster-whisper / CTranslate2** — verified CPU path, and NVIDIA CUDA on
  Linux/Windows. Used for all benchmark numbers in this repository.
- **MLX Whisper** — optional Apple Silicon path using Metal and unified memory.
  Selected by `transcription.backend: auto` when `mlx-whisper` is installed.
  It implements the same adaptive/per-utterance language routing and word
  timestamps. The backend is chosen in `src/transcription/engine_factory.py`;
  it has not been benchmarked on this Linux development host.

Diarization remains on CPU. The gated pyannote pipeline and the ungated
embedding engine are unchanged.

## Why chunking and checkpointing

Long meetings are the normal case. Processing a whole file in one call makes
failure recovery expensive and can stress GPU memory. The app cuts at quiet
frames, transcribes one chunk at a time, and writes each result atomically. A
crash leaves a valid `asr/chunk_0003.json` for every completed chunk.

Fingerprints make resume safe:

- audio fingerprint = source fingerprint + selected track + sample rate/chunk settings
- ASR fingerprint = model + language strategy + decoding settings + glossary hash
- diarization fingerprint = engine + models + speaker count + clustering settings

If a fingerprint changes, only the affected phase is cleared. Manual edits live
in `result.json`; changing transcription settings intentionally invalidates the
result because the old text no longer corresponds to the new model output. The
UI warns that exports should be made first.

## Language strategy

Whisper's chunk-level language detection is the main failure mode for
Russian–Polish meetings. A 64 s alternating fixture was decoded entirely as
Polish when `auto` picked Polish for the chunk; Russian words came out as Polish
phonetic approximations. This is not a small WER issue — it is the wrong
alphabet and the wrong words.

`adaptive` solves this structurally:

1. Silero VAD finds speech intervals.
2. Short VAD intervals are grouped into ≤12 s utterances.
3. Whisper's encoder-only language detector runs on each utterance.
4. Adjacent utterances with the same detected language are merged up to 30 s.
5. Each language run is transcribed with its own language argument and prompt.

This keeps context inside a language run while never forcing a Polish sentence
through a Russian decoder (or the reverse). Whole Polish sentences are handled;
a single Polish term inside a Russian sentence stays in the Russian run, where
Whisper's context preserves the Latin spelling. `mixed` is reported when both
scripts are materially present.

`hybrid` is retained as a cheaper fallback: one pass, then targeted re-decoding
only when the output script contradicts the chunk language. It cannot fix a
whole chunk decoded in the wrong language, so it is not the default. `auto`,
`per_segment` and `fixed` remain available for controlled experiments.

## Diarization

Two engines are implemented behind one interface:

1. **Gated pyannote pipeline** (`pyannote/speaker-diarization-3.1`): best overlap
   handling. Requires accepting model conditions and a Hugging Face token.
2. **Ungated embedding engine**: pyannote WeSpeaker embeddings + Silero VAD +
   constrained agglomerative clustering. It needs no account and works offline
   after the initial download.

Both produce one global timeline. IDs are assigned by earliest speaking time,
not by cluster index, so `SPEAKER_01` is the person who spoke first for the whole
recording. That is the stability guarantee: no per-chunk renumbering.

The embedding engine computes 2.5–3 s windows, rejects mostly-silent windows,
L2-normalizes embeddings, clusters with cosine average linkage, refines with
centroid reassignment, and builds a 100 ms label timeline from the nearest
window centre. Windows whose two nearest centroids are close are marked as
ambiguous; their frames carry `overlap=True` and two candidate speakers.

**Overlap policy:** the app does not discard overlapping words. Each word is
assigned to the speaker with the largest temporal intersection. If another
speaker covers at least 15% of the word, the word and its segment are flagged
`overlap` with `speaker_candidates`. The UI displays the flag and supports
manual correction. The embedding engine does not perform dual-stream separation;
the gated pyannote pipeline has better native overlap support.

## Alignment

faster-whisper's DTW word timestamps are the primary source; they are produced
inside the same decoder pass and do not require another model download. Missing
timings are interpolated within the ASR segment. WhisperX is an optional
refinement adapter in `src/alignment/word_alignment.py`: it is imported lazily,
and any failure leaves the fast timings in place.

If word tokens cover less than 80% of the letters in the original ASR text, the
merger switches to segment-level association. This protects against a
pathological alignment silently dropping text.

Words are grouped by speaker change, sentence punctuation, pauses and a 25 s
cap. The text of each output segment is rebuilt from its words; punctuation is
normalized. The original ASR text is never translated.

## Export and failure isolation

`result.json` is the canonical document. It is written before any exporter runs.
Each exporter writes atomically (temp file + fsync + rename). A DOCX failure
records a warning and leaves the JSON/TXT and `result.json` intact. A failed
export never deletes the transcript.

The DOCX styles each speaker with a deterministic color, shaded header and left
border. The summary section is optional and comes only from user input; there is
no LLM generating meeting content.

## Privacy boundary

All inference is local. The only network activity is model download on first
use (Hugging Face) unless the user chooses a remote model. The server binds to
127.0.0.1 by default. Job and upload directories contain sensitive audio and
transcripts; they are not cleaned automatically, so delete them when no longer
needed.

## Extension points

- Add a model: put a CTranslate2 model directory in `models/` or use any
  faster-whisper model name.
- Add an exporter: implement a function `(document, path) -> Path` and register
  it in `export_document`.
- Add a diarization engine: implement `diarize(wav_path, progress)` returning
  `DiarizationResult`; add it to `create_diarizer`.
- Add a glossary format: extend `Glossary.load`.
- Add an LLM summary: not included by design to keep the local/privacy promise;
  the `summary` field is intentionally user-supplied.

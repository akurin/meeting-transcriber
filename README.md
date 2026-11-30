# Meeting Transcriber — local Russian–Polish ASR

Local, privacy-preserving transcription for OBS meeting recordings where the
participants usually speak mostly Russian and frequently switch to Polish words,
phrases, or whole sentences. The participant count is configurable and can be
auto-detected; three is only the default hint, not a requirement. The app never
translates: the transcript keeps the original Cyrillic and Latin text.

**What you get**

- 16 kHz mono audio extraction from MP4/MKV/MOV/WAV/MP3/M4A, with multi-track
  inspection and track selection.
- Local **faster-whisper large-v3-turbo** transcription (`transcribe`, never
  `translate`) with an adaptive Russian/Polish language strategy. On Apple
  Silicon, optional **MLX/Metal** acceleration is available.
- **pyannote.audio** speaker diarization, stable `SPEAKER_01..N` IDs, a
  configurable/auto-detected speaker count (default hint: 3), overlap flags and
  manual correction.
- Word-level timestamps from faster-whisper DTW, sentence-level dialogue, and a
  segment-level fallback when word alignment is unreliable.
- TXT, DOCX and JSON exports; the JSON contains words, speakers, language and
  confidence.
- Streamlit UI on `localhost` for upload, settings, progress, transcript
  editing, speaker relabeling and downloads.
- Checkpoints after every chunk and every phase; interrupted jobs resume.
- No cloud speech API, no upload of audio, no Docker required.

> Speaker diarization identifies **voices**, not real people. `SPEAKER_01` is
> not a name. Names are displayed only when you supply/confirm them.

---

## 1. Quick start

### Recommended: uv (one command, no manual virtualenv)

Install `uv`, let it synchronize the environment, and launch:

```bash
# macOS / Linux
curl -LsSf https://astral.sh/uv/install.sh | sh
uv sync                       # macOS: use `uv sync --extra mac` for MLX
uv run streamlit run app.py
```

Windows PowerShell:

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
uv sync
uv run streamlit run app.py
```

Or use `./run.sh` (Linux/macOS), `./run.command` (macOS Finder), or `run.bat` (Windows), which do the same.
`uv sync` installs into `.venv` from `pyproject.toml`; `uv.lock` pins the
resolved versions. You do not need to activate the environment:

```bash
uv run pytest -q
uv run python scripts/evaluate.py --model large-v3-turbo --long
```

FFmpeg is still required. `uv` only manages Python packages, not system tools.
On macOS, use `uv sync --extra mac` (or `./run.command`) to include MLX.

### Linux / Windows (uv)

The Apple Silicon path is the primary target, but the same uv workflow works on
other machines. Install FFmpeg with your system package manager (`apt`, `dnf`,
`winget`, or Homebrew), install uv, then:

```bash
uv sync
uv run streamlit run app.py
```

No separate dependency installation or virtualenv activation is required.

### macOS

```bash
brew install ffmpeg
curl -LsSf https://astral.sh/uv/install.sh | sh
uv sync --extra mac
uv run streamlit run app.py
```

Or run `./run.command` from Finder. For long meetings use
`caffeinate -i ./run.sh` so the Mac does not sleep. See
[`docs/MACOS.md`](docs/MACOS.md) for Apple Silicon notes, memory guidance and
troubleshooting.

**Acceleration:** Apple Silicon can use the optional **MLX Whisper** backend,
which runs on the Apple GPU through Metal. Install it once with
`uv sync --extra mac` (`./run.command` does the uv extra automatically on macOS).
With `transcription.backend: auto`, the app selects MLX when it is available and
falls back to the verified faster-whisper CPU path otherwise. MLX supports
word timestamps. mlx-whisper 0.4.x uses greedy decoding; the CPU
faster-whisper fallback keeps Whisper’s beam search. The MLX backend therefore
does not pass `beam_size` (doing so raises “Beam search decoder is not yet
implemented”).

Diarization still runs on CPU (PyTorch MPS for pyannote is not enabled). MLX
accuracy must be validated on your own Mac recordings; the benchmark in this
workspace was produced with faster-whisper on Linux ARM64.

### macOS / Apple Silicon

The app supports two ASR paths on Apple Silicon:

- **MLX Whisper** — optional `mlx-whisper` backend using the Apple GPU/Metal.
  Install with `uv sync --extra mac`; `backend: auto` then selects it
  automatically. It preserves word timestamps and the adaptive RU/PL strategy.
- **faster-whisper CPU** — always available fallback with CTranslate2 ARM/int8
  kernels, and the path used for the benchmark in this repository.

Diarization remains CPU-based; PyTorch MPS is not enabled for pyannote. For
whisper.cpp/Metal instead of MLX, the same engine interface can be extended in
`src/transcription/` — it is not wired in here.

### Speaker diarization models

There are two pyannote paths:

| Path | Model | Token | Notes |
|---|---|---|---|
| End-to-end pyannote pipeline | `pyannote/speaker-diarization-3.1` | **Required** | Best overlap handling; accept the model conditions on Hugging Face and set `HF_TOKEN` or paste the token in the UI. |
| Ungated pyannote embedding engine (default fallback) | `pyannote/wespeaker-voxceleb-resnet34-LM` + Silero VAD + cosine clustering | Not required | Works offline after the initial model download; good for turn-taking meetings. |

The UI’s **Diarization engine: auto** uses the gated pipeline when a token is
available, otherwise the embedding engine. To force the gated pipeline choose
**pyannote**; to force the local fallback choose **embedding**.

To enable the gated pipeline:

1. Create a Hugging Face account and accept the conditions for
   `pyannote/speaker-diarization-3.1` (and its segmentation model).
2. Create a read token.
3. `export HF_TOKEN=hf_...` (Linux/macOS) or `$env:HF_TOKEN="hf_..."` (Windows),
   or paste it into the sidebar. The token is not written to job files.

---

## 2. Using the web interface

1. **Upload** an OBS recording. The original file is copied to `./uploads/` and
   never modified.
2. **Inspect tracks.** If OBS recorded multiple audio tracks (mix, microphone,
   desktop), choose the one with the participants. The app shows codec,
   channels, language tags and title.
3. Set **Expected speakers** (default hint: 3), model, device and precision.
   Leave **Force exactly this many speakers** off for automatic detection, or
   enable it when you know the exact count.
4. Choose a **language strategy**:

   | Strategy | What it does | When to use |
   |---|---|---|
   | `adaptive` (default) | Silero VAD splits speech; Whisper detects the language of each utterance; adjacent same-language utterances are grouped and transcribed in that language. | Recommended for Russian meetings with Polish sentences/phrases. |
   | `hybrid` | One Whisper pass per chunk plus targeted re-decoding if the produced script contradicts the chunk language. | Faster, but cannot fix a whole chunk decoded in the wrong language. |
   | `auto` | One Whisper pass per chunk; language detected once per chunk. | Fast baseline; can fail badly on 50/50 mixed recordings. |
   | `per_segment` | Every VAD utterance is decoded independently. | Strong code-switching, slowest. |
   | `fixed` | Forces `ru`, `pl`, `en` or `auto` for everything. | Known single-language recordings or controlled tests. |

5. Optionally upload a **glossary** (participant names, companies, technical
   terms, expressions).
6. Optionally write a **meeting summary**. The app never invents one.
7. Press **Start transcription**. Progress is shown per stage. You can close
   the tab; the job directory keeps the completed chunks.
8. Review, edit text, fix speaker assignments, add names, then download TXT,
   DOCX and JSON.

![Meeting Transcriber UI](docs/ui-dialogue.png)

### Why `adaptive` is the default

A 64-second real Russian/Polish alternating fixture was transcribed with the
same Whisper large-v3-turbo model:

- `auto` detected Polish for the whole chunk and rendered the Russian clips as
  Polish phonetic gibberish (e.g. Russian «Он не смог принять препараты» became
  Polish-looking «On nie smog przyniać preparaty»).
- `adaptive` detected each utterance independently and kept Russian in
  Cyrillic and Polish in Latin. The measured WER was **0.024** overall and
  **0.036 RU / 0.015 PL**, versus a much larger error for `auto` on the same
  audio.

The exact numbers for your machine will differ; the important point is that the
default strategy makes the language decision per utterance, not per recording.

> Russian sentence with one Polish word: keep `adaptive`. The utterance is
> Russian and Whisper usually emits the Latin word correctly in context. The
> glossary prompt/correction helps with names. A whole Polish sentence inside
> the Russian meeting is where `adaptive` is essential.

---

## 3. Headless CLI

```bash
# Basic
python scripts/transcribe_cli.py meeting.mkv

# Pick track 2, GPU, glossary, 3 speakers
python scripts/transcribe_cli.py meeting.mkv --track 2 --device cuda \
  --compute-type float16 --glossary glossary.yaml --speakers 3

# Resume an interrupted job
python scripts/transcribe_cli.py --resume meeting-1a2b3c4d5e

# Force reprocessing
python scripts/transcribe_cli.py meeting.mkv --force
```

Outputs are written to `jobs/<name>-<fingerprint>/exports/transcript.{txt,docx,json}`.

---

## 4. Input, preprocessing and long recordings

- FFprobe lists every audio stream; `-map 0:<index>` extracts exactly the
  selected track.
- Output: PCM WAV, **16 kHz**, **mono**, `pcm_s16le`.
- The original recording is never touched.
- Recordings are split into 10-minute chunks (configurable) at the quietest
  20 ms frame near the nominal boundary, so cuts normally fall in silence.
- Each chunk is transcribed independently and checkpointed. A failure in chunk
  N does not discard chunks 0..N−1.
- Whisper itself receives at most one chunk (and in `adaptive` mode, one ≤30 s
  language run) at a time, so a multi-hour recording does not have to fit in GPU
  memory.
- Corrupt containers, missing tracks and FFmpeg failures raise a clear error;
  the extracted WAV is validated (sample rate/channels/frame count) before it is
  cached.

---

## 5. Glossary

Accepted formats: YAML, JSON, CSV, TXT.

```yaml
participants:
  - name: Anna Kowalska
    role: product owner          # informational only
    aliases: [Анна, Ania]
  - name: Piotr Nowak
    aliases: [Пётр, Петр]

companies:
  - Acme Sp. z o.o.
  - ООО «Ромашка»

terms:
  - term: транскрибация
  - canonical: интеграция
    aliases: [интеграцыя, integracja]

expressions:
  - "na koniec dnia"
  - "созвон в четверг"
```

TXT: one term per line; optional aliases after a colon (`Piotr: Пётр, Петр`).
CSV columns: `term,aliases,category`.

The glossary is used twice:

1. **Decoding prompt/hotwords** — biases Whisper toward the spellings.
2. **Conservative correction** — only tokens that closely match a known term
   (or exactly match an explicit alias) are replaced. Valid Russian/Polish
   inflections are preserved (`проекта` is not rewritten to `проект`), and
   there is no translation. Every correction is logged in the job statistics
   and shown in the JSON metadata.

---

## 6. Speaker diarization

- Default: automatic detection of up to `max_speakers` (8 by default).
  `num_speakers=3` is a hint, not a hard limit when
  `force_num_speakers=false`.
- Enable **Force exactly this many speakers** (or set
  `force_num_speakers=true`) when the count is known. This is useful for the
  three-person case and for controlled tests.
- Stable IDs are assigned by **first speaking time**, globally over the whole
  recording. IDs do not change between chunks or reruns with the same engine.
- The end-to-end pyannote pipeline handles interruptions/overlapping speech
  natively.
- The ungated embedding engine builds 2.5-second voiced windows, extracts pyannote
  WeSpeaker embeddings, clusters them with cosine agglomerative clustering
  (auto-detected or forced speaker count), and derives a 100 ms speaker
  timeline. Ambiguous windows are marked `overlap` with candidate speakers.
- Overlapping speech is **not silently discarded**: every word is assigned to
  the speaker with the largest temporal overlap, and the word/segment carries
  `overlap: true` and `speaker_candidates`. The UI flags it and lets you correct
  it.
- If the engine fails, the transcript is preserved with `UNKNOWN` speakers and a
  warning; completed ASR is not thrown away.

Manual correction: **Edit → Speaker** dropdown per segment, or **Bulk speaker
relabel**. Speaker names are optional and clearly marked as user-supplied.

---

## 7. Alignment and transcript merging

- Primary: faster-whisper word timestamps (DTW) with probability.
- Optional: WhisperX refinement when installed and `alignment.use_whisperx:
  true` (Russian/Polish wav2vec2 models). Any failure falls back to the fast
  path.
- Missing word timings are interpolated inside their ASR segment.
- If the available words cover less than 80% of the original letters, the
  merger switches to segment-level association rather than losing text.
- Words are grouped into sentences by speaker change, punctuation, pauses and a
  25 s cap.
- Sentence text is rebuilt from words; no words are dropped to make a tidy
  segment.

---

## 8. Output

### TXT

```
[00:00:12 - 00:00:18] SPEAKER_01:
Доброе утро, сегодня мы обсудим новый projekt.

[00:00:18 - 00:00:24] SPEAKER_02:
Да, я уже przygotowałem необходимые документы.
```

### JSON

```json
{
  "schema_version": "1.0",
  "metadata": {
    "title": "Weekly sync",
    "recording_filename": "obs.mkv",
    "recording_duration": 125.4,
    "transcriber_model": "large-v3-turbo",
    "diarization_engine": "pyannote-embedding/agglomerative"
  },
  "speakers": [{"speaker_id": "SPEAKER_01", "name": null}],
  "segments": [
    {
      "start": 12.0,
      "end": 18.0,
      "speaker_id": "SPEAKER_01",
      "language": "ru",
      "text": "Доброе утро, сегодня мы обсудим новый projekt.",
      "confidence": 0.94,
      "overlap": false,
      "words": [
        {"start": 12.0, "end": 12.4, "word": " Доброе", "probability": 0.95,
         "speaker_id": "SPEAKER_01"}
      ]
    }
  ]
}
```

`language` is `ru`, `pl`, `mixed`, `en` or `null` when the evidence is weak.
The app never labels a language it cannot support.

### DOCX

A4/Letter, title, recording metadata, duration, participant/voice list,
processing notes, optional user-supplied summary, and timestamped dialogue with
a different color and shaded header per speaker. Word timings are available in an
optional appendix; the JSON is the canonical structured format.

---

## 9. Architecture

```
meeting-transcriber/
  app.py                     Streamlit UI
  config.yaml                defaults
  pyproject.toml             uv environment and dependencies
  uv.lock                    locked dependency resolution
  run.sh / run.command / run.bat
  src/
    audio/
      extractor.py           ffprobe/ffmpeg, multi-track selection
      preprocessing.py       16 kHz loading, silence-aware chunking
    transcription/
      engine_factory.py       auto/MLX/faster-whisper backend selection
      whisper_engine.py       faster-whisper + adaptive/hybrid/per-segment
      mlx_engine.py           optional Apple Silicon MLX/Metal backend
      language_detection.py   Cyrillic/Latin evidence, re-decode decisions
      glossary.py             prompt + conservative correction
    diarization/
      vad.py                 Silero VAD (shared by ASR/diarization)
      speaker_detection.py   pyannote pipeline + embedding engine
    alignment/
      word_alignment.py      word timings, speaker overlap assignment
    pipeline/
      job_manager.py         job dirs, fingerprints, resume
      meeting_processor.py   orchestration, progress, exports
      transcript_merger.py   sentence dialogue, speaker stats
      editing.py             UI edits -> canonical document
    export/
      common.py              timestamps, atomic writes
      txt_exporter.py
      docx_exporter.py
      json_exporter.py
    ui/components.py         HTML/data-editor helpers
    evaluation/metrics.py    WER/CER/DER/speaker/timestamp metrics
  scripts/
    build_test_fixtures.py   FLEURS real-speech fixtures
    transcribe_cli.py        headless CLI
    evaluate.py              benchmark + reports
  tests/
  data/fixtures/             generated real speech (not committed)
  jobs/                      checkpoints and outputs
  models/                    Whisper CTranslate2 model cache
```

Job layout:

```
jobs/meeting-1a2b3c4d5e/
  job.json                   source, settings snapshot, fingerprints
  progress.json              current stage/progress
  job.log
  audio/audio.wav            extracted 16 kHz mono
  audio/chunks/chunk_0000.wav
  audio/chunks.json
  asr/chunk_0000.json        per-chunk transcript checkpoint
  diarization.json
  diarization.rttm
  result.json                canonical editable transcript (saved first)
  exports/transcript.{txt,docx,json}
```

Changing model/language/glossary invalidates only the affected phase.
Changing diarization settings keeps ASR. Changing the audio track invalidates
audio and downstream checkpoints. `result.json` is written before any export, so
a DOCX failure cannot lose the transcript.

---

## 10. Privacy

- Audio/video stay in `./uploads`, `./jobs` on this computer.
- All ASR/diarization inference is local.
- Network is used only to download models on first use (or if you explicitly
  choose a remote model name/path).
- No telemetry, no cloud speech API, no translation API.
- The Streamlit server binds to localhost by default. Do not expose it to the
  network without adding authentication.
- The Hugging Face token is held in the process environment/session, not written
  to `job.json`.

---

## 11. Measured evaluation

Fixtures are built from **real human FLEURS speech** (Google FLEURS,
CC-BY-4.0), not TTS or mocked transcripts:

- Russian-only clip, Polish-only clip.
- 8 alternating Russian/Polish sentences (4+4) with reference language labels.
- Three distinct Russian speakers, each speaking twice.
- Two speakers with a true 1.2 s overlapping region created by mixing two real
  clips.
- 255 s long recording.

Run:

```bash
python scripts/build_test_fixtures.py
python scripts/evaluate.py --model large-v3-turbo --long
```

Results on the development machine (ARM64 Linux VM, 9–10 CPU cores, **no CUDA**,
Whisper large-v3-turbo int8, pyannote embedding engine) are stored in
`reports/evaluation.json` and `reports/evaluation.md`. Representative numbers:

| Test | Metric | Result |
|---|---|---|
| Russian-only real clip (7.6 s) | WER / CER | **0.000 / 0.000** |
| Polish-only real clip (7.6 s) | WER / CER | **0.312 / 0.067** (mostly proper names) |
| RU/PL alternating (64.3 s), `adaptive` | WER / CER | **0.024 / 0.013** |
| RU/PL alternating, `adaptive` | RU / PL WER, language accuracy | **0.036 / 0.015**, **1.00** |
| RU/PL alternating, `auto` | WER / CER, RU WER, language accuracy | **0.455 / 0.442**, **0.964**, **0.67** |
| Three speakers (50 s) | DER / speaker accuracy | **0.216 / 1.00** |
| Three speakers | turn start / end MAE | **0.717 s / 1.173 s** |
| Two speakers + true overlap | DER (skip overlap) / accuracy | **0.278 / 1.00** |
| 255 s long recording, `small` model | chunks / elapsed / RTF | **2 / 176.5 s / 0.69** |

The `auto` failure is visual and measurable: a Russian sentence became
`«Mieżdo 10 i 11 wieczera po górnemu wrymienię...»` (Polish orthography for
Russian speech), while `adaptive` kept `«Между 10 и 11 вечера по горному
времени...»`. That is why `adaptive` is the default.

Hardware for these numbers: ARM64 Linux VM, 9–10 CPU cores, 15 GB RAM, **no
CUDA**, Whisper large-v3-turbo int8. The full report is in
`reports/evaluation.md` / `reports/evaluation.json`.

DER note: the synthetic FLEURS dialogue reference turns span each whole clip,
including the short silence at its start/end. The embedding diarizer correctly
emits speech-only turns, so the 0.25 s collar charges those boundary regions as
missed speech. Speaker assignment accuracy is still 1.00; the DER is therefore a
conservative upper bound for this fixture, not evidence of label confusion.

**Do not treat Russian-only WER as evidence for code-switching.** The alternating
fixture is the relevant test. Polish-only WER is dominated by proper names
(`Sachin Tendulkar`, `Rahul Dravid`) — exactly what the glossary is for.

Known accuracy limitations:

- Proper names and rare technical words are the main Polish errors; the
  glossary exists for this and must be filled by the user.
- The benchmark uses concatenated real clips, not a naturally recorded
  intra-sentence Russian–Polish meeting. Natural code-switch disfluencies
  (mid-word switching, heavy accent) can be harder; review the transcript.
- The embedding diarizer handles normal turn-taking well but does not split
  simultaneous speech into two parallel text streams. It selects the dominant
  speaker, flags overlap, and lets you correct it.
- Faster-whisper word timestamps are approximate (typically tens to hundreds of
  milliseconds); optional WhisperX can refine them.
- CPU throughput is much slower than GPU. The app prioritizes accuracy; do not
  lower beam size or switch to `tiny` for production quality.

---

## 12. Models and licensing

| Component | Role | License / terms |
|---|---|---|
| OpenAI Whisper large-v3-turbo weights | ASR | MIT (model weights/code). Conversion used by faster-whisper. |
| faster-whisper / CTranslate2 | Local CPU/CUDA inference runtime | MIT |
| mlx-whisper / MLX | Optional Apple Silicon Metal inference | MIT |
| `mlx-community/whisper-large-v3-turbo` | Optional MLX-converted Whisper weights | MIT (Whisper weights); check repo card |
| pyannote.audio | Diarization framework | MIT |
| `pyannote/speaker-diarization-3.1` + `pyannote/segmentation-3.0` | Gated end-to-end diarization | MIT model license, but **gated**: accept conditions and use a HF token. |
| `pyannote/wespeaker-voxceleb-resnet34-LM` | Ungated speaker embeddings | CC-BY-4.0 (attribution required) |
| Silero VAD | Voice activity detection | MIT |
| Streamlit | Web UI | Apache-2.0 |
| python-docx | DOCX export | MIT |
| FFmpeg | Audio extraction | LGPL/GPL depending on build; install your distribution’s build |
| Google FLEURS | Test audio only | CC-BY-4.0 |
| Torch / torchaudio | Tensor runtime | BSD-style |

If you redistribute the app or generated model bundles, keep the attribution for
the CC-BY-4.0 WeSpeaker model and comply with FFmpeg’s license for your build.
The app itself does not bundle model weights; they are downloaded at runtime.

---

## 13. Tests and validation

```bash
# Unit tests (fast; no model inference)
uv run pytest -m "not slow" -q

# Full real-model suite (downloads models/fixtures on first run)
uv run python scripts/build_test_fixtures.py
uv run pytest -q

# Benchmarks and WER/CER/DER report
uv run python scripts/evaluate.py --model large-v3-turbo --long
```

Coverage:

- `test_audio.py` — ffprobe, two audio tracks, 16 kHz mono extraction, corrupt
  input, silence-aware chunking.
- `test_transcription.py` — real Russian, Polish and alternating RU/PL speech;
  WER/CER, script preservation, language accuracy, per-language WER. No mock
  transcripts.
- `test_diarization.py` — real three-speaker DER, speaker accuracy, timestamp
  MAE, overlap fixture, stable ID mapping, RTTM.
- `test_pipeline.py` — full pipeline, chunk checkpoints, exports, resume without
  recomputing ASR, manual edits, 255 s long recording.
- `test_glossary.py`, `test_merger.py`, `test_export.py`,
  `test_language_metrics.py`.
- `test_backend.py`, `test_mlx_engine.py` — backend selection, MLX repo mapping
  and adapter parsing. MLX itself must be validated on Apple Silicon; this Linux
  host only runs the verified CPU path.

The tests deliberately fail rather than silently accepting a bad transcript:
thresholds are documented in the test files and can be tightened after you
validate on your own recordings.

---

## 14. Troubleshooting

| Symptom | Fix |
|---|---|
| `ffmpeg was not found on PATH` | Install FFmpeg; reopen the terminal; verify `ffmpeg -version` and `ffprobe -version`. |
| First run hangs on download | Check internet/proxy; models are ~1.6 GB. Set `HF_HOME` to a disk with space. |
| `pyannote` model 401/403 | Accept the model conditions on Hugging Face and set `HF_TOKEN`; or use the embedding engine. |
| CUDA `cublas`/`cudnn` error | Install matching CUDA runtime/cuDNN or use CPU int8. |
| GPU out of memory | Lower batch/window is internal; use CPU for very long files or a smaller model. |
| Wrong language / transliterated words | Use `adaptive`, not `auto`; check that the selected track is the participants’ microphone, not a silent/desktop track. |
| Wrong number of speakers found | Check the recording and the auto-detection range (`max_speakers`); enable **Force exactly this many speakers** when the count is known, or relabel manually. |
| No word timestamps | Use a model/settings with `word_timestamps: true`; fallback is segment-level by design. |
| DOCX export fails | `result.json` is already saved. Fix the issue (usually a locked file/permission) and press Save/Re-export. |
| Upload too large | `streamlit run app.py --server.maxUploadSize 4096` (MB). OBS files are often large; extraction happens locally. |
| Transcript edits lost after changing settings | Changing model/language/glossary invalidates cached ASR and `result.json` by design. Export before changing settings. |

---

## 15. Definition-of-done checklist

- [x] Launch locally with `streamlit run app.py`.
- [x] Upload an OBS video and inspect/select audio tracks.
- [x] Process long recordings in checkpoints and resume.
- [x] Stable `SPEAKER_01..N` IDs for the configured/detected speaker count
  (three-voice speech is covered by the regression test).
- [x] Russian and Polish preserved in original scripts; no translation.
- [x] Dialogue timestamps and word timestamps where supported.
- [x] Edit text and speaker assignments in the UI; bulk relabel.
- [x] Export TXT, DOCX and JSON; result saved before exports.
- [x] Real-speech WER/CER/DER tests and a repeatable benchmark script.
- [x] Privacy/local-only operation and model/license documentation.

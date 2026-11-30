# macOS setup and notes

The application runs natively on macOS. Apple Silicon and a recent macOS (14+ recommended for MLX wheels) are assumed. The tested development environment was
an ARM64 Linux VM, so macOS-specific UI/runtime behavior should be checked on
your Mac, but the Python stack (faster-whisper/CTranslate2, PyTorch, pyannote,
Streamlit, FFmpeg) is available for Apple Silicon.

## 1. Install

```bash
# FFmpeg (Homebrew)
brew install ffmpeg

# uv (manages the Python environment and dependencies)
curl -LsSf https://astral.sh/uv/install.sh | sh

cd meeting-transcriber
uv sync --extra mac
uv run streamlit run app.py
```

Or double-click `run.command` in Finder. It adds Homebrew and `~/.local/bin` to `PATH`, so `ffmpeg` and `uv` are found even though Finder does not read your shell profile. If macOS blocks it, run:

```bash
chmod +x run.command
./run.command
```

For a long meeting, prevent the Mac from sleeping:

```bash
caffeinate -i ./run.sh
```

Then open <http://localhost:8501>.

`uv` will download a compatible Python (3.11–3.13) if your system Python is not
supported. You do not need to activate `.venv` manually.

## 2. Acceleration on Apple Silicon

The app has two ASR backends:

| Backend | Hardware | Status |
|---|---|---|
| `mlx` (mlx-whisper) | Apple GPU via Metal / unified memory | Optional; selected by `auto` when installed |
| `faster-whisper` | Apple Silicon CPU, CTranslate2 int8 | Always available verified fallback |

Install MLX once:

```bash
uv sync --extra mac
```

`./run.command` performs this automatically on macOS. With
`transcription.backend: auto` (the default), the app selects MLX when
`mlx-whisper`/MLX is importable and falls back to faster-whisper otherwise.
You can force either path in the sidebar or `config.yaml`:

```yaml
transcription:
  backend: auto       # auto | mlx | faster-whisper
  model: large-v3-turbo
  mlx_model: ""       # optional custom mlx-community repo or local path
```

The default MLX repository is
`mlx-community/whisper-large-v3-turbo`. The first MLX run downloads the
converted model into the Hugging Face cache. MLX Whisper returns word-level
timestamps, so the JSON/DOCX word timing path remains available.

**Decoding note:** mlx-whisper 0.4.x implements greedy decoding, not beam
search. The MLX backend intentionally does not pass `beam_size`; passing it
raises `NotImplementedError: Beam search decoder is not yet implemented`. The
CPU faster-whisper fallback still uses beam search.

Diarization still runs on CPU; PyTorch MPS for pyannote is not enabled. ASR is
the dominant cost, so this is the meaningful acceleration.

**Validation note:** the CPU benchmark in this repository was run on an ARM64
Linux VM. MLX was integrated against the mlx-whisper API and unit-tested with a
stub, but it must be validated on your Mac against real Russian/Polish
recordings. Run a short meeting first, compare the transcript and word
timestamps, then use it for production. If MLX output looks wrong, select
`backend: faster-whisper` — that path is the accuracy-tested one.

MLX is Apple Silicon only. Do not select CUDA on macOS.

## 3. Models and privacy

- Whisper models are cached in `./models/whisper` (~1.6 GB for large-v3-turbo).
- The ungated pyannote WeSpeaker embedding model is cached under
  `~/.cache/huggingface`.
- The gated `pyannote/speaker-diarization-3.1` pipeline requires accepting its
  conditions on Hugging Face and setting `HF_TOKEN`.
- Audio, jobs and transcripts stay in `./uploads` and `./jobs`. No cloud speech
  API is used.
- Back up `models/whisper` and `~/.cache/huggingface` if you want to avoid
  re-downloading after a reinstall.

## 4. OBS/audio notes

- OBS MKV/MP4 files often have multiple audio tracks. Choose the track that
  contains the participant microphones, not the desktop/music mix.
- If the recording is very large, Streamlit uploads can be slow; the CLI avoids
  browser buffering:

  ```bash
  uv run python scripts/transcribe_cli.py /path/to/meeting.mkv --track 0
  ```

- The app extracts 16 kHz mono WAV and never modifies the original file.

## 5. Troubleshooting

| Symptom | Fix |
|---|---|
| `ffmpeg: command not found` | `brew install ffmpeg`; reopen Terminal. |
| `uv` cannot find Python | `uv python install 3.13` then `uv sync --extra mac`. |
| `cuda` selected by mistake | Choose `auto` or `cpu`; macOS has no CUDA. |
| Port 8501 already in use | `uv run streamlit run app.py --server.port 8502`. |
| Long job stops when lid closes | Use `caffeinate -i ./run.sh` and keep the Mac plugged in. |
| Diarization wants a token | Accept the pyannote model conditions and set `HF_TOKEN`, or use the default ungated embedding engine. |
| Slow processing | Install/select the MLX backend (`uv sync --extra mac`); close memory-heavy apps. Do not switch to a smaller model unless you accept lower accuracy. |
| `Beam search decoder is not yet implemented` | Update the app; the MLX backend no longer sends `beam_size`. mlx-whisper 0.4.x is greedy-only. Force `backend: faster-whisper` if you require beam search. |

## 6. Backend internals

`src/transcription/engine_factory.py` selects the backend. Both
`WhisperEngine` (faster-whisper) and `MLXWhisperEngine` implement
`transcribe_chunk`, `transcribe_audio`, `transcribe_file_span` and
`ensure_loaded`, so the adaptive RU/PL routing, glossary, merger and exporters
are shared. If you want whisper.cpp instead of MLX, add another implementation
with the same interface and extend the factory.

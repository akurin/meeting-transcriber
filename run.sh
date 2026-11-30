#!/usr/bin/env bash
# One-command local launch.  uv installs/synchronizes dependencies on first run.
set -euo pipefail
cd "$(dirname "$0")"

# Homebrew and uv install locations are not always present in a minimal
# desktop shell PATH (especially when launched from Finder).
export PATH="/opt/homebrew/bin:/usr/local/bin:$HOME/.local/bin:$PATH"

if ! command -v uv >/dev/null 2>&1; then
  echo "uv was not found. Install it from https://docs.astral.sh/uv/" >&2
  exit 1
fi

# On an Apple Silicon Mac, install/use the optional MLX/Metal backend.  If it
# cannot be installed, continue with the verified faster-whisper CPU path.
if [ "$(uname -s)" = "Darwin" ]; then
  if uv sync --extra mac; then
    exec uv run --extra mac streamlit run app.py "$@"
  fi
  echo "MLX extra failed to install; continuing with the CPU backend." >&2
fi

exec uv run streamlit run app.py "$@"

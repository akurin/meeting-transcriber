#!/bin/bash
# macOS double-click launcher.  Run from Finder or Terminal.
# For long meetings, prefer:  caffeinate -i ./run.sh
cd "$(dirname "$0")" || exit 1

# Finder launches do not read ~/.zshrc, so add Homebrew and uv locations.
export PATH="/opt/homebrew/bin:/usr/local/bin:$HOME/.local/bin:$PATH"

if ! command -v uv >/dev/null 2>&1; then
  echo "uv was not found. Install it from https://docs.astral.sh/uv/"
  echo "Press Enter to close."
  read -r _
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

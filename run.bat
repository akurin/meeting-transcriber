@echo off
rem One-command local launch.  Install uv first: https://docs.astral.sh/uv/
cd /d "%~dp0"
uv run streamlit run app.py %*

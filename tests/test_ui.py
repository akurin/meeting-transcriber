from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parent.parent / "app.py"


def test_app_starts_with_defaults() -> None:
    app = AppTest.from_file(str(APP), default_timeout=90)
    app.run()
    assert not app.exception
    labels = [box.label for box in app.selectbox]
    assert "Whisper model" in labels
    assert "Strategy" in labels
    strategy = next(box for box in app.selectbox if box.label == "Strategy")
    assert strategy.value == "adaptive"
    speaker_input = next(box for box in app.number_input if box.label == "Expected speakers")
    assert speaker_input.value == 3
    assert any("Meeting Transcriber" in md.value for md in app.markdown)

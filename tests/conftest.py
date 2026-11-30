"""Shared pytest fixtures.

Integration tests use real FLEURS speech (Russian/Polish) built by
scripts/build_test_fixtures.py.  They are skipped with a clear message when the
fixtures are absent, never replaced by mocked transcripts.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
FIXTURES = ROOT / "data" / "fixtures"


def fixture_path(name: str) -> Path:
    return FIXTURES / f"{name}.wav"


def _require(name: str) -> Path:
    path = fixture_path(name)
    if not path.exists():
        pytest.skip(
            f"Real-speech fixture {path} is missing. Run "
            "`python scripts/build_test_fixtures.py` first."
        )
    return path


@pytest.fixture(scope="session")
def ru_single() -> Path:
    return _require("ru_single")


@pytest.fixture(scope="session")
def pl_single() -> Path:
    return _require("pl_single")


@pytest.fixture(scope="session")
def mixed_fixture() -> Path:
    return _require("ru_pl_alternating")


@pytest.fixture(scope="session")
def three_speakers() -> Path:
    return _require("three_speakers_ru")


@pytest.fixture(scope="session")
def interrupt_fixture() -> Path:
    return _require("two_speakers_interrupt")


@pytest.fixture(scope="session")
def long_fixture() -> Path:
    return _require("long_ru_pl")


@pytest.fixture(scope="session")
def fixture_manifest():
    def load(name: str) -> dict:
        return json.loads((FIXTURES / f"{name}.json").read_text(encoding="utf-8"))

    return load


@pytest.fixture(scope="session")
def test_model() -> str:
    return os.environ.get("TEST_ASR_MODEL", "large-v3-turbo")


@pytest.fixture(scope="session")
def project_root() -> Path:
    return ROOT


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: long-running real-model integration test")
    config.addinivalue_line("markers", "integration: uses real speech and real models")

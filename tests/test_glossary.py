from __future__ import annotations

from pathlib import Path

import pytest

from src.models import TranscriptSegment, Word
from src.transcription.glossary import Glossary, GlossaryEntry, Participant


@pytest.fixture()
def glossary() -> Glossary:
    return Glossary(
        entries=[
            GlossaryEntry("проект", category="term"),
            GlossaryEntry("документ", category="term"),
            GlossaryEntry("Piotr", aliases=["Пётр", "Петр"], category="participant"),
            GlossaryEntry("Acme Sp. z o.o.", aliases=["Acme"], category="company"),
            GlossaryEntry("интеграция", aliases=["интеграцыя", "integracja"], category="term"),
        ],
        participants=[Participant("Anna Kowalska", aliases=["Анна", "Ania"])],
        fuzzy_threshold=0.82,
        min_term_length=4,
    )


def test_prompt_contains_terms_and_participants(glossary: Glossary) -> None:
    prompt = glossary.prompt_for("ru")
    assert "проект" in prompt
    assert "Anna Kowalska" in prompt
    assert "Piotr" in prompt
    assert len(prompt) < 1000


def test_corrects_typo_without_touching_inflections(glossary: Glossary) -> None:
    text = "Мы обсудим проэкт, документа и документация, а также интеграцыя."
    corrected, corrections = glossary.correct_text(text)
    assert "проект" in corrected
    assert "документа" in corrected  # valid inflection, must survive
    assert "документация" in corrected  # longer derivative, must survive
    assert "интеграция" in corrected
    assert len(corrections) == 2


def test_exact_alias_across_scripts(glossary: Glossary) -> None:
    corrected, corrections = glossary.correct_text("Сегодня Петр и Анна говорили с Acme.")
    assert "Piotr" in corrected
    assert "Anna Kowalska" in corrected
    assert "Acme Sp. z o.o." in corrected
    assert all(c.original != c.replacement for c in corrections)


def test_no_translation_or_script_rewrite(glossary: Glossary) -> None:
    text = "Dziś omówimy projekt i dokumenty."
    corrected, _ = glossary.correct_text(text)
    assert "projekt" in corrected
    assert "dokumenty" in corrected


def test_correction_preserves_leading_space_and_punctuation(glossary: Glossary) -> None:
    word = Word(0.0, 0.5, " интеграцыя,", 0.9)
    corrected, corrections = glossary.correct_word(word)
    assert corrected.word == " интеграция,"
    assert len(corrections) == 1


def test_load_yaml_and_text(tmp_path: Path) -> None:
    yaml_path = tmp_path / "g.yaml"
    yaml_path.write_text(
        """participants:
  - name: Ivan Petrov
    aliases: [Иван]
terms:
  - term: транскрибация
companies: [Example LLC]
expressions:
  - "na koniec dnia"
""",
        encoding="utf-8",
    )
    loaded = Glossary.load(yaml_path)
    assert "Ivan Petrov" in loaded.all_terms()
    assert "транскрибация" in loaded.all_terms()
    text_path = tmp_path / "g.txt"
    text_path.write_text("Piotr: Пётр, Петр\n# comment\nинтеграция\n", encoding="utf-8")
    loaded_text = Glossary.load(text_path)
    assert "Piotr" in loaded_text.all_terms()
    corrected, _ = loaded_text.correct_text("Сегодня Пётр говорил.")
    assert "Piotr" in corrected


def test_correct_segment_rebuilds_text_from_words(glossary: Glossary) -> None:
    segment = TranscriptSegment(
        start=0,
        end=2,
        speaker_id="SPEAKER_01",
        text="Мы обсудим проэкт.",
        words=[
            Word(0, 0.5, " Мы", 0.9),
            Word(0.5, 1.0, " обсудим", 0.9),
            Word(1.0, 1.5, " проэкт", 0.9),
            Word(1.5, 2.0, ".", 0.9),
        ],
    )
    corrections = glossary.correct_segment(segment)
    assert corrections
    assert "проект" in segment.text
    assert segment.words[2].word == " проект"
    assert segment.text.startswith("Мы обсудим")

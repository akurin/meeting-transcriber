from __future__ import annotations

from src.alignment.word_alignment import assign_words_to_turns, fill_missing_word_timings
from src.models import DiarizationTurn, TranscriptSegment, Word
from src.pipeline.transcript_merger import join_words, merge_transcript


def _words(specs):
    return [Word(start, end, text, 0.9) for start, end, text in specs]


def test_word_speaker_assignment_overlap_is_flagged() -> None:
    words = _words([(0.0, 0.5, " Привет"), (0.5, 1.0, " мир")])
    turns = [
        DiarizationTurn(0.0, 0.8, "SPEAKER_01"),
        DiarizationTurn(0.4, 1.0, "SPEAKER_02"),
    ]
    assigned = assign_words_to_turns(words, turns)
    assert assigned[0].speaker_id == "SPEAKER_01"
    assert assigned[1].speaker_id == "SPEAKER_02"
    assert assigned[0].overlap or assigned[1].overlap
    assert "SPEAKER_02" in assigned[0].speaker_candidates or "SPEAKER_01" in assigned[1].speaker_candidates


def test_long_turn_is_not_missed_by_many_short_turns() -> None:
    words = [Word(50.0, 50.5, " слово", 0.9)]
    turns = [DiarizationTurn(0.0, 100.0, "SPEAKER_01")]
    turns.extend(
        DiarizationTurn(float(i), i + 0.5, "SPEAKER_02") for i in range(1, 80)
    )
    assigned = assign_words_to_turns(words, turns)
    assert assigned[0].speaker_id == "SPEAKER_01"
    assert "SPEAKER_02" in assigned[0].speaker_candidates


def test_merge_splits_on_speaker_change_and_keeps_all_words() -> None:
    words = _words(
        [
            (0.0, 0.5, " Доброе"),
            (0.5, 1.0, " утро"),
            (1.0, 1.5, " сегодня"),
            (1.5, 2.0, " проект."),
            (2.2, 2.7, " Да"),
            (2.7, 3.2, " хорошо."),
        ]
    )
    segment = TranscriptSegment(
        start=0.0,
        end=3.2,
        speaker_id="UNKNOWN",
        text="Доброе утро сегодня проект. Да хорошо.",
        words=words,
        language="ru",
    )
    turns = [
        DiarizationTurn(0.0, 2.1, "SPEAKER_01"),
        DiarizationTurn(2.1, 3.2, "SPEAKER_02"),
    ]
    merged = merge_transcript([segment], turns)
    assert [s.speaker_id for s in merged] == ["SPEAKER_01", "SPEAKER_02"]
    assert "Доброе утро сегодня проект." in merged[0].text
    assert merged[1].text == "Да хорошо."
    assert sum(len(s.words) for s in merged) == len(words)
    assert merged[0].language == "ru"


def test_merge_falls_back_to_segment_text_if_word_coverage_is_poor() -> None:
    segment = TranscriptSegment(
        start=0.0,
        end=10.0,
        speaker_id="UNKNOWN",
        text="Очень длинная фраза, которая должна полностью сохраниться.",
        words=[Word(0.0, 0.5, " Очень", 0.9)],
        language="ru",
    )
    merged = merge_transcript(
        [segment], [DiarizationTurn(0.0, 10.0, "SPEAKER_01")]
    )
    assert len(merged) == 1
    assert "полностью сохраниться" in merged[0].text
    assert merged[0].speaker_id == "SPEAKER_01"


def test_merge_without_words_assigns_by_interval() -> None:
    segments = [
        TranscriptSegment(0.0, 2.0, "UNKNOWN", "Первая фраза.", language="ru"),
        TranscriptSegment(2.0, 4.0, "UNKNOWN", "Druga fraza.", language="pl"),
    ]
    turns = [
        DiarizationTurn(0.0, 2.0, "SPEAKER_01"),
        DiarizationTurn(2.0, 4.0, "SPEAKER_02"),
    ]
    merged = merge_transcript(segments, turns)
    assert [s.speaker_id for s in merged] == ["SPEAKER_01", "SPEAKER_02"]
    assert merged[1].text == "Druga fraza."


def test_fill_missing_word_timings_interpolates() -> None:
    from src.transcription.whisper_engine import AsrSegment, AsrWord

    segment = AsrSegment(
        start=1.0,
        end=3.0,
        text="раз два три",
        words=[
            AsrWord(1.0, 1.5, " раз", 0.9),
            AsrWord(0.0, 0.0, " два", 0.8),
            AsrWord(2.5, 3.0, " три", 0.8),
        ],
    )
    words = fill_missing_word_timings(segment)
    assert len(words) == 3
    assert words[1].start >= words[0].end - 0.01
    assert words[1].end <= words[2].start + 0.01


def test_join_words_normalises_spacing() -> None:
    words = _words([(0, 0.5, " Привет"), (0.5, 1.0, " ,"), (1.0, 1.5, " мир"), (1.5, 2.0, " !")])
    assert join_words(words) == "Привет, мир!"

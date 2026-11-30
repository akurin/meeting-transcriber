"""Word-level timing and speaker assignment.

faster-whisper (CTranslate2) provides DTW word timestamps, which is our primary
alignment source.  WhisperX is optional: if installed and enabled it is used to
refine timestamps, otherwise the fast path is used.  When a word has no timing,
it is distributed proportionally inside its ASR segment so that no text is lost.
"""

from __future__ import annotations

import logging

from src.models import DiarizationTurn, TranscriptSegment, Word
from src.transcription.whisper_engine import AsrResult, AsrSegment, AsrWord

logger = logging.getLogger(__name__)


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def fill_missing_word_timings(segment: AsrSegment) -> list[Word]:
    """Convert ASR words to model words, interpolating any missing timings."""
    if not segment.words:
        return []
    total_start, total_end = segment.start, segment.end
    if total_end <= total_start:
        total_end = total_start + max(0.5, len(segment.text) / 12.0)
    n = len(segment.words)
    fallback = (total_end - total_start) / max(1, n)
    words: list[Word] = []
    cursor = total_start
    for index, asr_word in enumerate(segment.words):
        start = asr_word.start
        end = asr_word.end
        if start is None or end is None or end <= start:
            start = cursor
            end = min(total_end, start + fallback)
        start = _clamp(float(start), total_start - 0.5, total_end + 0.5)
        end = _clamp(float(end), start + 0.01, total_end + 0.5)
        cursor = max(cursor, end)
        words.append(
            Word(
                start=round(start, 3),
                end=round(end, 3),
                word=asr_word.word,
                probability=asr_word.probability,
            )
        )
    # Enforce monotonic non-overlapping timings inside the segment.
    for i in range(1, len(words)):
        if words[i].start < words[i - 1].start:
            words[i].start = words[i - 1].start
        if words[i].end < words[i].start:
            words[i].end = words[i].start + 0.01
    if words:
        words[0].start = min(words[0].start, total_start)
        words[-1].end = max(words[-1].end, min(total_end, words[-1].start + 0.05))
    return words


def assign_words_to_turns(
    words: list[Word],
    turns: list[DiarizationTurn],
    nearest_tolerance: float = 2.0,
) -> list[Word]:
    """Assign each word to the speaker with the largest temporal overlap.

    Words in an overlap region are not dropped: the dominant speaker is chosen
    and ``overlap``/``speaker_candidates`` are recorded so the UI can flag it.
    """
    if not words:
        return words
    if not turns:
        for word in words:
            word.speaker_id = "UNKNOWN"
        return words
    ordered = sorted(turns, key=lambda t: (t.start, t.end))
    add_index = 0
    active: list[DiarizationTurn] = []
    for word in words:
        # Add every turn that could overlap this word.  A bisect on the word
        # start would miss a long turn that began much earlier; the sweep line
        # keeps only turns still active at this word.
        while add_index < len(ordered) and ordered[add_index].start < word.end:
            active.append(ordered[add_index])
            add_index += 1
        active = [turn for turn in active if turn.end > word.start]
        candidates: list[tuple[float, DiarizationTurn]] = []
        for turn in active:
            overlap = min(word.end, turn.end) - max(word.start, turn.start)
            if overlap > 0:
                candidates.append((overlap, turn))
        if candidates:
            candidates.sort(key=lambda x: (-x[0], x[1].start))
            best_overlap, best_turn = candidates[0]
            word.speaker_id = best_turn.speaker_id
            word.overlap = best_turn.overlap
            word.speaker_candidates = list(best_turn.speaker_candidates)
            if len(candidates) > 1:
                second_overlap, second = candidates[1]
                if second.speaker_id != best_turn.speaker_id:
                    if second_overlap >= 0.15 * max(0.01, word.duration):
                        word.overlap = True
                        word.speaker_candidates = sorted(
                            set(word.speaker_candidates)
                            | {best_turn.speaker_id, second.speaker_id}
                        )
        else:
            nearest = min(
                ordered,
                key=lambda t: min(abs(word.start - t.end), abs(t.start - word.end)),
            )
            distance = min(abs(word.start - nearest.end), abs(nearest.start - word.end))
            word.speaker_id = nearest.speaker_id if distance <= nearest_tolerance else "UNKNOWN"
            word.overlap = False
            word.speaker_candidates = []
    return words


def align_words_with_whisperx(
    result: AsrResult,
    audio_path: str,
    language: str,
    model_name: str | None = None,
    device: str = "cpu",
) -> AsrResult:
    """Optional WhisperX refinement.  Never raises; falls back on any failure."""
    try:
        import whisperx  # type: ignore
    except Exception as exc:
        logger.info("WhisperX not installed; using faster-whisper word timestamps (%s)", exc)
        return result
    try:
        segments_for_align = [
            {
                "start": s.start,
                "end": s.end,
                "text": s.text,
                "words": [
                    {"word": w.word, "start": w.start, "end": w.end, "score": w.probability or 0.0}
                    for w in s.words
                ],
            }
            for s in result.segments
        ]
        align_model, metadata = whisperx.load_align_model(
            language_code=language,
            device=device,
            model_name=model_name,
        )
        aligned = whisperx.align(
            segments_for_align,
            align_model,
            metadata,
            audio_path,
            device,
            return_char_alignments=False,
        )
        updated: list[AsrSegment] = []
        for source, target in zip(result.segments, aligned.get("segments", [])):
            words = []
            for raw in target.get("words") or []:
                if raw.get("start") is None or raw.get("end") is None:
                    continue
                words.append(
                    AsrWord(
                        float(raw["start"]),
                        float(raw["end"]),
                        raw.get("word") or "",
                        raw.get("score"),
                    )
                )
            if words:
                source.words = words
            updated.append(source)
        logger.info("WhisperX alignment refined %d segment(s)", len(updated))
        return result
    except Exception as exc:
        logger.warning("WhisperX alignment failed; keeping faster-whisper timings: %s", exc)
        return result


def segments_from_asr(
    result: AsrResult,
    align: bool = False,
    audio_path: str | None = None,
    language: str | None = None,
    whisperx_model: str | None = None,
    device: str = "cpu",
) -> list[TranscriptSegment]:
    """Convert ASR segments into transcript segments (no speaker yet)."""
    if align and audio_path and language:
        result = align_words_with_whisperx(
            result, audio_path, language, model_name=whisperx_model, device=device
        )
    output: list[TranscriptSegment] = []
    for segment in result.segments:
        words = fill_missing_word_timings(segment)
        output.append(
            TranscriptSegment(
                start=round(segment.start, 3),
                end=round(segment.end, 3),
                speaker_id="UNKNOWN",
                text=segment.text.strip(),
                language=segment.language,
                words=words,
                confidence=segment.confidence,
            )
        )
    return output

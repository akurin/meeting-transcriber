"""Merge ASR segments, word timings and diarization turns into dialogue."""

from __future__ import annotations

import logging
import re
from collections import Counter

from src.alignment.word_alignment import assign_words_to_turns
from src.models import DiarizationTurn, TranscriptSegment, Word
from src.transcription import language_detection as langdet

logger = logging.getLogger(__name__)

_ALNUM_RE = re.compile(r"[\w\u0400-\u04FF]", re.UNICODE)
_SENTENCE_END = (".", "!", "?", "…", "。", "！", "？")


def join_words(words: list[Word]) -> str:
    text = "".join(w.word for w in words)
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"\s+([,.;:!?…%])", r"\1", text)
    text = re.sub(r"([(\[{])\s+", r"\1", text)
    text = re.sub(r"\s+([)\]}])", r"\1", text)
    return text.strip()


def _alnum_count(text: str) -> int:
    return len(_ALNUM_RE.findall(text or ""))


def _speaker_for_interval(start: float, end: float, turns: list[DiarizationTurn]) -> tuple[str, bool, list[str]]:
    overlaps: dict[str, float] = {}
    for turn in turns:
        overlap = min(end, turn.end) - max(start, turn.start)
        if overlap > 0:
            overlaps[turn.speaker_id] = overlaps.get(turn.speaker_id, 0.0) + overlap
    if overlaps:
        best = max(overlaps, key=overlaps.get)
        candidates = sorted(overlaps) if len(overlaps) > 1 else []
        return best, len(overlaps) > 1, candidates
    if not turns:
        return "UNKNOWN", False, []
    nearest = min(turns, key=lambda t: min(abs(start - t.end), abs(t.start - end)))
    return nearest.speaker_id, False, []


def _dedupe_words(words: list[Word]) -> list[Word]:
    words = sorted(words, key=lambda w: (w.start, w.end))
    output: list[Word] = []
    for word in words:
        if output:
            previous = output[-1]
            if (
                abs(word.start - previous.start) < 0.05
                and word.word.strip().casefold() == previous.word.strip().casefold()
                and abs(word.end - previous.end) < 0.15
            ):
                continue
        output.append(word)
    return output


def merge_transcript(
    segments: list[TranscriptSegment],
    turns: list[DiarizationTurn],
    max_gap_seconds: float = 0.9,
    max_segment_seconds: float = 25.0,
) -> list[TranscriptSegment]:
    """Assign speakers to words and rebuild sentence-level dialogue segments."""
    if not segments:
        return []
    all_words: list[Word] = []
    hints: list[str | None] = []
    total_original_chars = 0
    for segment in segments:
        total_original_chars += _alnum_count(segment.text)
        hints.append(segment.language)
        if segment.words:
            all_words.extend(segment.words)
    all_words = _dedupe_words(all_words)
    total_word_chars = sum(_alnum_count(w.word) for w in all_words)

    # If word timestamps lost a substantial part of the text, do not throw the
    # text away: fall back to segment-level association.
    use_words = bool(all_words) and (
        total_original_chars == 0 or total_word_chars >= 0.80 * total_original_chars
    )
    if not use_words:
        if all_words:
            logger.warning(
                "Word timestamps cover only %d/%d letters; using segment-level timings",
                total_word_chars,
                total_original_chars,
            )
        output: list[TranscriptSegment] = []
        for segment in segments:
            speaker, overlap, candidates = _speaker_for_interval(segment.start, segment.end, turns)
            text = segment.text.strip()
            if not text:
                continue
            language = langdet.language_label(text, segment.language)
            for word in segment.words:
                word.speaker_id = speaker
            output.append(
                TranscriptSegment(
                    start=segment.start,
                    end=segment.end,
                    speaker_id=speaker,
                    text=text,
                    language=language,
                    words=segment.words,
                    confidence=segment.confidence,
                    overlap=overlap,
                    speaker_candidates=candidates,
                )
            )
        return _merge_adjacent(output)

    assign_words_to_turns(all_words, turns)
    output = []
    bucket: list[Word] = []
    hint_by_start = sorted(
        [(s.start, s.language) for s in segments if s.language],
        key=lambda x: x[0],
    )

    def hint_for(time: float) -> str | None:
        if not hint_by_start:
            return None
        best = None
        for start, language in hint_by_start:
            if start <= time + 0.05:
                best = language
            else:
                break
        return best

    def flush() -> None:
        nonlocal bucket
        if not bucket:
            return
        text = join_words(bucket)
        if not text:
            bucket = []
            return
        speaker = bucket[0].speaker_id or "UNKNOWN"
        language = langdet.language_label(text, hint_for(bucket[0].start))
        probabilities = [w.probability for w in bucket if w.probability is not None]
        confidence = sum(probabilities) / len(probabilities) if probabilities else None
        overlap = any(w.overlap for w in bucket)
        candidates = sorted({c for w in bucket for c in w.speaker_candidates})
        for word in bucket:
            word.language = language
        output.append(
            TranscriptSegment(
                start=round(bucket[0].start, 3),
                end=round(max(w.end for w in bucket), 3),
                speaker_id=speaker,
                text=text,
                language=language,
                words=list(bucket),
                confidence=confidence,
                overlap=overlap,
                speaker_candidates=candidates,
            )
        )
        bucket = []

    for word in all_words:
        if not bucket:
            bucket.append(word)
            continue
        previous = bucket[-1]
        speaker_changed = (word.speaker_id or "UNKNOWN") != (previous.speaker_id or "UNKNOWN")
        gap = word.start - previous.end
        sentence_end = previous.word.strip().endswith(_SENTENCE_END)
        too_long = word.end - bucket[0].start >= max_segment_seconds
        if speaker_changed or gap > max_gap_seconds or (sentence_end and gap > 0.05) or too_long:
            flush()
            bucket.append(word)
        else:
            bucket.append(word)
    flush()

    # Remove exact duplicates that can appear after code-switch re-decoding.
    deduped: list[TranscriptSegment] = []
    for segment in output:
        if deduped:
            prior = deduped[-1]
            if (
                segment.speaker_id == prior.speaker_id
                and abs(segment.start - prior.start) < 0.2
                and segment.text.casefold() == prior.text.casefold()
            ):
                continue
        deduped.append(segment)
    return _merge_adjacent(deduped)


def _merge_adjacent(segments: list[TranscriptSegment]) -> list[TranscriptSegment]:
    """Merge same-speaker fragments that are obviously one sentence."""
    if not segments:
        return []
    merged = [segments[0]]
    for segment in segments[1:]:
        last = merged[-1]
        if (
            segment.speaker_id == last.speaker_id
            and segment.start - last.end < 0.35
            and not last.text.rstrip().endswith(_SENTENCE_END)
            and (segment.end - last.start) < 25.0
        ):
            last.end = segment.end
            last.text = f"{last.text.rstrip()} {segment.text.lstrip()}".strip()
            last.words.extend(segment.words)
            last.overlap = last.overlap or segment.overlap
            last.speaker_candidates = sorted(set(last.speaker_candidates) | set(segment.speaker_candidates))
            probs = [
                (w.probability, max(0.01, w.end - w.start))
                for w in last.words
                if w.probability is not None
            ]
            if probs:
                total = sum(d for _, d in probs)
                last.confidence = sum(p * d for p, d in probs) / total
        else:
            merged.append(segment)
    return merged


def speaker_statistics(segments: list[TranscriptSegment]) -> dict[str, dict]:
    stats: dict[str, dict] = {}
    for segment in segments:
        entry = stats.setdefault(
            segment.speaker_id,
            {"segments": 0, "speaking_seconds": 0.0, "words": 0},
        )
        entry["segments"] += 1
        entry["speaking_seconds"] += max(0.0, segment.end - segment.start)
        entry["words"] += len(segment.words) or len(segment.text.split())
    for entry in stats.values():
        entry["speaking_seconds"] = round(entry["speaking_seconds"], 1)
    return dict(sorted(stats.items()))


def count_languages(segments: list[TranscriptSegment]) -> dict[str, int]:
    return dict(Counter(s.language or "unknown" for s in segments))

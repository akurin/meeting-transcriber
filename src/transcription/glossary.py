"""Vocabulary / glossary handling with conservative post-correction.

The glossary is used in two places:

1. As a Whisper prompt/hotword list (biasing decoding towards names and terms).
2. As a conservative post-processor that fixes obvious ASR misspellings of
   those terms.  It never translates and never rewrites a sentence: only tokens
   that closely match a known term (or exactly match an explicit alias) are
   replaced.  Russian/Polish inflections are preserved rather than replaced by
   the nominative form.
"""

from __future__ import annotations

import csv
import json
import logging
import re
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from pathlib import Path
from typing import Iterable

import yaml

from src.models import TranscriptSegment, Word
from src.transcription.language_detection import LATIN, CYRILLIC, script_counts, _letter_script

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"([\w\u0400-\u04FF]+(?:[-'’][\w\u0400-\u04FF]+)*)", re.UNICODE)
_WORD_PARTS_RE = re.compile(
    r"^(\s*)([^\w\u0400-\u04FF]*)([\w\u0400-\u04FF]+(?:[-'’][\w\u0400-\u04FF]+)*)(.*)$",
    re.UNICODE,
)
_STOPWORDS = {
    "это",
    "что",
    "как",
    "для",
    "или",
    "если",
    "когда",
    "тоже",
    "очень",
    "просто",
    "тогда",
    "чтобы",
    "który",
    "która",
    "które",
    "jest",
    "także",
    "bardzo",
    "proszę",
    "dziękuję",
}


@dataclass
class GlossaryEntry:
    canonical: str
    aliases: list[str] = field(default_factory=list)
    category: str = "term"

    def all_forms(self) -> list[str]:
        return [self.canonical, *self.aliases]


@dataclass
class Correction:
    original: str
    replacement: str
    score: float
    matched: str
    category: str = "term"

    def to_dict(self) -> dict:
        return {
            "original": self.original,
            "replacement": self.replacement,
            "score": round(self.score, 3),
            "matched": self.matched,
            "category": self.category,
        }


@dataclass
class Participant:
    name: str
    role: str = ""
    aliases: list[str] = field(default_factory=list)


class Glossary:
    def __init__(
        self,
        entries: Iterable[GlossaryEntry] = (),
        participants: Iterable[Participant] = (),
        source_path: str | None = None,
        fuzzy_threshold: float = 0.82,
        min_term_length: int = 4,
    ) -> None:
        self.entries = [e for e in entries if e.canonical.strip()]
        self.participants = [p for p in participants if p.name.strip()]
        self.source_path = source_path
        self.fuzzy_threshold = fuzzy_threshold
        self.min_term_length = min_term_length
        # Add participant names as glossary entries.
        for participant in self.participants:
            self.entries.append(
                GlossaryEntry(
                    participant.name,
                    aliases=list(participant.aliases),
                    category="participant",
                )
            )
        self._alias_map: dict[str, GlossaryEntry] = {}
        self._term_by_script: dict[str, list[GlossaryEntry]] = {CYRILLIC: [], LATIN: []}
        for entry in self.entries:
            for alias in entry.aliases:
                self._alias_map.setdefault(alias.casefold(), entry)
            script, _ = self._entry_script(entry.canonical)
            self._term_by_script.setdefault(script, []).append(entry)

    # ------------------------------------------------------------------ load
    @classmethod
    def load(
        cls,
        path: str | Path,
        fuzzy_threshold: float = 0.82,
        min_term_length: int = 4,
    ) -> "Glossary":
        source = Path(path)
        if not source.exists():
            raise FileNotFoundError(f"Glossary file not found: {source}")
        text = source.read_text(encoding="utf-8-sig")
        suffix = source.suffix.lower()
        if suffix in {".yaml", ".yml"}:
            data = yaml.safe_load(text) or {}
            return cls._from_mapping(
                data if isinstance(data, dict) else {}, source, fuzzy_threshold, min_term_length
            )
        if suffix == ".json":
            data = json.loads(text or "{}")
            return cls._from_mapping(
                data if isinstance(data, dict) else {}, source, fuzzy_threshold, min_term_length
            )
        if suffix == ".csv":
            return cls._from_csv(text, source, fuzzy_threshold, min_term_length)
        return cls._from_text(text, source, fuzzy_threshold, min_term_length)

    @classmethod
    def _from_mapping(cls, data: dict, source: Path, threshold: float, min_len: int) -> "Glossary":
        participants = []
        for item in data.get("participants") or []:
            if isinstance(item, str):
                participants.append(Participant(item))
            elif isinstance(item, dict):
                participants.append(
                    Participant(
                        name=str(item.get("name") or ""),
                        role=str(item.get("role") or ""),
                        aliases=[str(a) for a in item.get("aliases") or []],
                    )
                )
        entries: list[GlossaryEntry] = []
        categories = {
            "companies": "company",
            "terms": "term",
            "expressions": "expression",
            "products": "product",
        }
        for key, category in categories.items():
            for item in data.get(key) or []:
                if isinstance(item, str):
                    entries.append(GlossaryEntry(item, category=category))
                elif isinstance(item, dict):
                    canonical = str(item.get("canonical") or item.get("term") or "")
                    entries.append(
                        GlossaryEntry(
                            canonical,
                            aliases=[str(a) for a in item.get("aliases") or []],
                            category=category,
                        )
                    )
        # Optional generic "entries" list.
        for item in data.get("entries") or []:
            if isinstance(item, str):
                entries.append(GlossaryEntry(item))
            elif isinstance(item, dict):
                entries.append(
                    GlossaryEntry(
                        str(item.get("canonical") or ""),
                        aliases=[str(a) for a in item.get("aliases") or []],
                        category=str(item.get("category") or "term"),
                    )
                )
        return cls(entries, participants, str(source), threshold, min_len)

    @classmethod
    def _from_csv(cls, text: str, source: Path, threshold: float, min_len: int) -> "Glossary":
        entries: list[GlossaryEntry] = []
        reader = csv.DictReader(text.splitlines())
        for row in reader:
            canonical = (row.get("term") or row.get("canonical") or "").strip()
            if not canonical:
                continue
            aliases_raw = row.get("aliases") or row.get("variants") or ""
            aliases = [a.strip() for a in re.split(r"[;|]", aliases_raw) if a.strip()]
            entries.append(
                GlossaryEntry(canonical, aliases, (row.get("category") or "term").strip())
            )
        return cls(entries, (), str(source), threshold, min_len)

    @classmethod
    def _from_text(cls, text: str, source: Path, threshold: float, min_len: int) -> "Glossary":
        entries = []
        for raw in text.splitlines():
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if ":" in line:
                left, right = line.split(":", 1)
                canonical = left.strip()
                aliases = [a.strip() for a in right.split(",") if a.strip()]
            else:
                canonical, aliases = line, []
            if canonical:
                entries.append(GlossaryEntry(canonical, aliases))
        return cls(entries, (), str(source), threshold, min_len)

    @classmethod
    def from_terms(cls, terms: Iterable[str], **kwargs) -> "Glossary":
        return cls([GlossaryEntry(t) for t in terms if t.strip()], **kwargs)

    # --------------------------------------------------------------- prompts
    def all_terms(self) -> list[str]:
        out: list[str] = []
        for participant in self.participants:
            out.append(participant.name)
        for entry in self.entries:
            out.append(entry.canonical)
        # Stable unique, preserving order.
        return list(dict.fromkeys(t.strip() for t in out if t.strip()))

    def prompt_for(self, language: str | None = None, max_chars: int = 700) -> str:
        terms = self.all_terms()
        if not terms:
            return ""
        head = {
            "pl": "Rozmowa po rosyjsku i polsku. Uczestnicy i terminy: ",
            "ru": "Разговор на русском и польском. Участники и термины: ",
        }.get(language or "", "Разговор на русском и польском. Участники и термины: ")
        prompt = head + ", ".join(terms) + ". Не переводить речь."
        if len(prompt) > max_chars:
            prompt = prompt[:max_chars].rsplit(",", 1)[0] + "."
        return prompt

    def hotwords(self, max_chars: int = 400) -> str:
        terms = self.all_terms()
        text = ", ".join(terms)
        return text[:max_chars]

    # ------------------------------------------------------------ correction
    @staticmethod
    def _entry_script(term: str) -> tuple[str, float]:
        counts = script_counts(term)
        total = counts[CYRILLIC] + counts[LATIN]
        if total == 0:
            return CYRILLIC, 0.0
        if counts[CYRILLIC] >= counts[LATIN]:
            return CYRILLIC, counts[CYRILLIC] / total
        return LATIN, counts[LATIN] / total

    @staticmethod
    def _normalise(token: str) -> str:
        return token.casefold().replace("’", "'")

    @staticmethod
    def _is_inflection(token: str, canonical: str) -> bool:
        """Avoid turning "проекта" into "проект" or "projektu" into "projekt"."""
        t, c = token.casefold(), canonical.casefold()
        if t == c:
            return True
        if len(t) > len(c) and t.startswith(c) and len(t) - len(c) <= 4:
            return True
        if len(c) > len(t) and c.startswith(t) and len(c) - len(t) <= 2:
            return True
        return False

    @staticmethod
    def _match_case(original: str, canonical: str) -> str:
        if original.isupper() and len(original) > 1:
            return canonical.upper()
        if original[:1].isupper() and canonical[:1].islower():
            return canonical[:1].upper() + canonical[1:]
        return canonical

    def _best_entry(self, token: str) -> tuple[GlossaryEntry | None, float]:
        token_script, _ = self._entry_script(token)
        best_entry = None
        best_score = 0.0
        for entry in self._term_by_script.get(token_script, []):
            canonical = entry.canonical
            score = SequenceMatcher(None, self._normalise(token), self._normalise(canonical)).ratio()
            if score > best_score:
                best_entry, best_score = entry, score
        return best_entry, best_score

    def _correct_token(self, token: str) -> Correction | None:
        stripped = token.strip()
        if len(stripped) < self.min_term_length:
            return None
        lower = stripped.casefold()
        if lower in _STOPWORDS:
            return None
        # Exact explicit alias (safe, includes multi-word aliases handled earlier).
        alias_entry = self._alias_map.get(lower)
        if alias_entry and self._normalise(stripped) != self._normalise(alias_entry.canonical):
            return Correction(
                stripped,
                self._match_case(stripped, alias_entry.canonical),
                1.0,
                alias_entry.canonical,
                alias_entry.category,
            )
        # Exact canonical -> leave untouched.
        for entry in self.entries:
            if self._normalise(entry.canonical) == lower:
                return None
        entry, score = self._best_entry(stripped)
        if entry is None or score < self.fuzzy_threshold:
            return None
        if self._is_inflection(stripped, entry.canonical):
            return None
        # A one-character difference in a short generic word is too risky unless
        # it is a participant/company/product name supplied by the user.
        if (
            score < 0.94
            and entry.category in {"term", "expression"}
            and len(stripped) <= self.min_term_length + 1
        ):
            return None
        if _letter_script(stripped[0]) != _letter_script(entry.canonical[0]):
            return None
        return Correction(
            stripped,
            self._match_case(stripped, entry.canonical),
            score,
            entry.canonical,
            entry.category,
        )

    def _apply_phrase_aliases(self, text: str) -> tuple[str, list[Correction]]:
        corrections: list[Correction] = []
        # Only explicit multi-word aliases are replaced, never fuzzy phrases.
        for alias, entry in sorted(self._alias_map.items(), key=lambda kv: -len(kv[0])):
            if " " not in alias:
                continue
            pattern = re.compile(re.escape(alias), re.IGNORECASE)
            if pattern.search(text):
                def repl(match: re.Match) -> str:
                    original = match.group(0)
                    replacement = self._match_case(original, entry.canonical)
                    corrections.append(
                        Correction(original, replacement, 1.0, entry.canonical, entry.category)
                    )
                    return replacement

                text = pattern.sub(repl, text)
        return text, corrections

    def correct_text(self, text: str) -> tuple[str, list[Correction]]:
        if not self.entries:
            return text, []
        text, corrections = self._apply_phrase_aliases(text)
        out: list[str] = []
        last = 0
        for match in _TOKEN_RE.finditer(text):
            out.append(text[last : match.start()])
            token = match.group(0)
            correction = self._correct_token(token)
            if correction:
                out.append(correction.replacement)
                corrections.append(correction)
            else:
                out.append(token)
            last = match.end()
        out.append(text[last:])
        return "".join(out), corrections

    def correct_word(self, word: Word) -> tuple[Word, list[Correction]]:
        match = _WORD_PARTS_RE.match(word.word)
        if not match:
            return word, []
        leading, pre_punct, core, trailing = match.groups()
        correction = self._correct_token(core)
        if not correction:
            return word, []
        corrected = word.to_dict()
        corrected["word"] = f"{leading}{pre_punct}{correction.replacement}{trailing}"
        return Word.from_dict(corrected), [correction]

    def correct_segment(self, segment: TranscriptSegment) -> list[Correction]:
        if segment.words:
            corrections: list[Correction] = []
            new_words: list[Word] = []
            for word in segment.words:
                new_word, found = self.correct_word(word)
                new_words.append(new_word)
                corrections.extend(found)
            if corrections:
                segment.words = new_words
                segment.text = _join_words(new_words)
            return corrections
        corrected, corrections = self.correct_text(segment.text)
        if corrections:
            segment.text = corrected
        return corrections

    def correct_segments(self, segments: Iterable[TranscriptSegment]) -> list[Correction]:
        all_corrections: list[Correction] = []
        for segment in segments:
            all_corrections.extend(self.correct_segment(segment))
        return all_corrections

    def participant_names(self) -> list[str]:
        return [p.name for p in self.participants]


def _join_words(words: list[Word]) -> str:
    text = "".join(w.word for w in words)
    # faster-whisper usually includes leading spaces, but not always after a
    # timestamp jump.  Avoid gluing words together.
    result = re.sub(r"\s+", " ", text).strip()
    result = re.sub(r"\s+([,.;:!?…])", r"\1", result)
    result = re.sub(r"([(\[{])\s+", r"\1", result)
    return result


def apply_glossary(
    segments: Iterable[TranscriptSegment], glossary: Glossary | None
) -> list[Correction]:
    if glossary is None:
        return []
    return glossary.correct_segments(segments)

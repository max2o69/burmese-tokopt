"""Lossless Myanmar (Burmese) orthographic syllable segmentation with exact offsets.

Guarantees the exact round-trip invariant for every string ``text``:
    "".join(span.text for span in segment_syllables(text)) == text

Syllable boundaries are intended for internal analysis, metrics, and span alignment—never
injected as physical separator characters into LLM prompts.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

SpanKind = Literal["my_syllable", "my_digit", "my_punct", "whitespace", "other"]

# Core Myanmar Unicode block (U+1000..U+109F) plus Extended-A/B
_MY_LETTER_OR_MARK = r"[\u1000-\u103F\u104C-\u109F\uAA60-\uAA7F\uA9E0-\uA9FF]"
_MY_DIGIT_RUN = r"[\u1040-\u1049]+"
_MY_PUNCT = r"[\u104A\u104B]"
_WHITESPACE_RUN = r"\s+"

# High-level coarse chunker separating Myanmar letter/mark runs from digits, punctuation,
# whitespace, and non-Myanmar runs (English, ASCII digits, symbols, etc.).
_COARSE_TOKEN_RE = re.compile(
    rf"(?P<whitespace>{_WHITESPACE_RUN})"
    rf"|(?P<my_digit>{_MY_DIGIT_RUN})"
    rf"|(?P<my_punct>{_MY_PUNCT})"
    rf"|(?P<my_run>{_MY_LETTER_OR_MARK}+)"
    rf"|(?P<other>[^\s\u1000-\u109F\uAA60-\uAA7F\uA9E0-\uA9FF]+)"
)

# Within a contiguous Myanmar letter/mark run, split before a new orthographic syllable onset:
# - Consonant U+1000..U+1021 (or independent vowel/symbol U+1023..U+1027, U+1029..U+102A, U+104C..U+104F)
# - NOT at index 0 of the run (handled cleanly via position check)
# - NOT preceded by virama U+1039 (subjoined stacked consonant stays with its cluster)
# - NOT followed by asat U+103A or virama U+1039 (final/coda consonant or kinzi stays with preceding syllable)
# - NOT followed by non-canonical dot-below + asat (\u1037\u103A)
_SYLLABLE_START_RE = re.compile(
    r"(?<!\u1039)"
    r"(?:"
    r"[\u1000-\u1021](?![\u103A\u1039]|\u1037\u103A)"
    r"|[\u1023-\u1027\u1029\u102A\u104C-\u104F]"
    r")"
)


@dataclass(frozen=True, slots=True)
class SyllableSpan:
    """An exact character-offset span inside the original text."""

    text: str
    start: int
    end: int
    kind: SpanKind


def _split_myanmar_run(run: str, base_offset: int) -> list[SyllableSpan]:
    """Split a contiguous Myanmar letter/mark run into orthographic syllable spans."""
    if not run:
        return []

    cut_points: list[int] = [0]
    for match in _SYLLABLE_START_RE.finditer(run):
        pos = match.start()
        if pos > 0:
            # Avoid splitting if the preceding chunk contains ONLY orphaned marks/combining chars
            # (e.g., stray leading vowel sign in noisy input).
            prev_chunk = run[cut_points[-1] : pos]
            if any("\u1000" <= ch <= "\u102A" or "\u104C" <= ch <= "\u104F" or ch == "\u103F" for ch in prev_chunk):
                cut_points.append(pos)

    cut_points.append(len(run))

    spans: list[SyllableSpan] = []
    for i in range(len(cut_points) - 1):
        s = cut_points[i]
        e = cut_points[i + 1]
        spans.append(
            SyllableSpan(
                text=run[s:e],
                start=base_offset + s,
                end=base_offset + e,
                kind="my_syllable",
            )
        )
    return spans


def segment_syllables(text: str) -> list[SyllableSpan]:
    """Segment ``text`` into lossless spans with exact offsets.

    Always preserves byte/character exactness:
        "".join(span.text for span in segment_syllables(text)) == text
    """
    if not text:
        return []

    spans: list[SyllableSpan] = []
    for match in _COARSE_TOKEN_RE.finditer(text):
        kind = match.lastgroup
        start, end = match.span()
        chunk = match.group()
        if kind == "my_run":
            spans.extend(_split_myanmar_run(chunk, start))
        elif kind in ("whitespace", "my_digit", "my_punct", "other"):
            spans.append(SyllableSpan(text=chunk, start=start, end=end, kind=kind))
        else:  # pragma: no cover - defensive fallback
            spans.append(SyllableSpan(text=chunk, start=start, end=end, kind="other"))

    return spans


def count_burmese_syllables(text: str) -> int:
    """Count orthographic Burmese syllable spans (excluding whitespace, digits, punctuation, Latin)."""
    return sum(1 for span in segment_syllables(text) if span.kind == "my_syllable")


def burmese_syllables(text: str) -> list[str]:
    """Return only the Burmese orthographic syllable strings in order."""
    return [span.text for span in segment_syllables(text) if span.kind == "my_syllable"]

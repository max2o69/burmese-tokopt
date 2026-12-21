"""Protected Burmese span detection for selective translation.

Identifies sensitive spans—quotes, URLs/IDs, dates/currency/numbers, and Burmese named
entities (honorific-anchored personal names and place/organization suffixes)—so selective
translation preserves their exact Myanmar orthography instead of risking MT corruption.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

SpanCategory = Literal["quote", "url_or_id", "date_or_number", "entity", "custom"]

_CATEGORY_PRIORITY: dict[SpanCategory, int] = {
    "custom": 5,
    "quote": 4,
    "url_or_id": 3,
    "date_or_number": 2,
    "entity": 1,
}

# Myanmar letters + combining marks (excluding digits U+1040..1049 and punct U+104A..104B)
_MY_WORD_CHAR = r"[\u1000-\u103F\u104C-\u104F]"

# Quoted strings (ASCII double quotes, smart quotes, guillemets)
_QUOTE_RE = re.compile(r'"[^"\n]{2,}"|“[^”\n]{2,}”|‘[^’\n]{2,}’|«[^»\n]{2,}»')

# URLs, emails, and structured alphanumeric reference IDs (e.g. INV-2026-042)
_URL_OR_ID_RE = re.compile(
    r"https?://\S+|www\.\S+|[\w.+-]+@[\w-]+\.[\w.-]+|\b[A-Z]{2,}-\d[\w-]*\b"
)

# Burmese months (traditional + Gregorian loanwords)
_MY_MONTHS = (
    r"ဇန်နဝါရီ|ဖေဖော်ဝါရီ|မတ်|ဧပြီ|မေ|ဇွန်|ဇူလိုင်|ဩဂုတ်|စက်တင်ဘာ|အောက်တိုဘာ|နိုဝင်ဘာ|ဒီဇင်ဘာ|"
    r"တန်ခူး|ကဆုန်|နယုန်|ဝါဆို|ဝါခေါင်|တော်သလင်း|သီတင်းကျွတ်|တန်ဆောင်မုန်း|နတ်တော်|ပြာသို|တပို့တွဲ|တပေါင်း"
)

_NUM = r"[0-9၀-၉]+(?:[.,][0-9၀-၉]+)*"

# Compound Burmese dates, times, currency amounts, and standalone numerical quantities
_DATE_OR_NUM_RE = re.compile(
    rf"(?:{_NUM}\s*ခုနှစ်\s*)?"
    rf"(?:(?:{_MY_MONTHS})လ?\s*{_NUM}\s*ရက်(?:နေ့)?)"
    rf"|(?:{_NUM}\s*ခုနှစ်)"
    rf"|(?:ကျပ်\s*{_NUM}(?:\s*(?:သိန်း|သောင်း|ထောင်|ရာ|သန်း|ဘီလီယံ))?)"
    rf"|(?:{_NUM}\s*(?:ကျပ်|ဒေါ်လာ|ရာခိုင်နှုန်း|%|သိန်း|သန်း|ဘီလီယံ|နာရီ|မိနစ်|ရက်|လ|နှစ်))"
    rf"|(?:(?:USD|MMK|\$)\s*{_NUM})"
)

# Burmese honorific prefixes anchoring personal names
_HONORIFICS = r"(?:ဒေါက်တာ|ဗိုလ်ချုပ်|သမ္မတ|ဝန်ကြီး|ဆရာမ|ဆရာ|မောင်|ဦး|ဒေါ်|ကို)"

# Common Burmese postpositions/case markers that terminate a noun phrase cleanly.
# Single-consonant case markers like က/မှ/သို့ must NOT match mid-syllable (e.g., ကျော်, ကွန်)
# where the consonant is followed by a medial/vowel/asat/virama mark [\u102B-\u103E].
_CASE_MARKERS = (
    r"သည်|ကို(?![\u102B-\u103E])|က(?![\u102B-\u103E])|မှ(?![\u102B-\u103E])|သို့|"
    r"တွင်|၏|နှင့်|၌|အား|ဟု|မှာ|ထံ|အတွက်|အပေါ်|အတွင်း|အရ|များ|တို့"
)

# Honorific + 1..20 Myanmar letters/marks, stopping cleanly before case markers / whitespace / punct
_HONORIFIC_NAME_RE = re.compile(
    rf"(?<![\u1000-\u103F])(?:{_HONORIFICS})(?:(?!{_CASE_MARKERS}){_MY_WORD_CHAR}){{1,20}}"
)

# Proper noun suffixes (cities, regions, universities, banks, ministries, companies, hospitals)
_ORG_PLACE_SUFFIXES = (
    r"တိုင်းဒေသကြီး|ပြည်နယ်|တက္ကသိုလ်|ဗဟိုဘဏ်|ဝန်ကြီးဌာန|ကုမ္ပဏီ|ဆေးရုံ|လေဆိပ်|မြို့နယ်|မြို့"
)

# Prefix tokens that are grammatical words/particles, not part of a preceding entity name.
# Guard single-consonant particles (က/မှ/ကို) from stripping onsets with combining marks (e.g. ကျန်း).
_LEADING_PARTICLE_RE = re.compile(
    r"^(?:အဆိုပါ|ထို့အပြင်|ထို့နောက်|၎င်း|ဤ|ထို|ယင်း|အတွင်းရှိ|ရှိ|"
    r"မှ(?![\u102B-\u103E])|သို့|တွင်|နှင့်|သည်|က(?![\u102B-\u103E])|ကို(?![\u102B-\u103E])|၏|၌|အား)+"
)

_ORG_PLACE_RE = re.compile(
    rf"(?:{_MY_WORD_CHAR}){{2,32}}(?:{_ORG_PLACE_SUFFIXES})"
)


@dataclass(frozen=True, slots=True)
class ProtectedSpan:
    """A protected span inside the source text that selective translation must keep verbatim."""

    text: str
    start: int
    end: int
    category: SpanCategory


@dataclass(frozen=True, slots=True)
class SpanProtectConfig:
    """Ablation toggles controlling which span categories stay in original Burmese."""

    protect_quotes: bool = True
    protect_urls_ids: bool = True
    protect_dates_numbers: bool = True
    protect_entities: bool = True
    custom_terms: tuple[str, ...] = ()


def _trim_leading_particles(text: str, start: int, end: int) -> tuple[int, int]:
    """Trim grammatical particles accidentally attached to the front of a suffix-matched entity."""
    chunk = text[start:end]
    m = _LEADING_PARTICLE_RE.match(chunk)
    if m and m.end() < len(chunk):
        return start + m.end(), end
    return start, end


def detect_protected_spans(
    text: str,
    config: SpanProtectConfig | None = None,
) -> list[ProtectedSpan]:
    """Detect non-overlapping protected spans sorted by start offset."""
    if not text:
        return []
    cfg = config or SpanProtectConfig()
    candidates: list[ProtectedSpan] = []

    # 1. Explicit user-provided custom terms (exact literal match)
    for term in cfg.custom_terms:
        if not term:
            continue
        idx = 0
        while True:
            pos = text.find(term, idx)
            if pos == -1:
                break
            candidates.append(
                ProtectedSpan(text=term, start=pos, end=pos + len(term), category="custom")
            )
            idx = pos + len(term)

    # 2. Direct quotations
    if cfg.protect_quotes:
        for m in _QUOTE_RE.finditer(text):
            candidates.append(
                ProtectedSpan(text=m.group(), start=m.start(), end=m.end(), category="quote")
            )

    # 3. URLs, emails, reference IDs
    if cfg.protect_urls_ids:
        for m in _URL_OR_ID_RE.finditer(text):
            candidates.append(
                ProtectedSpan(text=m.group(), start=m.start(), end=m.end(), category="url_or_id")
            )

    # 4. Dates, currency amounts, numerical quantities
    if cfg.protect_dates_numbers:
        for m in _DATE_OR_NUM_RE.finditer(text):
            candidates.append(
                ProtectedSpan(
                    text=m.group(),
                    start=m.start(),
                    end=m.end(),
                    category="date_or_number",
                )
            )

    # 5. Burmese named entities (honorific names + org/place suffixes)
    if cfg.protect_entities:
        for m in _HONORIFIC_NAME_RE.finditer(text):
            candidates.append(
                ProtectedSpan(text=m.group(), start=m.start(), end=m.end(), category="entity")
            )
        for m in _ORG_PLACE_RE.finditer(text):
            s, e = _trim_leading_particles(text, m.start(), m.end())
            if e - s >= 3:
                candidates.append(
                    ProtectedSpan(text=text[s:e], start=s, end=e, category="entity")
                )

    if not candidates:
        return []

    # Resolve overlaps deterministically: higher priority, then longer span, then earlier start
    candidates.sort(
        key=lambda sp: (_CATEGORY_PRIORITY[sp.category], sp.end - sp.start, -sp.start),
        reverse=True,
    )

    selected: list[ProtectedSpan] = []
    for cand in candidates:
        overlaps = any(not (cand.end <= ex.start or cand.start >= ex.end) for ex in selected)
        if not overlaps:
            selected.append(cand)

    selected.sort(key=lambda sp: sp.start)
    return selected

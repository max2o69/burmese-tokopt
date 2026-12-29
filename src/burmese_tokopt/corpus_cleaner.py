"""Clean, deduplicated, decontaminated Burmese corpus builder for tokenizer training (v2)."""

from __future__ import annotations

import hashlib
import re
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass

from burmese_tokopt.normalize import (
    LosslessMode,
    NormalizeConfig,
    has_cousin_script_chars,
    normalize_text,
)

_MY_CORE_RE = re.compile(r"[\u1000-\u104F]")
# Shan/Karen/Mon/Extended Myanmar codepoints (excluding Pali/Sanskrit extensions U+1050..U+1059
# which appear legitimately inside Burmese literary, historical, and Wikipedia articles).
_COUSIN_SCRIPT_ONLY_RE = re.compile(r"[\u105A-\u109F\uAA60-\uAA7F\uA9E0-\uA9FF]")
# Unambiguous Zawgyi virama / visual-order patterns (never valid in Unicode or Shan/Mon):
_ZAWGYI_ORDER_RE = re.compile(
    r"\u1039(?![\u1000-\u1021\u103F\u1050-\u1055])"
    r"|(?:^|[^\u1000-\u1021\u103B-\u103F\u1050-\u1055])\u1031"
    r"|(?:^|[^\u1000-\u1021\u103F\u1050-\u1055])\u103C"
)
# Full Zawgyi/non-Burmese residue filter (adds U+1060..U+1097 Zawgyi ligatures/subjoined/kinzi)
_ZAWGYI_RESIDUAL_RE = re.compile(r"[\u1060-\u1097]|" + _ZAWGYI_ORDER_RE.pattern)


def contains_zawgyi_residue(text: str) -> bool:
    """Return True if ``text`` contains unmistakable Zawgyi/non-Burmese encoding residue."""
    return bool(_ZAWGYI_RESIDUAL_RE.search(text))
_WS_NORM_RE = re.compile(r"\s+")

# Common SEA gambling / spam keywords that pollute web crawls
_SPAM_KEYWORDS: tuple[str, ...] = (
    "slot",
    "casino",
    "shan koe mee",
    "ရှမ်းကိုးမီး",
    "ဘောလုံးပွဲလောင်း",
    "အွန်လိုင်းကာစီနို",
    "2d 3d",
    "၂ဒီ ၃ဒီ",
)


@dataclass(frozen=True, slots=True)
class CleanStats:
    """Audit statistics for Burmese corpus cleaning and decontamination."""

    seen_docs: int
    kept_docs: int
    dropped_short: int
    dropped_low_burmese_ratio: int
    dropped_cousin_script: int
    dropped_spam: int
    dropped_duplicate: int
    dropped_contaminated: int
    total_chars: int


def _fingerprint(text: str) -> str:
    norm = _WS_NORM_RE.sub(" ", text.strip())
    return hashlib.sha1(norm.encode("utf-8")).hexdigest()


def _extract_contamination_anchors(eval_texts: Iterable[str], anchor_len: int = 40) -> set[str]:
    """Build normalized substring anchors from held-out eval texts for decontamination."""
    anchors: set[str] = set()
    for text in eval_texts:
        nfc = _WS_NORM_RE.sub(" ", unicodedata.normalize("NFC", text).strip())
        if len(nfc) >= anchor_len:
            anchors.add(nfc[:anchor_len])
            if len(nfc) >= anchor_len * 2:
                mid = len(nfc) // 2
                anchors.add(nfc[mid : mid + anchor_len])
    return anchors


def clean_burmese_corpus(
    raw_docs: Iterable[str],
    *,
    eval_texts_to_exclude: Iterable[str] = (),
    min_chars: int = 40,
    min_burmese_ratio: float = 0.35,
    max_cousin_script_ratio: float = 0.05,
    max_docs: int | None = None,
    keep_burmese_digits: bool = True,
) -> tuple[list[str], CleanStats]:
    """Clean, Zawgyi-convert, deduplicate, and decontaminate a Burmese training corpus.

    Uses a ratio-based Shan/Mon/Karen cousin-script filter (``max_cousin_script_ratio``)
    *after* Zawgyi detection/conversion so legitimate Burmese Wikipedia & Pali articles
    containing occasional Pali letters or parenthetical ethnic terms are preserved while
    true Shan/Mon/Karen documents are still excluded.
    """
    norm_cfg = NormalizeConfig(
        mode=LosslessMode.CANONICAL,
        convert_zawgyi=True,
        zawgyi_threshold=0.95,
        guard_cousin_scripts=True,
        strip_invisible=True,
        fix_common_mark_order=True,
        normalize_digits=not keep_burmese_digits,
        collapse_spaces=True,
    )
    line_norm_cfg = NormalizeConfig(
        mode=LosslessMode.CANONICAL,
        convert_zawgyi=True,
        zawgyi_threshold=0.80,
        guard_cousin_scripts=True,
        strip_invisible=True,
        fix_common_mark_order=True,
        normalize_digits=not keep_burmese_digits,
        collapse_spaces=True,
    )
    anchors = _extract_contamination_anchors(eval_texts_to_exclude)
    seen_hashes: set[str] = set()

    kept: list[str] = []
    seen_docs = 0
    dropped_short = 0
    dropped_low_ratio = 0
    dropped_cousin = 0
    dropped_spam = 0
    dropped_dup = 0
    dropped_contam = 0
    total_chars = 0

    for doc in raw_docs:
        if max_docs is not None and len(kept) >= max_docs:
            break
        seen_docs += 1
        if not doc or len(doc.strip()) < min_chars:
            dropped_short += 1
            continue

        # Convert Zawgyi per-line/paragraph FIRST so mixed Unicode+Zawgyi web docs
        # (where doc-level ZawgyiDetector scores < 0.95) don't leak Zawgyi tokens like "လည္း".
        fixed_lines: list[str] = []
        for raw_line in doc.splitlines():
            stripped = raw_line.strip()
            if not stripped:
                continue
            line_res = normalize_text(stripped, line_norm_cfg)
            line_txt = unicodedata.normalize("NFC", line_res.text).strip()
            # If a short/mixed line still has an unmistakable Zawgyi signature (e.g. U+1039 before း/space),
            # force Zawgyi->Unicode conversion on that line via threshold=0.05 (protecting cousin scripts)!
            if _ZAWGYI_ORDER_RE.search(line_txt) or (
                _ZAWGYI_RESIDUAL_RE.search(line_txt) and not has_cousin_script_chars(stripped)
            ):
                forced = normalize_text(
                    stripped,
                    NormalizeConfig(
                        mode=LosslessMode.CANONICAL,
                        convert_zawgyi=True,
                        zawgyi_threshold=0.05,
                        guard_cousin_scripts=True,
                        strip_invisible=True,
                        fix_common_mark_order=True,
                        normalize_digits=not keep_burmese_digits,
                        collapse_spaces=True,
                    ),
                )
                line_txt = unicodedata.normalize("NFC", forced.text).strip()
            # Drop any line that STILL contains unconverted Zawgyi order residue
            if line_txt and not _ZAWGYI_ORDER_RE.search(line_txt):
                fixed_lines.append(line_txt)

        cleaned = "\n".join(fixed_lines).strip()
        if len(cleaned) < min_chars:
            dropped_short += 1
            continue
        # Final conservative pass on joined document
        norm_res = normalize_text(cleaned, norm_cfg)
        cleaned = unicodedata.normalize("NFC", norm_res.text).strip()
        if len(cleaned) < min_chars:
            dropped_short += 1
            continue

        # Ratio-based cousin-script check AFTER Zawgyi conversion:
        # True Shan/Mon/Karen docs have >15-40% cousin codepoints, whereas Burmese Wikipedia
        # articles with an occasional Shan/Mon gloss or Pali term stay well below 5%.
        my_core_count = len(_MY_CORE_RE.findall(cleaned))
        cousin_count = len(_COUSIN_SCRIPT_ONLY_RE.findall(cleaned))
        total_my_script = my_core_count + cousin_count
        if total_my_script > 0 and (cousin_count / total_my_script) > max_cousin_script_ratio:
            dropped_cousin += 1
            continue
        # Also catch residual unconverted high-confidence cousin-only strings
        if has_cousin_script_chars(cleaned) and total_my_script > 0 and (cousin_count / total_my_script) > max_cousin_script_ratio:
            dropped_cousin += 1
            continue

        # Now purge any remaining subtle Zawgyi residue (U+1060..U+1097 or visual-order marks)
        if _ZAWGYI_RESIDUAL_RE.search(cleaned):
            dropped_short += 1
            continue

        non_ws_len = len(_WS_NORM_RE.sub("", cleaned))
        if non_ws_len == 0 or (my_core_count / non_ws_len) < min_burmese_ratio:
            dropped_low_ratio += 1
            continue

        low = cleaned.lower()
        if any(kw in low for kw in _SPAM_KEYWORDS):
            dropped_spam += 1
            continue

        fp = _fingerprint(cleaned)
        if fp in seen_hashes:
            dropped_dup += 1
            continue

        # Decontaminate against held-out FLORES/Belebele eval passages
        if anchors:
            compact = _WS_NORM_RE.sub(" ", cleaned)
            if any(anc in compact for anc in anchors):
                dropped_contam += 1
                continue

        seen_hashes.add(fp)
        kept.append(cleaned)
        total_chars += len(cleaned)

    return kept, CleanStats(
        seen_docs=seen_docs,
        kept_docs=len(kept),
        dropped_short=dropped_short,
        dropped_low_burmese_ratio=dropped_low_ratio,
        dropped_cousin_script=dropped_cousin,
        dropped_spam=dropped_spam,
        dropped_duplicate=dropped_dup,
        dropped_contaminated=dropped_contam,
        total_chars=total_chars,
    )

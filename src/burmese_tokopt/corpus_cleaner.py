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
_NON_BURMESE_MY_RE = re.compile(r"[\u1050-\u109F\uAA60-\uAA7F\uA9E0-\uA9FF]")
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
    max_docs: int | None = None,
    keep_burmese_digits: bool = True,
) -> tuple[list[str], CleanStats]:
    """Clean, Zawgyi-convert, deduplicate, and decontaminate a Burmese training corpus.

    By default ``keep_burmese_digits=True`` so the tokenizer still sees authentic Myanmar
    documents while canonicalizing Zawgyi, ZWSP noise, and NFC mark ordering.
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

        # Skip Shan/Mon/Karen cousin-script docs before any Burmese processing
        if has_cousin_script_chars(doc):
            dropped_cousin += 1
            continue

        norm_res = normalize_text(doc, norm_cfg)
        cleaned = unicodedata.normalize("NFC", norm_res.text).strip()
        if len(cleaned) < min_chars:
            dropped_short += 1
            continue

        # Post-Zawgyi check: clean Unicode Burmese should not carry Shan/Mon/Karen codepoints
        if _NON_BURMESE_MY_RE.search(cleaned):
            dropped_cousin += 1
            continue

        non_ws_len = len(_WS_NORM_RE.sub("", cleaned))
        my_chars = len(_MY_CORE_RE.findall(cleaned))
        if non_ws_len == 0 or (my_chars / non_ws_len) < min_burmese_ratio:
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

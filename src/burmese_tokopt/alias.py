"""Exact-reversible repeated-span aliasing compressor aligned to Burmese syllable boundaries.

Finds repeated multi-syllable Burmese expressions (organizations, names, recurring phrases),
assigns collision-safe compact aliases, prepends a human/LLM-readable glossary header, and
accepts aliases ONLY when they strictly reduce the target tokenizer's total token count.

Guarantees:
1. Exact byte-level round-trip: ``decode_aliases(result.body, result.mapping) == original``
2. Strict non-expansion: ``result.compressed_tokens <= result.original_tokens``
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

from burmese_tokopt.sylbreak import SyllableSpan, segment_syllables
from burmese_tokopt.tokenizers import TokenizerBackend, get_tokenizer

_CANDIDATE_PREFIXES: tuple[str, ...] = ("@", "§", "#", "~", "⟪")


@dataclass(frozen=True, slots=True)
class AliasEntry:
    """Single alias mapping with measured per-span statistics."""

    alias: str
    original: str
    occurrences: int
    original_span_tokens: int
    alias_tokens: int


@dataclass(frozen=True, slots=True)
class AliasResult:
    """Result of exact-reversible repeated-span aliasing."""

    text: str
    header: str
    body: str
    mapping: dict[str, str]
    entries: tuple[AliasEntry, ...]
    tokenizer: str
    original_tokens: int
    compressed_tokens: int
    header_tokens: int
    applied: bool

    @property
    def tokens_saved(self) -> int:
        return self.original_tokens - self.compressed_tokens

    @property
    def savings_pct(self) -> float:
        if self.original_tokens <= 0:
            return 0.0
        return 100.0 * self.tokens_saved / self.original_tokens


def _choose_safe_prefix(text: str, backend: TokenizerBackend) -> str:
    """Pick the lowest-token alias prefix that cannot collide with existing text."""
    # Prefer prefixes that do not appear followed by a digit in the original text.
    candidates: list[tuple[int, str]] = []
    for prefix in _CANDIDATE_PREFIXES:
        if prefix not in text:
            cost = backend.count_tokens(f"{prefix}1")
            candidates.append((cost, prefix))
    if candidates:
        candidates.sort(key=lambda item: item[0])
        return candidates[0][1]

    # Fallback: construct a guaranteed-absent multi-char prefix
    prefix = "@@"
    while prefix in text:
        prefix += "@"
    return prefix


def _format_header(mapping: dict[str, str]) -> str:
    if not mapping:
        return ""
    pairs = "; ".join(f"{alias}={orig}" for alias, orig in mapping.items())
    return f"[Map: {pairs}]\n"


def _mine_candidate_spans(
    text: str,
    spans: list[SyllableSpan],
    min_burmese_syllables: int,
    max_spans: int,
    min_occurrences: int,
) -> list[tuple[str, int]]:
    """Mine repeated non-overlapping Burmese multi-syllable spans aligned to syllable edges."""
    positions_by_phrase: dict[str, list[tuple[int, int]]] = defaultdict(list)
    n_spans = len(spans)

    for i in range(n_spans):
        if spans[i].kind == "whitespace":
            continue

        burmese_count = 0
        limit = min(n_spans, i + max_spans)
        for j in range(i, limit):
            sp = spans[j]
            if sp.kind == "whitespace" and ("\n" in sp.text or "\r" in sp.text):
                break
            if sp.kind == "my_syllable":
                burmese_count += 1
            if sp.kind == "whitespace":
                continue
            if burmese_count < min_burmese_syllables:
                continue

            start = spans[i].start
            end = sp.end
            phrase = text[start:end]
            positions_by_phrase[phrase].append((start, end))

    # Count non-overlapping occurrences per candidate phrase
    ranked: list[tuple[str, int]] = []
    for phrase, occs in positions_by_phrase.items():
        if len(occs) < min_occurrences:
            continue
        non_overlap = 0
        last_end = -1
        for start, end in occs:
            if start >= last_end:
                non_overlap += 1
                last_end = end
        if non_overlap >= min_occurrences:
            ranked.append((phrase, non_overlap))

    return ranked


def compress_aliases(
    text: str,
    tokenizer: str | TokenizerBackend = "o200k_base",
    *,
    min_burmese_syllables: int = 2,
    max_spans: int = 12,
    min_occurrences: int = 2,
    max_aliases: int = 16,
) -> AliasResult:
    """Compress repeated multi-syllable Burmese spans with exact reversibility.

    Always satisfies ``compressed_tokens <= original_tokens`` under ``tokenizer``.
    """
    backend = get_tokenizer(tokenizer) if isinstance(tokenizer, str) else tokenizer
    original_tokens = backend.count_tokens(text)

    if not text or original_tokens == 0:
        return AliasResult(
            text=text,
            header="",
            body=text,
            mapping={},
            entries=(),
            tokenizer=backend.name,
            original_tokens=original_tokens,
            compressed_tokens=original_tokens,
            header_tokens=0,
            applied=False,
        )

    spans = segment_syllables(text)
    candidates = _mine_candidate_spans(
        text=text,
        spans=spans,
        min_burmese_syllables=min_burmese_syllables,
        max_spans=max_spans,
        min_occurrences=min_occurrences,
    )

    if not candidates:
        return AliasResult(
            text=text,
            header="",
            body=text,
            mapping={},
            entries=(),
            tokenizer=backend.name,
            original_tokens=original_tokens,
            compressed_tokens=original_tokens,
            header_tokens=0,
            applied=False,
        )

    prefix = _choose_safe_prefix(text, backend)
    sample_alias_tokens = backend.count_tokens(f"{prefix}1")

    # Estimate break-even savings: n * (t_orig - t_alias) - (t_orig + t_alias + 2)
    scored: list[tuple[int, int, str, int, int]] = []
    for phrase, occ in candidates:
        t_orig = backend.count_tokens(phrase)
        est_net = occ * (t_orig - sample_alias_tokens) - (t_orig + sample_alias_tokens + 2)
        if est_net > 0:
            scored.append((est_net, len(phrase), phrase, occ, t_orig))

    # Prefer highest estimated net token savings, breaking ties by longer span first
    scored.sort(key=lambda item: (item[0], item[1]), reverse=True)

    current_body = text
    current_mapping: dict[str, str] = {}
    current_entries: list[AliasEntry] = []
    current_full = text
    current_total_tokens = original_tokens
    next_idx = 1

    for _est_net, _char_len, phrase, _orig_occ, t_orig in scored:
        if len(current_mapping) >= max_aliases:
            break

        # Verify actual non-overlapping occurrence count remaining in current_body
        live_occ = current_body.count(phrase)
        if live_occ < min_occurrences:
            continue

        # Generate a guaranteed collision-free alias token
        alias = f"{prefix}{next_idx}"
        while alias in current_body or alias in current_mapping:
            next_idx += 1
            alias = f"{prefix}{next_idx}"

        trial_body = current_body.replace(phrase, alias)
        trial_mapping = dict(current_mapping)
        trial_mapping[alias] = phrase
        trial_header = _format_header(trial_mapping)
        trial_full = f"{trial_header}{trial_body}"
        trial_tokens = backend.count_tokens(trial_full)

        # Accept ONLY if exact total token count (including glossary header) strictly decreases
        # and exact round-trip reconstruction succeeds.
        if trial_tokens < current_total_tokens and decode_aliases(trial_body, trial_mapping) == text:
            alias_tok = backend.count_tokens(alias)
            current_body = trial_body
            current_mapping = trial_mapping
            current_full = trial_full
            current_total_tokens = trial_tokens
            current_entries.append(
                AliasEntry(
                    alias=alias,
                    original=phrase,
                    occurrences=live_occ,
                    original_span_tokens=t_orig,
                    alias_tokens=alias_tok,
                )
            )
            next_idx += 1

    applied = bool(current_mapping) and current_total_tokens < original_tokens
    if not applied:
        return AliasResult(
            text=text,
            header="",
            body=text,
            mapping={},
            entries=(),
            tokenizer=backend.name,
            original_tokens=original_tokens,
            compressed_tokens=original_tokens,
            header_tokens=0,
            applied=False,
        )

    final_header = _format_header(current_mapping)
    return AliasResult(
        text=current_full,
        header=final_header,
        body=current_body,
        mapping=current_mapping,
        entries=tuple(current_entries),
        tokenizer=backend.name,
        original_tokens=original_tokens,
        compressed_tokens=current_total_tokens,
        header_tokens=backend.count_tokens(final_header),
        applied=True,
    )


def decode_aliases(body: str, mapping: dict[str, str]) -> str:
    """Reconstruct exact original text from aliased body and mapping.

    Replaces aliases in reverse insertion order so nested/sequential replacements unwind cleanly.
    """
    if not mapping:
        return body
    reconstructed = body
    for alias, original in reversed(list(mapping.items())):
        reconstructed = reconstructed.replace(alias, original)
    return reconstructed

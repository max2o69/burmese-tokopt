"""Protected-span selective translation for Burmese prompt compression.

Translates surrounding Burmese prose to English using a pluggable local/Colab translator
while masking protected spans (names, places, dates, currency, quotes, custom terms) and
restoring their exact original Burmese strings—with automatic per-sentence fallback if the
MT model ever drops or corrupts a placeholder.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from burmese_tokopt.spans import ProtectedSpan, SpanProtectConfig, detect_protected_spans
from burmese_tokopt.tokenizers import TokenizerBackend, get_tokenizer
from burmese_tokopt.translators import TranslatorBackend

_MY_SENTENCE_SPLIT_RE = re.compile(r"(?<=။)\s*")
_HAS_BURMESE_RE = re.compile(r"[\u1000-\u103F\u104C-\u104F]")
# Clean Unicode Shan/Mon/Karen/Palaung/Extended Myanmar codepoints (never occur in standard
# Unicode Burmese, so Burmese-specific MT should leave such sentences untouched).
_NON_BURMESE_MYANMAR_SCRIPT_RE = re.compile(r"[\u1050-\u109F\uAA60-\uAA7F\uA9E0-\uA9FF]")


@dataclass(frozen=True, slots=True)
class SelectiveResult:
    """Output and diagnostics for protected-span selective translation."""

    text: str
    original: str
    translator: str
    tokenizer: str
    original_tokens: int
    compressed_tokens: int
    protected_spans: tuple[ProtectedSpan, ...]
    total_sentences: int
    translated_sentences: int
    fallback_sentences: int

    @property
    def tokens_saved(self) -> int:
        return self.original_tokens - self.compressed_tokens

    @property
    def savings_pct(self) -> float:
        if self.original_tokens <= 0:
            return 0.0
        return 100.0 * self.tokens_saved / self.original_tokens


def _split_line_into_sentences(line: str) -> list[str]:
    """Split a paragraph line into Myanmar sentences without losing text."""
    if not line.strip():
        return [line]
    parts = [p for p in _MY_SENTENCE_SPLIT_RE.split(line) if p]
    return parts or [line]


def _make_placeholder(index: int, existing_text: str) -> str:
    """Create a translation-resilient uppercase alphanumeric placeholder absent from text."""
    token = f"ZXQ{index}X"
    while token in existing_text or token.lower() in existing_text.lower():
        token = f"Z{token}"
    return token


def _mask_sentence(
    sentence: str,
    spans: list[ProtectedSpan],
) -> tuple[str, list[tuple[str, str]]]:
    """Replace protected spans in ``sentence`` with MT-resilient placeholders."""
    if not spans:
        return sentence, []

    pieces: list[str] = []
    placeholders: list[tuple[str, str]] = []
    cursor = 0

    for idx, sp in enumerate(spans):
        pieces.append(sentence[cursor : sp.start])
        ph = _make_placeholder(idx, sentence)
        # Pad with ASCII spaces so seq2seq tokenizers treat the placeholder cleanly
        left_pad = "" if (not pieces or pieces[-1].endswith((" ", "\t", '"', "(", "“"))) else " "
        next_ch = sentence[sp.end : sp.end + 1]
        right_pad = "" if (not next_ch or next_ch in (" ", "\t", "။", "၊", ".", ",", ")", '"')) else " "
        pieces.append(f"{left_pad}{ph}{right_pad}")
        placeholders.append((ph, sp.text))
        cursor = sp.end

    pieces.append(sentence[cursor:])
    return "".join(pieces), placeholders


def _restore_placeholders(
    translated: str,
    placeholders: list[tuple[str, str]],
) -> tuple[str, bool]:
    """Restore all placeholders case-insensitively; return (text, all_preserved)."""
    if not placeholders:
        return translated, True

    out = translated
    for ph, original_span in placeholders:
        pattern = re.compile(re.escape(ph), re.IGNORECASE)
        if not pattern.search(out):
            return translated, False
        out = pattern.sub(lambda _m, orig=original_span: orig, out, count=1)

    return out, True


def selective_translate(
    text: str,
    translator: TranslatorBackend,
    *,
    protect_config: SpanProtectConfig | None = None,
    tokenizer: str | TokenizerBackend = "o200k_base",
    keep_untranslated_non_burmese: bool = True,
) -> SelectiveResult:
    """Translate Burmese prose to English while preserving protected Burmese spans verbatim."""
    backend = get_tokenizer(tokenizer) if isinstance(tokenizer, str) else tokenizer
    orig_tokens = backend.count_tokens(text)

    if not text:
        return SelectiveResult(
            text="",
            original="",
            translator=translator.name,
            tokenizer=backend.name,
            original_tokens=0,
            compressed_tokens=0,
            protected_spans=(),
            total_sentences=0,
            translated_sentences=0,
            fallback_sentences=0,
        )

    cfg = protect_config or SpanProtectConfig()
    lines = text.splitlines(keepends=True)

    # Collect per-line sentences, their protected spans, and masked payloads for batch MT
    sentence_records: list[
        tuple[int, str, str, list[tuple[str, str]], bool]
    ] = []  # (line_idx, raw_sent, masked_sent, placeholders, needs_mt)
    all_protected: list[ProtectedSpan] = []
    mt_inputs: list[str] = []
    mt_indices: list[int] = []

    line_endings: list[str] = []
    char_offset = 0

    for line_idx, raw_line in enumerate(lines):
        ending = ""
        if raw_line.endswith("\r\n"):
            body, ending = raw_line[:-2], "\r\n"
        elif raw_line.endswith(("\n", "\r")):
            body, ending = raw_line[:-1], raw_line[-1]
        else:
            body = raw_line
        line_endings.append(ending)

        sentences = _split_line_into_sentences(body)
        sent_cursor = 0
        for sent in sentences:
            if not sent.strip():
                sentence_records.append((line_idx, sent, sent, [], False))
                sent_cursor += len(sent)
                continue

            spans = detect_protected_spans(sent, cfg)
            # Record global offsets for auditability
            local_pos = body.find(sent, sent_cursor)
            base_pos = char_offset + (local_pos if local_pos != -1 else sent_cursor)
            for sp in spans:
                all_protected.append(
                    ProtectedSpan(
                        text=sp.text,
                        start=base_pos + sp.start,
                        end=base_pos + sp.end,
                        category=sp.category,
                    )
                )

            masked, placeholders = _mask_sentence(sent, spans)
            # Only invoke Burmese->English MT if untranslated Burmese prose remains AND
            # the sentence does not contain non-Burmese Myanmar-script languages (Shan/Mon/Karen).
            residual = masked
            for ph, _orig in placeholders:
                residual = residual.replace(ph, "")
            is_cousin_script = bool(_NON_BURMESE_MYANMAR_SCRIPT_RE.search(sent))
            needs_mt = (not is_cousin_script) and (
                bool(_HAS_BURMESE_RE.search(residual))
                or (not keep_untranslated_non_burmese and bool(sent.strip()))
            )

            rec_idx = len(sentence_records)
            sentence_records.append((line_idx, sent, masked, placeholders, needs_mt))
            if needs_mt:
                mt_inputs.append(masked)
                mt_indices.append(rec_idx)

            sent_cursor = (local_pos + len(sent)) if local_pos != -1 else (sent_cursor + len(sent))

        char_offset += len(raw_line)

    # Batch translate all Burmese sentences in one call
    mt_outputs = translator.translate_batch(mt_inputs, src_lang="my", tgt_lang="en")
    translated_map = dict(zip(mt_indices, mt_outputs, strict=True))

    # Reassemble lines with strict placeholder-integrity fallback
    rebuilt_by_line: list[list[str]] = [[] for _ in lines]
    translated_count = 0
    fallback_count = 0

    for rec_idx, (line_idx, raw_sent, _masked, placeholders, needs_mt) in enumerate(sentence_records):
        if not needs_mt:
            rebuilt_by_line[line_idx].append(raw_sent)
            continue

        mt_text = translated_map.get(rec_idx, "").strip()
        if not mt_text:
            rebuilt_by_line[line_idx].append(raw_sent)
            fallback_count += 1
            continue

        restored, ok = _restore_placeholders(mt_text, placeholders)
        if ok:
            rebuilt_by_line[line_idx].append(restored)
            translated_count += 1
        else:
            # Never silently drop a protected name/date/quote: fall back to original sentence
            rebuilt_by_line[line_idx].append(raw_sent)
            fallback_count += 1

    final_lines = [
        " ".join(parts) + line_endings[i] if parts else line_endings[i]
        for i, parts in enumerate(rebuilt_by_line)
    ]
    final_text = "".join(final_lines)
    comp_tokens = backend.count_tokens(final_text)

    return SelectiveResult(
        text=final_text,
        original=text,
        translator=translator.name,
        tokenizer=backend.name,
        original_tokens=orig_tokens,
        compressed_tokens=comp_tokens,
        protected_spans=tuple(all_protected),
        total_sentences=sum(1 for r in sentence_records if r[1].strip()),
        translated_sentences=translated_count,
        fallback_sentences=fallback_count,
    )

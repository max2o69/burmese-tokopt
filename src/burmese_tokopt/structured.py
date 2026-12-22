"""Output-side token compression via indexed Burmese spans and local reconstruction.

On commercial LLM APIs, output tokens cost 3x-5x more than input tokens, and generating
Burmese strings costs 3x-10x more tokens than ASCII. For extraction, QA, classification,
and structured workflows, this module indexes sensitive Burmese spans (``E1``, ``E2``, ...)
so the LLM can emit tiny JSON IDs while exact Myanmar Unicode strings are restored locally.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from burmese_tokopt.spans import ProtectedSpan, SpanProtectConfig, detect_protected_spans
from burmese_tokopt.tokenizers import TokenizerBackend, get_tokenizer

_ID_TOKEN_RE = re.compile(r"\bE\d+\b")
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class IndexedSpan:
    """Single indexed Burmese span exposed to the LLM for compact output referencing."""

    span_id: str
    text: str
    category: str


@dataclass(frozen=True, slots=True)
class StructuredPrompt:
    """Indexed prompt context and reverse lookup map for local Burmese reconstruction."""

    prompt_text: str
    span_table_text: str
    spans: tuple[IndexedSpan, ...]
    id_to_text: dict[str, str]
    text_to_id: dict[str, str]


@dataclass(frozen=True, slots=True)
class OutputSavingsReport:
    """Comparison of compact ID-based JSON output vs. reconstructed Burmese JSON output."""

    tokenizer: str
    compact_json: str
    reconstructed_json: str
    compact_output_tokens: int
    burmese_output_tokens: int
    tokens_saved: int
    savings_pct: float
    ids_resolved: int


def build_span_index(
    text: str,
    *,
    protect_config: SpanProtectConfig | None = None,
    extra_spans: tuple[str, ...] = (),
) -> tuple[IndexedSpan, ...]:
    """Build a deduplicated, order-preserving ``E1..En`` index of protected Burmese spans."""
    detected: list[ProtectedSpan] = detect_protected_spans(text, protect_config)
    seen: set[str] = set()
    indexed: list[IndexedSpan] = []

    for sp in detected:
        if sp.text in seen:
            continue
        seen.add(sp.text)
        indexed.append(
            IndexedSpan(span_id=f"E{len(indexed) + 1}", text=sp.text, category=sp.category)
        )

    for raw in extra_spans:
        if raw and raw not in seen:
            seen.add(raw)
            indexed.append(
                IndexedSpan(span_id=f"E{len(indexed) + 1}", text=raw, category="custom")
            )

    return tuple(indexed)


def build_indexed_prompt(
    text: str,
    fields: list[str] | tuple[str, ...],
    *,
    protect_config: SpanProtectConfig | None = None,
    extra_spans: tuple[str, ...] = (),
) -> StructuredPrompt:
    """Construct a compact extraction prompt instructing the LLM to emit ``E1..En`` IDs."""
    spans = build_span_index(text, protect_config=protect_config, extra_spans=extra_spans)
    id_to_text = {sp.span_id: sp.text for sp in spans}
    text_to_id = {sp.text: sp.span_id for sp in spans}

    table_lines = [f"{sp.span_id}={sp.text}" for sp in spans]
    span_table = "[Entities: " + "; ".join(table_lines) + "]" if table_lines else "[Entities: none]"
    field_list = ", ".join(f'"{f}"' for f in fields)

    prompt = (
        f"{span_table}\n"
        f"Context:\n{text}\n\n"
        f"Return valid JSON with keys [{field_list}]. "
        "Whenever a value matches an item in [Entities], output ONLY its ID (e.g. \"E1\") "
        "instead of repeating the Burmese text."
    )
    return StructuredPrompt(
        prompt_text=prompt,
        span_table_text=span_table,
        spans=spans,
        id_to_text=id_to_text,
        text_to_id=text_to_id,
    )


def _extract_json_payload(raw_output: str) -> Any:
    """Parse JSON from raw LLM output (handling optional markdown code fences)."""
    cleaned = raw_output.strip()
    fence = _JSON_FENCE_RE.search(cleaned)
    if fence:
        cleaned = fence.group(1).strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        # Try extracting first top-level JSON object or array
        start_obj = cleaned.find("{")
        end_obj = cleaned.rfind("}")
        if start_obj != -1 and end_obj > start_obj:
            return json.loads(cleaned[start_obj : end_obj + 1])
        raise


def _resolve_value(value: Any, id_to_text: dict[str, str], counter: list[int]) -> Any:
    if isinstance(value, str):
        stripped = value.strip()
        if stripped in id_to_text:
            counter[0] += 1
            return id_to_text[stripped]

        def _repl(match: re.Match[str]) -> str:
            key = match.group(0)
            if key in id_to_text:
                counter[0] += 1
                return id_to_text[key]
            return key

        return _ID_TOKEN_RE.sub(_repl, value)
    if isinstance(value, list):
        return [_resolve_value(item, id_to_text, counter) for item in value]
    if isinstance(value, dict):
        return {k: _resolve_value(v, id_to_text, counter) for k, v in value.items()}
    return value


def reconstruct_structured_output(
    payload: str | dict[str, Any] | list[Any],
    id_to_text: dict[str, str],
) -> tuple[Any, int]:
    """Replace ``E1..En`` IDs in a structured response with exact original Burmese strings."""
    parsed = _extract_json_payload(payload) if isinstance(payload, str) else payload
    counter = [0]
    reconstructed = _resolve_value(parsed, id_to_text, counter)
    return reconstructed, counter[0]


def measure_output_savings(
    compact_payload: str | dict[str, Any] | list[Any],
    id_to_text: dict[str, str],
    *,
    tokenizer: str | TokenizerBackend = "o200k_base",
) -> OutputSavingsReport:
    """Measure output token reduction from emitting span IDs vs. raw Burmese JSON."""
    backend = get_tokenizer(tokenizer) if isinstance(tokenizer, str) else tokenizer
    parsed_compact = (
        _extract_json_payload(compact_payload)
        if isinstance(compact_payload, str)
        else compact_payload
    )
    compact_json = json.dumps(parsed_compact, ensure_ascii=False, separators=(",", ":"))
    reconstructed_obj, resolved = reconstruct_structured_output(parsed_compact, id_to_text)
    reconstructed_json = json.dumps(reconstructed_obj, ensure_ascii=False, separators=(",", ":"))

    compact_tok = backend.count_tokens(compact_json)
    burmese_tok = backend.count_tokens(reconstructed_json)
    saved = burmese_tok - compact_tok
    pct = (100.0 * saved / burmese_tok) if burmese_tok > 0 else 0.0

    return OutputSavingsReport(
        tokenizer=backend.name,
        compact_json=compact_json,
        reconstructed_json=reconstructed_json,
        compact_output_tokens=compact_tok,
        burmese_output_tokens=burmese_tok,
        tokens_saved=saved,
        savings_pct=pct,
        ids_resolved=resolved,
    )

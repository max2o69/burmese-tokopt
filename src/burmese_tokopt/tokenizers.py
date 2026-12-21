"""Unified tokenizer backends and cross-frontier Burmese token inspection."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Protocol

import tiktoken

from burmese_tokopt.sylbreak import count_burmese_syllables

DEFAULT_TIKTOKEN_MODELS: tuple[str, ...] = ("o200k_base", "cl100k_base")

# Friendly shorthand aliases for common open/frontier tokenizers
TOKENIZER_ALIASES: dict[str, str] = {
    "o200k": "o200k_base",
    "gpt-4o": "o200k_base",
    "gpt-5": "o200k_base",
    "cl100k": "cl100k_base",
    "gpt-4": "cl100k_base",
    "qwen3": "Qwen/Qwen3-4B-Base",
    "m2m100": "facebook/m2m100_418M",
    "nllb": "facebook/nllb-200-distilled-600M",
}


class TokenizerBackend(Protocol):
    """Minimal protocol shared by local offline and future API-backed token counters."""

    @property
    def name(self) -> str: ...

    def count_tokens(self, text: str) -> int: ...

    def encode(self, text: str) -> list[int]: ...


class TiktokenBackend:
    """Exact local OpenAI BPE tokenizer backed by ``tiktoken``."""

    def __init__(self, encoding_name: str) -> None:
        self._name = encoding_name
        self._enc = tiktoken.get_encoding(encoding_name)

    @property
    def name(self) -> str:
        return self._name

    def encode(self, text: str) -> list[int]:
        return self._enc.encode(text, disallowed_special=())

    def count_tokens(self, text: str) -> int:
        if not text:
            return 0
        return len(self.encode(text))


class HuggingFaceTokenizerBackend:
    """Local Hugging Face tokenizer wrapper (requires ``burmese-tokopt[hf]``)."""

    def __init__(self, model_id: str) -> None:
        try:
            from transformers import AutoTokenizer
        except ImportError as exc:
            raise RuntimeError(
                f"Loading Hugging Face tokenizer '{model_id}' requires optional dependencies. "
                "Install with: uv sync --extra hf"
            ) from exc

        self._name = model_id
        self._tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=False)

    @property
    def name(self) -> str:
        return self._name

    def encode(self, text: str) -> list[int]:
        return list(self._tok.encode(text, add_special_tokens=False))

    def count_tokens(self, text: str) -> int:
        if not text:
            return 0
        return len(self.encode(text))


@lru_cache(maxsize=16)
def get_tokenizer(name: str) -> TokenizerBackend:
    """Resolve and cache a tokenizer backend by encoding name, shorthand alias, or HF repo ID."""
    resolved = TOKENIZER_ALIASES.get(name.lower(), name)
    if resolved in ("o200k_base", "cl100k_base", "p50k_base", "r50k_base", "o200k_harmony"):
        return TiktokenBackend(resolved)
    return HuggingFaceTokenizerBackend(resolved)


@dataclass(frozen=True, slots=True)
class TokenStats:
    """Tokenization metrics for a text under a single tokenizer backend."""

    tokenizer: str
    tokens: int
    chars: int
    utf8_bytes: int
    burmese_syllables: int
    tokens_per_syllable: float | None
    bytes_per_token: float | None
    tokens_per_char: float | None
    english_tokens: int | None = None
    burmese_to_english_ratio: float | None = None


def inspect_text(
    text: str,
    tokenizers: tuple[str, ...] | list[str] = DEFAULT_TIKTOKEN_MODELS,
    parallel_english: str | None = None,
) -> list[TokenStats]:
    """Compute tokenization metrics across one or more tokenizers."""
    chars = len(text)
    utf8_bytes = len(text.encode("utf-8"))
    my_syllables = count_burmese_syllables(text)

    results: list[TokenStats] = []
    for tok_name in tokenizers:
        backend = get_tokenizer(tok_name)
        tok_count = backend.count_tokens(text)
        en_count = backend.count_tokens(parallel_english) if parallel_english is not None else None
        ratio = (tok_count / en_count) if (en_count and en_count > 0) else None

        results.append(
            TokenStats(
                tokenizer=backend.name,
                tokens=tok_count,
                chars=chars,
                utf8_bytes=utf8_bytes,
                burmese_syllables=my_syllables,
                tokens_per_syllable=(tok_count / my_syllables) if my_syllables > 0 else None,
                bytes_per_token=(utf8_bytes / tok_count) if tok_count > 0 else None,
                tokens_per_char=(tok_count / chars) if chars > 0 else None,
                english_tokens=en_count,
                burmese_to_english_ratio=ratio,
            )
        )
    return results

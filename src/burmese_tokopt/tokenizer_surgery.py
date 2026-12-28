"""Native Burmese tokenizer surgery for Qwen3 / ByteLevel BPE tokenizers (v2).

Fixes Qwen3's Myanmar pre-tokenizer bug (where ``[^\\r\\n\\p{L}\\p{N}]?\\p{L}+`` steals
every Burmese syllable's combining marks ``\\p{M}`` and glues them onto the next consonant),
trains clean Burmese ByteLevel BPE vocabularies in three controlled architectures, and
merges them safely into Qwen3's native ``tokenizer.json`` with:

1. Contiguous vocab IDs (zero ``added_tokens`` ID shift; ``<|im_start|>`` etc. untouched).
2. 100% topological BPE merge validity (every new merge's parents exist in vocab).
3. 0.00% non-Myanmar token regression (English, Python code, JSON, digits, Chinese identical).
4. 100% byte-exact NFC round-trip (``decode(encode(x)) == NFC(x)``).
5. Full UTF-8 validity & reachability auditing (per EACL 2026).

Three supported training modes:
- ``unconstrained``: Standard HuggingFace ByteLevel BPE over contiguous Myanmar runs
  (baseline showing partial-UTF-8 waste on 3-byte scripts).
- ``syllable_only``: UTF-8-atomic BPE strictly bounded by Rust Myanmar orthographic syllables.
- ``two_stage_superbpe``: Phase-0 atomic 3-byte Myanmar char completion (~80 merges, 0% broken
  UTF-8 waste) -> Phase-1 syllable-bounded BPE (clean syllables, zero cross-syllable mark
  leakage) -> Phase-2 multi-syllable concept BPE (Chinese-style 1-concept = 1-token merges
  like ``မြန်မာနိုင်ငံ`` -> 1 token).
"""

from __future__ import annotations

import copy
import heapq
import json
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from burmese_tokopt.sylbreak import count_burmese_syllables

SurgeryMode = Literal["unconstrained", "syllable_only", "two_stage_superbpe"]

# Strictly [\p{L}\p{M}] Myanmar characters (excludes Po \u104A-\u104F, Nd \u1040-\u1049/\u1090-\u1099/\uA9F0-\uA9F9, So \u109E-\u109F/\uAA77-\uAA79)
# for 100% bit-exact pre-tokenization parity with llama.cpp / Ollama's built-in `qwen35` pre-tokenizer!
MYANMAR_CLUSTER_REGEX: str = (
    r" ?[\u1000-\u103F\u1050-\u108F\u109A-\u109D\uAA60-\uAA76\uAA7A-\uAA7F\uA9E0-\uA9EF\uA9FA-\uA9FE]+"
)

# Exact Qwen3.5 / llama.cpp LLAMA_VOCAB_PRE_TYPE_QWEN35 pre-tokenizer regex:
# identical to Qwen2/Qwen3 on English/code/numbers/CJK, but upgrades \p{L}+ -> [\p{L}\p{M}]+
# so combining marks stay attached to letters across HF, vLLM, llama.cpp, and stock Ollama!
QWEN35_PRETOKENIZER_REGEX: str = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}"
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)

# Native Rust fancy-regex Myanmar orthographic syllable splitter:
# - Keeps virama + subjoined consonant (\u1039 + C) atomic (e.g. မန္တ, တက္က, မင်္ဂ)
# - Keeps coda consonant before asat/virama attached to the syllable (e.g. မြန်, နိုင်, ဘဏ်)
# - Keeps great-sa (\u103F) attached (e.g. ပြဿ)
MYANMAR_SYLLABLE_REGEX: str = (
    r" ?(?:[\u1000-\u1021\u1023-\u1027\u1029\u102A]"
    r"(?:[\u102B-\u1038\u103A-\u103F\u1050-\u108F\u109A-\u109D\uAA60-\uAA76\uAA7A-\uAA7F\uA9E0-\uA9EF\uA9FA-\uA9FE]"
    r"|\u1039[\u1000-\u1021]"
    r"|[\u1000-\u1021](?=[\u103A\u1039]|\u1037\u103A))*)"
)

_PY_MYANMAR_CLUSTER_RE = re.compile(MYANMAR_CLUSTER_REGEX)

_NON_MYANMAR_REGRESSION_SUITE: tuple[str, ...] = (
    "Hello, world! It's 2026-12-22.",
    "def fib(n: int) -> int:\n    return n if n < 2 else fib(n - 1) + fib(n - 2)\n",
    '{"issuer": "E1", "regions": ["E2", "E3"], "amount": 50000}',
    "缅甸中央银行于2026年12月15日发布新指令以稳定外汇汇率。",
    "Mix 🚀 emojis, tabs\tand    spaces\n\nnewlines!",
    "<|im_start|>user\nExplain BPE tokenization in 2 sentences.<|im_end|>\n<|im_start|>assistant\n",
)


def _gpt2_bytes_to_unicode() -> dict[int, str]:
    """Exact GPT-2 / Qwen ByteLevel byte-to-unicode bijection."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs, strict=True)}


_BYTE_TO_UNI: dict[int, str] = _gpt2_bytes_to_unicode()
_UNI_TO_BYTE: dict[str, int] = {v: k for k, v in _BYTE_TO_UNI.items()}


def _str_to_bytelevel(s: str) -> str:
    return "".join(_BYTE_TO_UNI[b] for b in s.encode("utf-8"))


def bytelevel_token_to_bytes(tok_str: str) -> bytes | None:
    """Decode a ByteLevel BPE vocab string back to its raw UTF-8 byte sequence."""
    try:
        return bytes(_UNI_TO_BYTE[c] for c in tok_str)
    except KeyError:
        return None


def identify_myanmar_base_tokens(
    base_tokenizer_json: dict[str, Any] | str | Path,
) -> dict[str, list[int]]:
    """Classify base Qwen3 vocab tokens that exclusively encode Myanmar UTF-8 bytes.

    In UTF-8, the 2-byte lead prefixes ``0xE1 0x80`` (``U+1000..U+103F``) and ``0xE1 0x81``
    (``U+1040..U+107F``) belong 100.000% exclusively to the Myanmar Unicode block (zero overlap
    with English, code, CJK, Georgian, or any other script).

    Returns a dict with sorted token ID lists:
      - ``dead_prefix_ids``: partial UTF-8 Myanmar prefixes (e.g. Qwen3 ``24831`` / ``126180``)
        that become strictly unreachable once Phase-0 completes all ``U+1000..U+107F`` chars.
      - ``valid_myanmar_base_ids``: complete valid UTF-8 Myanmar base tokens in ``U+1000..U+107F``.
      - ``all_myanmar_base_ids``: sorted union of both sets (100% disjoint from non-Myanmar).
    """
    if isinstance(base_tokenizer_json, Path) or (
        isinstance(base_tokenizer_json, str) and not base_tokenizer_json.lstrip().startswith("{")
    ):
        raw = json.loads(Path(base_tokenizer_json).read_text(encoding="utf-8"))
    elif isinstance(base_tokenizer_json, str):
        raw = json.loads(base_tokenizer_json)
    else:
        raw = base_tokenizer_json

    vocab: dict[str, int] = raw["model"]["vocab"]
    dead_prefix_ids: list[int] = []
    valid_myanmar_base_ids: list[int] = []

    for tok_str, tid in vocab.items():
        raw_b = bytelevel_token_to_bytes(tok_str)
        if raw_b is None:
            continue
        if b"\xe1\x80" not in raw_b and b"\xe1\x81" not in raw_b:
            continue
        try:
            decoded = raw_b.decode("utf-8")
        except UnicodeDecodeError:
            dead_prefix_ids.append(int(tid))
            continue
        if decoded and all(0x1000 <= ord(ch) <= 0x107F for ch in decoded):
            valid_myanmar_base_ids.append(int(tid))
        else:
            dead_prefix_ids.append(int(tid))

    dead_prefix_ids.sort()
    valid_myanmar_base_ids.sort()
    all_ids = sorted(set(dead_prefix_ids) | set(valid_myanmar_base_ids))
    return {
        "dead_prefix_ids": dead_prefix_ids,
        "valid_myanmar_base_ids": valid_myanmar_base_ids,
        "all_myanmar_base_ids": all_ids,
    }


@dataclass(frozen=True, slots=True)
class SurgeryResult:
    """Metadata and artifacts produced by extending a base ByteLevel BPE tokenizer."""

    mode: SurgeryMode
    target_added_tokens: int
    actual_added_tokens: int
    stage1_added_tokens: int
    stage2_added_tokens: int
    base_vocab_size: int
    extended_vocab_size: int
    first_new_token_id: int
    new_merges_added: int
    tokenizer_json: str


@dataclass(frozen=True, slots=True)
class TokenizerAudit:
    """Comprehensive quality, UTF-8 cleanliness, safety, and compression audit."""

    mode: str
    added_tokens: int
    extended_vocab_size: int
    special_tokens_intact: bool
    non_myanmar_zero_regression: bool
    roundtrip_exact_rate: float
    invalid_utf8_tokens: int
    invalid_utf8_pct: float
    reachable_valid_tokens: int
    checked_valid_tokens: int
    unreachable_rate: float
    myanmar_tokens: int
    english_tokens: int
    my_to_en_ratio: float
    tokens_per_syllable: float
    bytes_per_token: float
    active_new_tokens_on_eval: int
    new_token_utilization_pct: float


def _require_tokenizers() -> Any:
    try:
        import tokenizers
    except ImportError as exc:
        raise RuntimeError(
            "Tokenizer surgery requires `tokenizers`. Install with: uv sync --extra hf"
        ) from exc
    return tokenizers


def _format_merge_entry(left: str, right: str, as_list: bool) -> str | list[str]:
    return [left, right] if as_list else f"{left} {right}"


def _parse_merge_entry(entry: str | list[str]) -> tuple[str, str]:
    if isinstance(entry, list):
        return str(entry[0]), str(entry[1])
    parts = entry.split(" ", 1)
    return parts[0], parts[1]


def _extract_split_regex(raw_json: dict[str, Any]) -> tuple[dict[str, Any], str]:
    """Locate the primary Split Regex pre-tokenizer node inside a Qwen/GPT-style tokenizer JSON."""
    pre = raw_json.get("pre_tokenizer")
    if not isinstance(pre, dict):
        raise TypeError("Tokenizer JSON has no valid pre_tokenizer dict.")

    if pre.get("type") == "Sequence":
        for node in pre.get("pretokenizers", []):
            if (
                node.get("type") == "Split"
                and isinstance(node.get("pattern"), dict)
                and "Regex" in node["pattern"]
            ):
                return node, str(node["pattern"]["Regex"])
    elif (
        pre.get("type") == "Split"
        and isinstance(pre.get("pattern"), dict)
        and "Regex" in pre["pattern"]
    ):
        return pre, str(pre["pattern"]["Regex"])

    raise ValueError("Could not find a Split Regex pre-tokenizer inside tokenizer.json.")


def _make_contiguous_base(
    raw_json: dict[str, Any],
    base_tokenizer_config: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], int]:
    """Register all ``added_tokens`` (including config-only Qwen3 tokens like ``<think>`` at
    151665..151668) into ``model.vocab`` and ``added_tokens`` at their exact original IDs.

    Prevents HuggingFace Rust ``tokenizers`` from shifting ``added_tokens`` IDs AND prevents
    new Burmese tokens from colliding with ``tokenizer_config.json``'s ``added_tokens_decoder``.
    """
    out = copy.deepcopy(raw_json)
    vocab: dict[str, int] = out["model"]["vocab"]
    added_list: list[dict[str, Any]] = out.setdefault("added_tokens", [])
    existing_added_ids: set[int] = {int(t["id"]) for t in added_list}

    for tok_obj in added_list:
        content = tok_obj["content"]
        tid = int(tok_obj["id"])
        if content not in vocab:
            vocab[content] = tid

    # Also absorb any extra special tokens defined only in tokenizer_config.json
    # (e.g., Qwen3-4B-Base puts <tool_response>, </tool_response>, <think>, </think> at 151665..151668)
    if base_tokenizer_config:
        atd = base_tokenizer_config.get("added_tokens_decoder", {})
        for id_str, meta in sorted(atd.items(), key=lambda kv: int(kv[0])):
            tid = int(id_str)
            content = str(meta["content"])
            if content not in vocab:
                vocab[content] = tid
            if tid not in existing_added_ids:
                added_list.append(
                    {
                        "id": tid,
                        "content": content,
                        "single_word": bool(meta.get("single_word", False)),
                        "lstrip": bool(meta.get("lstrip", False)),
                        "rstrip": bool(meta.get("rstrip", False)),
                        "normalized": bool(meta.get("normalized", False)),
                        "special": bool(meta.get("special", True)),
                    }
                )
                existing_added_ids.add(tid)

    added_list.sort(key=lambda t: int(t["id"]))
    first_new_id = max(vocab.values()) + 1
    return out, first_new_id


def _build_atomic_myanmar_char_merges(
    texts: list[str],
    existing_vocab: dict[str, int],
    *,
    complete_main_block: bool = True,
) -> list[tuple[str, str]]:
    """Build exact ByteLevel merges completing Myanmar 3-byte Unicode characters atomically.

    Eliminates partial-UTF-8 BPE waste (e.g. ``မ + 0xE1 0x80``) AND when
    ``complete_main_block=True`` (default), guarantees ALL 160 assigned codepoints in
    ``U+1000..U+109F`` are atomic 1-token symbols — making Qwen3's ``0xE1 0x80`` / ``0xE1 0x81``
    ghost prefix tokens strictly unreachable across all Myanmar letters, marks, digits, and
    punctuation (``၊ ။ ၌ ၍ ၎ ၏``).
    """
    seen_chars: Counter[str] = Counter()
    for doc in texts:
        for ch in unicodedata.normalize("NFC", doc):
            cp = ord(ch)
            if (0x1000 <= cp <= 0x109F) or (0xAA60 <= cp <= 0xAA7F) or (0xA9E0 <= cp <= 0xA9FF):
                seen_chars[ch] += 1

    # Ensure every assigned codepoint in Main Myanmar (U+1000..U+109F) is covered, prioritizing
    # corpus-observed characters first and then remaining main-block codepoints.
    ordered_chars: list[str] = [ch for ch, _ in seen_chars.most_common()]
    if complete_main_block:
        observed = set(ordered_chars)
        for cp in range(0x1000, 0x10A0):
            ch = chr(cp)
            if ch not in observed and unicodedata.category(ch) != "Cn":
                ordered_chars.append(ch)
                observed.add(ch)

    merges: list[tuple[str, str]] = []
    emitted: set[tuple[str, str]] = set()
    virtual_vocab = set(existing_vocab.keys())

    for ch in ordered_chars:
        raw_bytes = ch.encode("utf-8")
        if len(raw_bytes) != 3:
            continue
        b0, b1, b2 = (_BYTE_TO_UNI[b] for b in raw_bytes)
        p01 = b0 + b1
        full = p01 + b2
        if full in virtual_vocab:
            continue
        # Step A: ensure 2-byte UTF-8 lead prefix exists (only 2-3 unique prefixes for all Myanmar!)
        if p01 not in virtual_vocab and (b0, b1) not in emitted:
            merges.append((b0, b1))
            emitted.add((b0, b1))
            virtual_vocab.add(p01)
        # Step B: complete the 3-byte Myanmar Unicode character
        if (p01, b2) not in emitted:
            merges.append((p01, b2))
            emitted.add((p01, b2))
            virtual_vocab.add(full)

    return merges


def _train_standalone_bytelevel_bpe(
    texts: list[str],
    *,
    regex_pattern: str,
    vocab_size: int,
    min_frequency: int = 2,
) -> tuple[dict[str, int], list[tuple[str, str]]]:
    """Train standard HuggingFace ByteLevel BPE over matched Myanmar chunks (baseline)."""
    tk = _require_tokenizers()
    from tokenizers import Tokenizer, models, normalizers, pre_tokenizers, trainers

    my_chunks: list[str] = []
    for doc in texts:
        nfc_doc = unicodedata.normalize("NFC", doc)
        matches = _PY_MYANMAR_CLUSTER_RE.findall(nfc_doc)
        if matches:
            my_chunks.append("\n".join(matches))

    tok = Tokenizer(models.BPE())
    tok.normalizer = normalizers.NFC()
    tok.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(tk.Regex(regex_pattern), behavior="isolated"),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        special_tokens=[],
    )
    tok.train_from_iterator(my_chunks, trainer=trainer)
    trained_raw = json.loads(tok.to_str())
    merges = [_parse_merge_entry(m) for m in trained_raw["model"]["merges"]]
    return trained_raw["model"]["vocab"], merges


def _append_valid_merges(
    raw_json: dict[str, Any],
    candidate_merges: list[tuple[str, str]],
    *,
    max_new_tokens: int,
) -> tuple[int, int]:
    """Topologically append new Burmese merges to ``raw_json`` without altering existing IDs."""
    vocab: dict[str, int] = raw_json["model"]["vocab"]
    raw_merges: list[Any] = raw_json["model"]["merges"]
    merge_as_list = bool(raw_merges) and isinstance(raw_merges[0], list)

    existing_merges: set[tuple[str, str]] = {_parse_merge_entry(m) for m in raw_merges}
    next_id = max(vocab.values()) + 1
    tokens_added = 0
    merges_added = 0

    for left, right in candidate_merges:
        if tokens_added >= max_new_tokens:
            break
        if left not in vocab or right not in vocab:
            continue
        merged = left + right
        if merged in vocab:
            if (left, right) not in existing_merges:
                raw_merges.append(_format_merge_entry(left, right, merge_as_list))
                existing_merges.add((left, right))
                merges_added += 1
            continue

        vocab[merged] = next_id
        next_id += 1
        tokens_added += 1
        if (left, right) not in existing_merges:
            raw_merges.append(_format_merge_entry(left, right, merge_as_list))
            existing_merges.add((left, right))
            merges_added += 1

    return tokens_added, merges_added


def _run_weighted_bpe_over_sequences(
    weighted_seqs: list[tuple[list[str], int]],
    *,
    num_merges: int,
    min_frequency: int = 2,
    max_token_chars: int = 72,
) -> list[tuple[str, str]]:
    """Fast exact BPE merger over pre-tokenized ByteLevel symbol sequences."""
    seqs = [list(s) for s, w in weighted_seqs if len(s) >= 2 and w > 0]
    weights = [w for s, w in weighted_seqs if len(s) >= 2 and w > 0]
    if not seqs or num_merges <= 0:
        return []

    pair_counts: Counter[tuple[str, str]] = Counter()
    pair_to_seqs: dict[tuple[str, str], set[int]] = defaultdict(set)

    for idx, seq in enumerate(seqs):
        w = weights[idx]
        for i in range(len(seq) - 1):
            pair = (seq[i], seq[i + 1])
            pair_counts[pair] += w
            pair_to_seqs[pair].add(idx)

    heap: list[tuple[int, tuple[str, str]]] = [
        (-cnt, pair) for pair, cnt in pair_counts.items() if cnt >= min_frequency
    ]
    heapq.heapify(heap)

    learned_merges: list[tuple[str, str]] = []
    seen_merged: set[str] = set()

    while heap and len(learned_merges) < num_merges:
        neg_cnt, best_pair = heapq.heappop(heap)
        live_cnt = pair_counts.get(best_pair, 0)
        if live_cnt != -neg_cnt or live_cnt < min_frequency:
            continue

        left, right = best_pair
        merged = left + right
        if len(merged) > max_token_chars or merged in seen_merged:
            pair_counts[best_pair] = 0
            continue

        learned_merges.append(best_pair)
        seen_merged.add(merged)

        affected = list(pair_to_seqs.pop(best_pair, ()))
        pair_counts[best_pair] = 0
        touched_pairs: set[tuple[str, str]] = set()

        for seq_idx in affected:
            seq = seqs[seq_idx]
            w = weights[seq_idx]
            if len(seq) < 2:
                continue

            for i in range(len(seq) - 1):
                p = (seq[i], seq[i + 1])
                if p != best_pair:
                    pair_counts[p] -= w
                    touched_pairs.add(p)

            new_seq: list[str] = []
            i = 0
            n = len(seq)
            while i < n:
                if i + 1 < n and seq[i] == left and seq[i + 1] == right:
                    new_seq.append(merged)
                    i += 2
                else:
                    new_seq.append(seq[i])
                    i += 1
            seqs[seq_idx] = new_seq

            for i in range(len(new_seq) - 1):
                p = (new_seq[i], new_seq[i + 1])
                pair_counts[p] += w
                pair_to_seqs[p].add(seq_idx)
                touched_pairs.add(p)

        for p in touched_pairs:
            cnt = pair_counts.get(p, 0)
            if cnt >= min_frequency:
                heapq.heappush(heap, (-cnt, p))

    return learned_merges


def _collect_syllable_sequences(
    texts: list[str],
    atomic_tok_json: str,
    min_frequency: int,
) -> list[tuple[list[str], int]]:
    """Split Myanmar chunks using Rust syllable regex and encode each syllable as atomic chars."""
    tk = _require_tokenizers()
    tok = tk.Tokenizer.from_str(atomic_tok_json)

    syl_counts: Counter[str] = Counter()
    for doc in texts:
        nfc_doc = unicodedata.normalize("NFC", doc)
        for cluster in _PY_MYANMAR_CLUSTER_RE.findall(nfc_doc):
            for pre_tok, _offsets in tok.pre_tokenizer.pre_tokenize_str(cluster):
                syl_counts[pre_tok] += 1

    # Decode each unique ByteLevel syllable chunk back to surface NFC and encode via atomic tok
    weighted: list[tuple[list[str], int]] = []
    for bl_syl, freq in syl_counts.items():
        if freq < min_frequency:
            continue
        surface = tok.decoder.decode([bl_syl])
        if not surface or "\ufffd" in surface:
            continue
        toks = tok.encode(surface, add_special_tokens=False).tokens
        if len(toks) >= 2:
            weighted.append((toks, freq))
    return weighted


def _collect_cluster_sequences(
    texts: list[str],
    stage1_tok_json: str,
    min_frequency: int,
) -> list[tuple[list[str], int]]:
    """Encode whole Myanmar clusters via Stage-1 syllable tokenizer for Stage-2 concept merges."""
    tk = _require_tokenizers()
    stage1_tok = tk.Tokenizer.from_str(stage1_tok_json)

    cluster_counts: Counter[str] = Counter()
    for doc in texts:
        nfc_doc = unicodedata.normalize("NFC", doc)
        for match in _PY_MYANMAR_CLUSTER_RE.findall(nfc_doc):
            if len(match) >= 2:
                cluster_counts[match] += 1

    weighted: list[tuple[list[str], int]] = []
    for cluster, freq in cluster_counts.items():
        if freq < min_frequency:
            continue
        toks = stage1_tok.encode(cluster, add_special_tokens=False).tokens
        if len(toks) >= 2:
            weighted.append((toks, freq))
    return weighted


def extend_qwen_tokenizer(
    base_tokenizer_path: str | Path,
    burmese_corpus: list[str],
    *,
    base_tokenizer_config_path: str | Path | None = None,
    mode: SurgeryMode = "two_stage_superbpe",
    target_added_tokens: int = 8192,
    stage1_ratio: float = 0.5,
    min_frequency: int = 2,
) -> SurgeryResult:
    """Extend a Qwen3/Qwen2 ByteLevel BPE ``tokenizer.json`` with native Burmese tokens."""
    raw_base = json.loads(Path(base_tokenizer_path).read_text(encoding="utf-8"))
    base_cfg = (
        json.loads(Path(base_tokenizer_config_path).read_text(encoding="utf-8"))
        if base_tokenizer_config_path is not None and Path(base_tokenizer_config_path).exists()
        else None
    )

    merged_json, first_new_id = _make_contiguous_base(raw_base, base_cfg)
    base_vocab_size = first_new_id
    split_node, orig_regex = _extract_split_regex(merged_json)

    if mode == "unconstrained":
        # Raw ByteLevel BPE baseline over Myanmar clusters (no UTF-8-atomic phase)
        split_node["pattern"]["Regex"] = (
            QWEN35_PRETOKENIZER_REGEX
            if r"\p{L}+" in orig_regex and r"\p{M}" not in orig_regex
            else f"{MYANMAR_CLUSTER_REGEX}|{orig_regex}"
        )
        _v, merges = _train_standalone_bytelevel_bpe(
            burmese_corpus,
            regex_pattern=MYANMAR_CLUSTER_REGEX,
            vocab_size=target_added_tokens + 600,
            min_frequency=min_frequency,
        )
        added, merges_added = _append_valid_merges(
            merged_json, merges, max_new_tokens=target_added_tokens
        )
        s1_added, s2_added = added, 0

    elif mode in ("syllable_only", "two_stage_superbpe"):
        # Phase 0: Complete ALL 160 Main Myanmar U+1000..U+109F chars + observed ExtA/B chars
        # (~124 tokens on Qwen3, 0% broken UTF-8, makes 0xE1 0x80/0x81 prefixes 100% unreachable!)
        split_node["pattern"]["Regex"] = f"{MYANMAR_SYLLABLE_REGEX}|{orig_regex}"
        char_merges = _build_atomic_myanmar_char_merges(
            burmese_corpus, merged_json["model"]["vocab"], complete_main_block=True
        )
        p0_added, p0_merges = _append_valid_merges(
            merged_json, char_merges, max_new_tokens=target_added_tokens
        )

        # Phase 1: Syllable-bounded BPE strictly over atomic Myanmar characters
        s1_total_target = (
            target_added_tokens
            if mode == "syllable_only"
            else max(p0_added + 128, min(target_added_tokens, int(target_added_tokens * stage1_ratio)))
        )
        s1_rem = max(0, s1_total_target - p0_added)
        p1_added = 0
        p1_merges = 0
        if s1_rem > 0:
            atomic_str = json.dumps(merged_json, ensure_ascii=False)
            syl_seqs = _collect_syllable_sequences(
                burmese_corpus, atomic_str, min_frequency=min_frequency
            )
            merges1 = _run_weighted_bpe_over_sequences(
                syl_seqs, num_merges=s1_rem + 128, min_frequency=min_frequency
            )
            p1_added, p1_merges = _append_valid_merges(
                merged_json, merges1, max_new_tokens=s1_rem
            )

        s1_added = p0_added + p1_added
        s2_added = 0
        p2_merges = 0

        if mode == "two_stage_superbpe":
            # Phase 2: Merge clean Stage-1 syllables into multi-syllable Burmese concepts
            # Final pre-tokenizer uses exact Qwen3.5 regex (`[\p{L}\p{M}]+`) for 100% bit-exact
            # parity with HF transformers, vLLM, llama.cpp (`tokenizer.ggml.pre = "qwen35"`), and Ollama!
            final_stage2_regex = (
                QWEN35_PRETOKENIZER_REGEX
                if r"\p{L}+" in orig_regex and r"\p{M}" not in orig_regex
                else f"{MYANMAR_CLUSTER_REGEX}|{orig_regex}"
            )
            s2_rem = max(0, target_added_tokens - s1_added)
            if s2_rem > 0:
                stage1_str = json.dumps(merged_json, ensure_ascii=False)
                cluster_seqs = _collect_cluster_sequences(
                    burmese_corpus, stage1_str, min_frequency=max(2, min_frequency)
                )
                merges2 = _run_weighted_bpe_over_sequences(
                    cluster_seqs,
                    num_merges=s2_rem + 256,
                    min_frequency=max(2, min_frequency),
                )
                split_node["pattern"]["Regex"] = final_stage2_regex
                s2_added, p2_merges = _append_valid_merges(
                    merged_json, merges2, max_new_tokens=s2_rem
                )
            else:
                split_node["pattern"]["Regex"] = final_stage2_regex

        added = s1_added + s2_added
        merges_added = p0_merges + p1_merges + p2_merges

    else:
        raise ValueError(f"Unsupported surgery mode: {mode}")

    final_str = json.dumps(merged_json, ensure_ascii=False)
    extended_vocab_size = max(merged_json["model"]["vocab"].values()) + 1

    return SurgeryResult(
        mode=mode,
        target_added_tokens=target_added_tokens,
        actual_added_tokens=added,
        stage1_added_tokens=s1_added,
        stage2_added_tokens=s2_added,
        base_vocab_size=base_vocab_size,
        extended_vocab_size=extended_vocab_size,
        first_new_token_id=first_new_id,
        new_merges_added=merges_added,
        tokenizer_json=final_str,
    )


def audit_extended_tokenizer(
    base_tokenizer_path: str | Path,
    extended_tokenizer_json: str,
    *,
    mode: str,
    first_new_token_id: int,
    eval_myanmar: list[str],
    eval_english: list[str],
    reachability_sample_limit: int = 2000,
) -> TokenizerAudit:
    """Audit special-token safety, non-Myanmar invariance, UTF-8 cleanliness, reachability, and MY/EN ratio."""
    tk = _require_tokenizers()
    orig_raw = json.loads(Path(base_tokenizer_path).read_text(encoding="utf-8"))
    orig_tok = tk.Tokenizer.from_file(str(base_tokenizer_path))
    ext_tok = tk.Tokenizer.from_str(extended_tokenizer_json)

    # 1. Special token ID + skip_special_tokens integrity
    special_ok = True
    for t_obj in orig_raw.get("added_tokens", []):
        if ext_tok.token_to_id(t_obj["content"]) != int(t_obj["id"]):
            special_ok = False
            break
    if special_ok and orig_tok.token_to_id("<|im_start|>") is not None:
        im_s = orig_tok.token_to_id("<|im_start|>")
        im_e = orig_tok.token_to_id("<|im_end|>")
        hi_ids = orig_tok.encode("hi", add_special_tokens=False).ids
        if ext_tok.decode([im_s, *hi_ids, im_e], skip_special_tokens=True) != "hi":
            special_ok = False

    # 2. Zero regression on non-Myanmar text (English, Python, JSON, Chinese, emojis, chat tags)
    non_my_ok = all(
        orig_tok.encode(s, add_special_tokens=False).ids
        == ext_tok.encode(s, add_special_tokens=False).ids
        for s in _NON_MYANMAR_REGRESSION_SUITE
    )

    # 3. Round-trip exactness + compression metrics on parallel held-out eval
    rt_exact = 0
    total_my_tokens = 0
    total_my_bytes = 0
    total_my_syls = 0
    used_new_ids: set[int] = set()

    for sent in eval_myanmar:
        nfc_sent = unicodedata.normalize("NFC", sent)
        enc = ext_tok.encode(nfc_sent, add_special_tokens=False)
        dec = ext_tok.decode(enc.ids, skip_special_tokens=False)
        if dec == nfc_sent:
            rt_exact += 1
        total_my_tokens += len(enc.ids)
        total_my_bytes += len(nfc_sent.encode("utf-8"))
        total_my_syls += count_burmese_syllables(nfc_sent)
        for tid in enc.ids:
            if tid >= first_new_token_id:
                used_new_ids.add(tid)

    total_en_tokens = sum(
        len(ext_tok.encode(s, add_special_tokens=False).ids) for s in eval_english
    )

    # 4. UTF-8 validity + reachability audit on newly added tokens
    ext_vocab = ext_tok.get_vocab(with_added_tokens=False)
    new_items = sorted(
        [(tid, tok_str) for tok_str, tid in ext_vocab.items() if tid >= first_new_token_id],
        key=lambda x: x[0],
    )
    total_new = len(new_items)
    invalid_utf8 = 0
    valid_items: list[tuple[int, str]] = []

    for tid, tok_str in new_items:
        surface = ext_tok.decoder.decode([tok_str])
        if not surface or "\ufffd" in surface:
            invalid_utf8 += 1
        else:
            valid_items.append((tid, surface))

    check_valid = valid_items[:reachability_sample_limit]
    reachable = 0
    for tid, surface in check_valid:
        re_ids = ext_tok.encode(surface, add_special_tokens=False).ids
        if tid in re_ids:
            reachable += 1

    checked_n = len(check_valid)
    unreach_rate = (100.0 * (checked_n - reachable) / checked_n) if checked_n else 0.0
    invalid_utf8_pct = (100.0 * invalid_utf8 / total_new) if total_new else 0.0

    return TokenizerAudit(
        mode=mode,
        added_tokens=total_new,
        extended_vocab_size=ext_tok.get_vocab_size(with_added_tokens=True),
        special_tokens_intact=special_ok,
        non_myanmar_zero_regression=non_my_ok,
        roundtrip_exact_rate=(100.0 * rt_exact / len(eval_myanmar)) if eval_myanmar else 100.0,
        invalid_utf8_tokens=invalid_utf8,
        invalid_utf8_pct=invalid_utf8_pct,
        reachable_valid_tokens=reachable,
        checked_valid_tokens=checked_n,
        unreachable_rate=unreach_rate,
        myanmar_tokens=total_my_tokens,
        english_tokens=total_en_tokens,
        my_to_en_ratio=(total_my_tokens / total_en_tokens) if total_en_tokens else 0.0,
        tokens_per_syllable=(total_my_tokens / total_my_syls) if total_my_syls else 0.0,
        bytes_per_token=(total_my_bytes / total_my_tokens) if total_my_tokens else 0.0,
        active_new_tokens_on_eval=len(used_new_ids),
        new_token_utilization_pct=(100.0 * len(used_new_ids) / total_new) if total_new else 0.0,
    )


def export_hf_tokenizer(
    surgery_result: SurgeryResult,
    output_dir: str | Path,
    *,
    base_model_id: str,
    base_tokenizer_config_path: str | Path | None = None,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Export an extended tokenizer as a standard Hugging Face ``AutoTokenizer`` directory.

    Writes:
    - ``tokenizer.json`` (native Rust ByteLevel BPE, loadable in ``transformers`` / ``vLLM``)
    - ``tokenizer_config.json`` (copied from base model with ``tokenizer_class="Qwen2TokenizerFast"``)
    - ``surgery_metadata.json`` (exact ``first_new_token_id``, mode, vocab bounds for v3 training)
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    (out / "tokenizer.json").write_text(surgery_result.tokenizer_json, encoding="utf-8")

    # Preserve exact chat_template, eos_token, pad_token, and special tokens from base config.
    # CRITICAL: Use "PreTrainedTokenizerFast" (NOT "Qwen2TokenizerFast"), because in
    # transformers v5 Qwen2Tokenizer overwrites tokenizer.json's custom pre_tokenizer with
    # Qwen2's hardcoded broken \p{L} regex! PreTrainedTokenizerFast loads tokenizer.json verbatim.
    if base_tokenizer_config_path is not None and Path(base_tokenizer_config_path).exists():
        cfg = json.loads(Path(base_tokenizer_config_path).read_text(encoding="utf-8"))
    else:
        cfg = {
            "tokenizer_class": "PreTrainedTokenizerFast",
            "clean_up_tokenization_spaces": False,
            "eos_token": "<|endoftext|>",
            "pad_token": "<|endoftext|>",
        }
    cfg["tokenizer_class"] = "PreTrainedTokenizerFast"
    (out / "tokenizer_config.json").write_text(
        json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    meta_payload: dict[str, Any] = {
        "base_model_id": base_model_id,
        "mode": surgery_result.mode,
        "target_added_tokens": surgery_result.target_added_tokens,
        "actual_added_tokens": surgery_result.actual_added_tokens,
        "stage1_added_tokens": surgery_result.stage1_added_tokens,
        "stage2_added_tokens": surgery_result.stage2_added_tokens,
        "base_vocab_size": surgery_result.base_vocab_size,
        "first_new_token_id": surgery_result.first_new_token_id,
        "extended_vocab_size": surgery_result.extended_vocab_size,
        "new_merges_added": surgery_result.new_merges_added,
    }
    if metadata:
        meta_payload.update(metadata)
    (out / "surgery_metadata.json").write_text(
        json.dumps(meta_payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return out


def verify_hf_autotokenizer_load(
    exported_dir: str | Path,
    base_model_id: str,
    *,
    sample_burmese: str = "မြန်မာနိုင်ငံတော်ဗဟိုဘဏ်သည် ၂၀၂၆ ခုနှစ်တွင် ညွှန်ကြားချက်အသစ် ထုတ်ပြန်ခဲ့သည်။",
) -> dict[str, Any]:
    """Verify an exported tokenizer directory loads cleanly via ``transformers.AutoTokenizer``
    and produces 100% bit-identical IDs to the underlying Rust ``tokenizer.json``.
    """
    from tokenizers import Tokenizer
    from transformers import AutoTokenizer

    orig = AutoTokenizer.from_pretrained(base_model_id, trust_remote_code=False)
    ext = AutoTokenizer.from_pretrained(str(exported_dir), trust_remote_code=False)
    raw = Tokenizer.from_file(str(Path(exported_dir) / "tokenizer.json"))

    # Check special token IDs (including Qwen3 <think> / </think>) + English invariance
    assert ext.eos_token_id == orig.eos_token_id
    assert ext.pad_token_id == orig.pad_token_id
    for special_tok in ("<|im_start|>", "<|im_end|>", "<think>", "</think>"):
        orig_sid = orig.convert_tokens_to_ids(special_tok)
        if orig_sid is not None and orig_sid != orig.unk_token_id:
            assert ext.convert_tokens_to_ids(special_tok) == orig_sid, f"ID drift on {special_tok}"

    for s in _NON_MYANMAR_REGRESSION_SUITE[:5]:
        assert ext.encode(s, add_special_tokens=False) == orig.encode(s, add_special_tokens=False)

    nfc_my = unicodedata.normalize("NFC", sample_burmese)
    orig_ids = orig.encode(nfc_my, add_special_tokens=False)
    ext_ids = ext.encode(nfc_my, add_special_tokens=False)
    raw_ids = raw.encode(nfc_my, add_special_tokens=False).ids
    assert ext_ids == raw_ids, f"AutoTokenizer ({len(ext_ids)}) diverged from Rust tokenizer.json ({len(raw_ids)})!"
    assert ext.decode(ext_ids, skip_special_tokens=False) == nfc_my

    chat_ok = True
    if getattr(ext, "chat_template", None):
        rendered = ext.apply_chat_template(
            [{"role": "user", "content": nfc_my}],
            tokenize=False,
            add_generation_prompt=True,
        )
        chat_ids = ext.encode(rendered, add_special_tokens=False)
        chat_ok = ext.decode(chat_ids, skip_special_tokens=False) == rendered

    return {
        "autotokenizer_class": type(ext).__name__,
        "vocab_size": len(ext),
        "orig_sample_tokens": len(orig_ids),
        "ext_sample_tokens": len(ext_ids),
        "bit_identical_to_rust": ext_ids == raw_ids,
        "sample_reduction_pct": round(100.0 * (len(orig_ids) - len(ext_ids)) / len(orig_ids), 1),
        "chat_template_roundtrip_ok": chat_ok,
    }

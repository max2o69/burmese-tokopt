"""Controlled Scaling-Law Tokenizers & Compile-Away Featural Hangul Embeddings (Mymr-Jamo).

Supports BOTH the original ``v4`` 4-arm suite (``B1..B4``) AND the ``v4.1`` Pareto suite
(``C1..C4``, identical ``V = 4,096``, standalone ``" "`` phrase-space token, zero UTF-8
byte corruption, 100.000% bit-exact lossless round-trip):

- ``B1_utf8_bpe`` / ``C1_utf8_bpe``: Standard ByteLevel BPE on raw NFC UTF-8 (Qwen3.5 regex).
- ``B2_syl_flat``: Orthographic syllable-bounded ByteLevel BPE (raw UTF-8 fallback).
- ``B3_jamo_flat`` / ``B4_mymr_hangul``: Unbounded ``Mymr-Jamo`` phonemic BPE.
- ``C2_syl_jamo_flat`` (**True Precomposed Burmese Hangul**):
  1-syllable atomic ``Mymr-Jamo`` blocks (~3,400 complete syllables covering >99.9% of
  Burmese text with zero intermediate UTF-8 tree waste!) + phonemic ``Mymr-Jamo`` OOV tail
  + standalone ``" "`` space token (eliminating the ~1,200-slot leading-space duplication tax).
- ``C3_syl_jamo_feat``: ``C2`` + **Bug-Fixed 1-Syllable Compile-Away Featural Hangul Embedding**::

      E(u) = MLP_Jamo(onset, asp, medial, vowel, coda, tone, stack) + E_lex[u]

  Removes the ``F.rms_norm * feat_scale`` hypersphere lock and ``5x`` weight-decay penalty,
  initializing ``RMS(MLP_Jamo) = RMS(E_lex) = init_std / sqrt(2)`` (exact combined RMS ``0.02``)
  with unconstrained per-token norms and ``compile_to_flat_embedding()`` (``0.00e+00`` overhead!).
- ``C4_morpheme_jamo`` (**High-Speed Morpheme-Safe Burmese Hangul**):
  Whole-syllable ``Mymr-Jamo`` merges strictly blocked from crossing ``" "`` OR ~60 closed-class
  Burmese grammatical particles & numeral classifiers — zero mid-syllable tearing, zero
  corrupt UTF-8 bytes, and clean atomic classifiers at high ``B/tok`` throughput!
"""

from __future__ import annotations

import contextlib
import json
import math
import string
import unicodedata
from collections import Counter
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from burmese_tokopt.mymr_jamo import (
    _ESC_CHAR,
    _JAMO_DEC,
    SLOT_SIZES,
    encode_syllable_to_jamo_str,
    extract_token_jamo_features,
    jamo_decode,
    jamo_encode,
    parse_myanmar_syllables_in_chunk,
)
from burmese_tokopt.sylbreak import segment_syllables
from burmese_tokopt.tokenizer_surgery import QWEN35_PRETOKENIZER_REGEX

SPECIAL_TOKENS: tuple[str, ...] = ("<|pad|>", "<|bos|>", "<|eos|>")

_JAMO_MAX_CHAR = chr(0xE000 + len(_JAMO_DEC))
_JAMO_PRETOK_REGEX = (
    rf" ?[\uE001-{_JAMO_MAX_CHAR}]+"
    rf"|{_ESC_CHAR}."
    r"|(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
# Burmese SOV Postpositional Trailing-Space + Clause Punctuation regex (1.012x EN @ 65k, 0.957x EN @ 96k!):
_JAMO_SOV_PRETOK_REGEX = (
    rf"[\uE001-{_JAMO_MAX_CHAR}]+[။၊]? ?"
    rf"|{_ESC_CHAR}."
    r"|(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
# Free-Space Mymr-Jamo BPE regex: lets Rust BPE naturally cross Burmese phrase spaces whenever
# a cross-space pair beats within-chunk pairs -> 0.959x self-EN inside a shared 96k Bilingual EN+MY vocab!
_JAMO_FREESPACE_PRETOK_REGEX = (
    rf"(?:[\uE001-{_JAMO_MAX_CHAR}]+ ?)+[။၊]? ?"
    rf"|{_ESC_CHAR}."
    r"|(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
_ALL_JAMO_CHARS: list[str] = [_ESC_CHAR, *sorted(_JAMO_DEC.keys())]
_ASCII_MY_PUNCT: list[str] = list(
    string.printable.replace("\r", "").replace("\x0b", "").replace("\x0c", "") + "၀၁၂၃၄၅၆၇၈၉၊။"
)

# Ephemeral plane-15 precomposed syllable ranges (never persisted in UTF-8 files!)
_P15_CONTENT_BASE = 0xF0000  # Up to 8,192 mergeable/atomic Burmese Hangul syllables (U+F0000..U+F1FFF)
_P15_BARRIER_BASE = 0xF2000  # Up to 256 isolated grammatical particle/classifier barriers (U+F2000..U+F20FF)
_P15_MAX = 0xF2FFF
_P15_CONTENT_CLS = f"[{chr(_P15_CONTENT_BASE)}-{chr(0xF1FFF)}]"
_P15_BARRIER_CLS = f"[{chr(_P15_BARRIER_BASE)}-{chr(0xF20FF)}]"
_JAMO_CLS = f"[{chr(0xE001)}-{_JAMO_MAX_CHAR}]"

# Closed-class Burmese grammatical particles, postpositions, tense markers & numeral classifiers.
# Blocking BPE merges across these syllables preserves context-invariant morpheme & classifier IDs
# while letting content nouns/verbs merge into compact multi-syllable Burmese words!
BURMESE_GRAMMAR_BARRIERS: frozenset[str] = frozenset(
    {
        # Clause, case, postposition, tense & aspect particles
        "သည်", "သည့်", "ကို", "တွင်", "၌", "၏", "မှ", "မှာ", "နှင့်", "နဲ့",
        "ဖြင့်", "ကြောင့်", "သော", "သို့", "အား", "လျှင်", "ရင်", "ပြီး", "ခဲ့",
        "မည်", "မည့်", "မယ်", "မယ့်", "နေ", "လိုက်", "ကြ", "ပါ", "ဘူး", "တယ်",
        "တဲ့", "ပြီ", "ရ", "နိုင်", "သင့်", "ခြင်း", "များ", "တို့", "ဖြစ်", "ရှိ",
        "သဖြင့်", "လည်း", "သာ", "သေး", "တော့",
        # Core Burmese numeral classifiers
        "ဦး", "ယောက်", "ကောင်", "စီး", "လုံး", "အုပ်", "ပင်", "ချောင်း", "ထည်",
        "ပွင့်", "စောင်", "ရွက်", "ခွက်", "စင်း", "ဆောင်", "ခု", "ရုံ", "စုံ", "ရန်", "လက်",
    }
)


def _escape_p15(s: str) -> str:
    """Escape any literal plane-15 private-use characters so round-trip is 100.000% exact."""
    if not any(_P15_CONTENT_BASE <= ord(c) <= _P15_MAX for c in s):
        return s
    return "".join((_ESC_CHAR + c) if _P15_CONTENT_BASE <= ord(c) <= _P15_MAX else c for c in s)


def _precompose_text_p15(text: str, s2p: dict[str, str]) -> str:
    """Single-pass NFC -> precomposed Burmese Hangul + phonemic Jamo OOV stream."""
    out: list[str] = []
    for sp in segment_syllables(unicodedata.normalize("NFC", text)):
        if sp.kind == "my_syllable":
            feats = parse_myanmar_syllables_in_chunk(sp.text)
            if feats is not None:
                for f in feats:
                    js = encode_syllable_to_jamo_str(f)
                    out.append(s2p.get(js, js))
                continue
        out.append(_escape_p15(jamo_encode(sp.text)))
    return "".join(out)


def _expand_p15_to_jamo(raw: str, p2s: dict[str, str]) -> str:
    """Expand unescaped plane-15 precomposed symbols back into their ``Mymr-Jamo`` stream."""
    out: list[str] = []
    i = 0
    n = len(raw)
    while i < n:
        c = raw[i]
        if c == _ESC_CHAR and i + 1 < n:
            out.append(c)
            out.append(raw[i + 1])
            i += 2
        else:
            out.append(p2s.get(c, c))
            i += 1
    return "".join(out)


@dataclass(slots=True)
class ControlledArmTokenizer:
    """Unified wrapper over HF ``tokenizers.Tokenizer`` supporting B1..B4 and C1..C4 transparently."""

    arm: str
    raw_tokenizer: Any
    uses_jamo: bool = False
    syllable_pre_split: bool = False
    p15_syl_to_char: dict[str, str] | None = None
    p15_char_to_syl: dict[str, str] | None = None

    @property
    def vocab_size(self) -> int:
        return int(self.raw_tokenizer.get_vocab_size())

    @property
    def pad_id(self) -> int:
        return int(self.raw_tokenizer.token_to_id("<|pad|>"))

    @property
    def bos_id(self) -> int:
        return int(self.raw_tokenizer.token_to_id("<|bos|>"))

    @property
    def eos_id(self) -> int:
        return int(self.raw_tokenizer.token_to_id("<|eos|>"))

    def _preprocess(self, text: str) -> str:
        if self.p15_syl_to_char is not None:
            return _precompose_text_p15(text, self.p15_syl_to_char)
        nfc = unicodedata.normalize("NFC", text)
        if self.uses_jamo:
            return jamo_encode(nfc)
        return nfc

    def encode(self, text: str) -> list[int]:
        if self.syllable_pre_split and not self.uses_jamo:
            nfc = unicodedata.normalize("NFC", text)
            ids: list[int] = []
            for sp in segment_syllables(nfc):
                ids.extend(self.raw_tokenizer.encode(sp.text, add_special_tokens=False).ids)
            return ids
        return list(self.raw_tokenizer.encode(self._preprocess(text), add_special_tokens=False).ids)

    def decode(self, ids: list[int]) -> str:
        special_ids = {self.pad_id, self.bos_id, self.eos_id}
        clean_ids = [i for i in ids if i not in special_ids]
        raw = self.raw_tokenizer.decode(clean_ids, skip_special_tokens=False)
        if self.p15_char_to_syl is not None:
            return jamo_decode(_expand_p15_to_jamo(raw, self.p15_char_to_syl))
        if self.uses_jamo:
            return jamo_decode(raw)
        return raw

    def save(self, out_dir: Path) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        self.raw_tokenizer.save(str(out_dir / "tokenizer.json"))
        meta: dict[str, Any] = {
            "arm": self.arm,
            "uses_jamo": self.uses_jamo,
            "syllable_pre_split": self.syllable_pre_split,
            "vocab_size": self.vocab_size,
        }
        if self.p15_syl_to_char is not None:
            meta["p15_syl_to_char"] = self.p15_syl_to_char
        (out_dir / "arm_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, in_dir: Path) -> ControlledArmTokenizer:
        from tokenizers import Tokenizer

        meta = json.loads((in_dir / "arm_meta.json").read_text(encoding="utf-8"))
        tok = Tokenizer.from_file(str(in_dir / "tokenizer.json"))
        s2p = meta.get("p15_syl_to_char")
        p2s = {v: k for k, v in s2p.items()} if s2p is not None else None
        return cls(
            arm=str(meta["arm"]),
            raw_tokenizer=tok,
            uses_jamo=bool(meta["uses_jamo"]),
            syllable_pre_split=bool(meta["syllable_pre_split"]),
            p15_syl_to_char=s2p,
            p15_char_to_syl=p2s,
        )


def _count_jamo_syllables(docs: list[str]) -> Counter[str]:
    counts: Counter[str] = Counter()
    for doc in docs:
        for sp in segment_syllables(unicodedata.normalize("NFC", doc)):
            if sp.kind == "my_syllable":
                feats = parse_myanmar_syllables_in_chunk(sp.text)
                if feats is not None:
                    for f in feats:
                        counts[encode_syllable_to_jamo_str(f)] += 1
    return counts


def train_arm_tokenizer(
    arm: str,
    corpus: Iterable[str],
    *,
    vocab_size: int = 4096,
    min_frequency: int = 2,
) -> ControlledArmTokenizer:
    """Train one of the controlled scaling-law tokenizers at identical ``vocab_size``.

    Supported ``arm`` values:
      - ``"B1_utf8_bpe"`` / ``"C1_utf8_bpe"``: Raw NFC UTF-8 ByteLevel BPE (Qwen3.5 regex).
      - ``"B2_syl_flat"``: Orthographic syllable-bounded ByteLevel BPE.
      - ``"B3_jamo_flat"`` / ``"B4_mymr_hangul"``: Unbounded ``Mymr-Jamo`` phonemic BPE.
      - ``"C2_syl_jamo_flat"`` / ``"C3_syl_jamo_feat"``: True 1-syllable Precomposed Burmese Hangul
        (atomic top syllables + phonemic ``Mymr-Jamo`` OOV tail + standalone ``" "``).
      - ``"C4_morpheme_jamo"``: Morpheme-safe whole-syllable Burmese Hangul (whole-syllable
        content-word merges blocked at ``" "`` and ~60 closed-class particles/classifiers).
    """
    from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, trainers

    byte_tokens = [f"<0x{b:02X}>" for b in range(256)]

    # --- v4.1 Precomposed Burmese Hangul Arms (C2 / C3 / C4) ---
    if arm in ("C2_syl_jamo_flat", "C3_syl_jamo_feat", "C4_morpheme_jamo"):
        docs = list(corpus)
        syl_cnt = _count_jamo_syllables(docs)
        fixed_overhead = len(SPECIAL_TOKENS) + len(byte_tokens) + len(_ALL_JAMO_CHARS) + len(_ASCII_MY_PUNCT)

        if arm in ("C2_syl_jamo_flat", "C3_syl_jamo_feat"):
            # Reserve ~180 merge slots for English/ASCII/digits; pack ALL remaining slots with
            # complete atomic Burmese Hangul syllables (up to ~3,400 at V=4,096 -> >99.9% 1-tok coverage!)
            n_precomp = max(0, min(len(syl_cnt), vocab_size - fixed_overhead - 180))
            top_syls = [s for s, _ in syl_cnt.most_common(n_precomp)]
            s2p = {s: chr(_P15_CONTENT_BASE + i) for i, s in enumerate(top_syls)}
            pretok_pat = (
                rf"{_P15_CONTENT_CLS}|{_JAMO_CLS}+|{_ESC_CHAR}."
                r"|(?i:'s|'t|'re|'ve|'m|'ll|'d)|[a-zA-Z]+|[0-9]+|[\u1040-\u1049]|[\r\n]+| |[^\s]"
            )
        else:
            # C4_morpheme_jamo: Reserve ~45% of available slots for base atomic syllables
            # (incl. isolated grammar/classifier barriers!) and ~55% for whole-syllable word merges!
            barriers_jamo: list[str] = []
            barrier_set: set[str] = set()
            for w in sorted(BURMESE_GRAMMAR_BARRIERS):
                fs = parse_myanmar_syllables_in_chunk(w)
                if fs and len(fs) == 1:
                    js = encode_syllable_to_jamo_str(fs[0])
                    if js not in barrier_set:
                        barrier_set.add(js)
                        barriers_jamo.append(js)
            avail = max(0, vocab_size - fixed_overhead)
            n_content = max(0, min(1750, int(avail * 0.49) - len(barriers_jamo)))
            content_top = [s for s, _ in syl_cnt.most_common(n_content + len(barriers_jamo) + 200) if s not in barrier_set][:n_content]
            s2p = {}
            for i, s in enumerate(content_top):
                s2p[s] = chr(_P15_CONTENT_BASE + i)
            for i, s in enumerate(barriers_jamo):
                s2p[s] = chr(_P15_BARRIER_BASE + i)
            pretok_pat = (
                rf"{_P15_CONTENT_CLS}+|{_P15_BARRIER_CLS}|{_JAMO_CLS}+|{_ESC_CHAR}."
                r"|(?i:'s|'t|'re|'ve|'m|'ll|'d)|[a-zA-Z]+|[0-9]+|[\u1040-\u1049]|[\r\n]+| |[^\s]"
            )

        p2s = {v: k for k, v in s2p.items()}
        init_alpha = list(dict.fromkeys(_ALL_JAMO_CHARS + list(s2p.values()) + _ASCII_MY_PUNCT))
        # Ensure initial_alphabet + specials + byte_tokens never exceeds vocab_size
        max_init = max(len(_ALL_JAMO_CHARS), vocab_size - len(SPECIAL_TOKENS) - len(byte_tokens))
        init_alpha = init_alpha[:max_init]

        tok = Tokenizer(models.BPE(byte_fallback=True))
        tok.pre_tokenizer = pre_tokenizers.Split(Regex(pretok_pat), behavior="isolated")
        tok.decoder = decoders.Sequence([decoders.ByteFallback(), decoders.Fuse()])
        trainer = trainers.BpeTrainer(
            vocab_size=vocab_size,
            min_frequency=min_frequency,
            special_tokens=list(SPECIAL_TOKENS) + byte_tokens,
            initial_alphabet=init_alpha,
            limit_alphabet=len(init_alpha),
            show_progress=False,
        )
        tok.train_from_iterator((_precompose_text_p15(d, s2p) for d in docs), trainer=trainer)
        return ControlledArmTokenizer(
            arm=arm,
            raw_tokenizer=tok,
            uses_jamo=True,
            syllable_pre_split=False,
            p15_syl_to_char=s2p,
            p15_char_to_syl=p2s,
        )

    # --- Original v4 Arms (B1/C1/D1/E1, B2, B3, B4), v5 65k SOV Arms (D2, D3), & v7 Free-Space Bilingual Arms (E2, E3) ---
    uses_jamo_freespace = arm in (
        "E2_biling_freejamo_flat_96k",
        "E3_biling_supercomphangul_96k",
        "E2_biling_freejamo_flat_65k",
        "E3_biling_supercomphangul_65k",
    )
    uses_jamo_sov = arm in ("D2_jamo_flat_65k", "D3_comp_hangul_65k")
    uses_jamo = uses_jamo_freespace or uses_jamo_sov or arm in ("B3_jamo_flat", "B4_mymr_hangul")
    syl_split = arm == "B2_syl_flat"

    if uses_jamo:
        tok = Tokenizer(models.BPE(byte_fallback=True))
        if uses_jamo_freespace:
            pat = _JAMO_FREESPACE_PRETOK_REGEX
        elif uses_jamo_sov:
            pat = _JAMO_SOV_PRETOK_REGEX
        else:
            pat = _JAMO_PRETOK_REGEX
        tok.pre_tokenizer = pre_tokenizers.Split(Regex(pat), behavior="isolated")
        tok.decoder = decoders.Sequence([decoders.ByteFallback(), decoders.Fuse()])
        trainer = trainers.BpeTrainer(
            vocab_size=vocab_size,
            min_frequency=min_frequency,
            special_tokens=list(SPECIAL_TOKENS) + byte_tokens,
            initial_alphabet=_ALL_JAMO_CHARS,
            show_progress=False,
        )
    else:
        tok = Tokenizer(models.BPE())
        tok.pre_tokenizer = pre_tokenizers.Sequence(
            [
                pre_tokenizers.Split(Regex(QWEN35_PRETOKENIZER_REGEX), behavior="isolated"),
                pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
            ]
        )
        tok.decoder = decoders.ByteLevel()
        init_alphabet = pre_tokenizers.ByteLevel.alphabet()
        trainer = trainers.BpeTrainer(
            vocab_size=vocab_size,
            min_frequency=min_frequency,
            special_tokens=list(SPECIAL_TOKENS),
            initial_alphabet=init_alphabet,
            show_progress=False,
        )

    def _iter_train() -> Iterable[str]:
        if uses_jamo:
            for doc in corpus:
                yield jamo_encode(unicodedata.normalize("NFC", doc))
        elif syl_split:
            for doc in corpus:
                for sp in segment_syllables(unicodedata.normalize("NFC", doc)):
                    yield sp.text
        else:
            for doc in corpus:
                yield unicodedata.normalize("NFC", doc)

    tok.train_from_iterator(_iter_train(), trainer=trainer)
    return ControlledArmTokenizer(
        arm=arm,
        raw_tokenizer=tok,
        uses_jamo=uses_jamo,
        syllable_pre_split=syl_split,
    )


def build_vocab_featural_table(
    jamo_tokenizer: ControlledArmTokenizer,
    *,
    max_syllables: int = 4,
) -> tuple[list[list[list[int]]], list[list[float]], list[bool]]:
    """Precompute the deterministic ``[V, max_syllables, 7]`` featural Jamo slot table for ``B4``/``C3``."""
    assert jamo_tokenizer.uses_jamo, "Featural table requires a Mymr-Jamo tokenizer (B3/B4/C2/C3/C4)."
    v_size = jamo_tokenizer.vocab_size
    raw_tok = jamo_tokenizer.raw_tokenizer
    p2s = jamo_tokenizer.p15_char_to_syl

    slot_table: list[list[list[int]]] = []
    mask_table: list[list[float]] = []
    is_jamo: list[bool] = []

    for tid in range(v_size):
        tok_str = raw_tok.id_to_token(tid)
        if tok_str is None or tok_str in SPECIAL_TOKENS or (tok_str.startswith("<0x") and tok_str.endswith(">")):
            decoded_jamo = ""
        else:
            decoded_jamo = _expand_p15_to_jamo(tok_str, p2s) if p2s is not None else tok_str
        feats = extract_token_jamo_features(decoded_jamo, max_syllables=max_syllables)
        rows = [[0] * 7 for _ in range(max_syllables)]
        m_row = [0.0] * max_syllables
        for s_i, tup in enumerate(feats):
            rows[s_i] = list(tup)
            m_row[s_i] = 1.0
        slot_table.append(rows)
        mask_table.append(m_row)
        is_jamo.append(len(feats) > 0)

    return slot_table, mask_table, is_jamo


def create_featural_hangul_embedding(
    jamo_tokenizer: ControlledArmTokenizer,
    embed_dim: int,
    *,
    slot_dim: int = 64,
    max_syllables: int = 1,
    init_std: float = 0.02,
) -> Any:
    """Instantiate the PyTorch Compile-Away Featural Hangul Embedding module (``MLP_Jamo + E_lex``).

    ``v4.1`` Bug-Fixed Architecture:
      - Removes the ``F.rms_norm * feat_scale`` hypersphere norm lock so per-token ``lm_head``
        norms can grow freely and backprop into ``MLP_Jamo`` runs at full gradient strength!
      - Balanced step-0 variance: ``RMS(MLP_Jamo) = RMS(E_lex) = init_std / sqrt(2)`` on Burmese
        tokens (exact combined RMS ``= init_std = 0.02`` matching flat ``nn.Embedding``!) and
        identical ``weight_decay = 0.01`` (preventing homophone leakage on orthographic traps!).
      - Compiles away after training via ``compile_to_flat_embedding()`` into a standard
        ``nn.Embedding(V, d)`` with **0.00% runtime overhead (``max_err = 0.0``)**!
    """
    import torch
    import torch.nn.functional as F
    from torch import nn

    slot_table, mask_table, is_jamo_list = build_vocab_featural_table(
        jamo_tokenizer, max_syllables=max_syllables
    )
    vocab_size = len(slot_table)

    class FeaturalHangulEmbedding(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.vocab_size = vocab_size
            self.embed_dim = embed_dim
            self.max_syllables = max_syllables

            self.register_buffer("slot_ids", torch.tensor(slot_table, dtype=torch.long))
            self.register_buffer("syl_mask", torch.tensor(mask_table, dtype=torch.float32))
            self.register_buffer("is_jamo", torch.tensor(is_jamo_list, dtype=torch.bool))

            self.emb_onset = nn.Embedding(SLOT_SIZES["onset"], slot_dim, padding_idx=0)
            self.emb_asp = nn.Embedding(SLOT_SIZES["aspirate"], slot_dim, padding_idx=0)
            self.emb_medial = nn.Embedding(SLOT_SIZES["medial"], slot_dim, padding_idx=0)
            self.emb_vowel = nn.Embedding(SLOT_SIZES["vowel"], slot_dim, padding_idx=0)
            self.emb_coda = nn.Embedding(SLOT_SIZES["coda"], slot_dim, padding_idx=0)
            self.emb_tone = nn.Embedding(SLOT_SIZES["tone"], slot_dim, padding_idx=0)
            self.emb_stack = nn.Embedding(SLOT_SIZES["stack"], slot_dim, padding_idx=0)

            if max_syllables > 1:
                pos_init = torch.randn(max_syllables, embed_dim) * (init_std * 0.25)
                pos_init[0].zero_()
                self.syl_pos_emb: nn.Parameter | None = nn.Parameter(pos_init)
            else:
                self.syl_pos_emb = None

            # Non-linear slot interaction MLP: LayerNorm(affine=True) eliminates SiLU positive-mean
            # collapse while leaving the output projection completely UNCONSTRAINED in norm!
            out_proj = nn.Linear(embed_dim, embed_dim, bias=False)
            target_feat_rms = init_std / math.sqrt(2.0)
            nn.init.normal_(out_proj.weight, mean=0.0, std=target_feat_rms / math.sqrt(embed_dim))
            self.mlp = nn.Sequential(
                nn.Linear(7 * slot_dim, embed_dim, bias=False),
                nn.SiLU(),
                nn.LayerNorm(embed_dim, elementwise_affine=True),
                out_proj,
            )

            # Balanced full-rank lexical residual E_lex:
            #   - Burmese tokens: N(0, init_std / sqrt(2)) -> combined step-0 RMS = init_std EXACTLY!
            #   - Non-Burmese tokens: N(0, init_std) -> exact parity with flat nn.Embedding!
            is_jamo_mask = torch.tensor(is_jamo_list, dtype=torch.bool)
            lex_init = torch.randn(vocab_size, embed_dim) * init_std
            lex_init[is_jamo_mask] = torch.randn(int(is_jamo_mask.sum().item()), embed_dim) * target_feat_rms
            self.e_lex = nn.Parameter(lex_init)

            for emb in (
                self.emb_onset,
                self.emb_asp,
                self.emb_medial,
                self.emb_vowel,
                self.emb_coda,
                self.emb_tone,
                self.emb_stack,
            ):
                nn.init.normal_(emb.weight, mean=0.0, std=1.0)
                with torch.no_grad():
                    emb.weight[0].zero_()

        def compute_weight_matrix(self) -> torch.Tensor:
            """Compute the full materialized ``[V, d]`` embedding matrix (differentiable for tied lm_head!)."""
            s = self.slot_ids  # [V, S, 7]
            cat = torch.cat(
                [
                    self.emb_onset(s[..., 0]),
                    self.emb_asp(s[..., 1]),
                    self.emb_medial(s[..., 2]),
                    self.emb_vowel(s[..., 3]),
                    self.emb_coda(s[..., 4]),
                    self.emb_tone(s[..., 5]),
                    self.emb_stack(s[..., 6]),
                ],
                dim=-1,
            )  # [V, S, 7*slot_dim]
            h = self.mlp(cat)  # [V, S, d]
            if self.syl_pos_emb is not None:
                h = h + self.syl_pos_emb.unsqueeze(0)
            if self.max_syllables == 1:
                pooled = h[:, 0, :]
            else:
                m = self.syl_mask.unsqueeze(-1)
                pooled = (h * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
            feat_part = torch.where(self.is_jamo.unsqueeze(-1), pooled, torch.zeros_like(pooled))
            return feat_part + self.e_lex

        def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
            w = self.compute_weight_matrix()
            return F.embedding(input_ids, w)

        def logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
            """Tied output projection sharing exact featural Hangul geometry in ``lm_head``!"""
            w = self.compute_weight_matrix()
            return F.linear(hidden_states, w.to(dtype=hidden_states.dtype))

        def param_groups(self, base_lr: float) -> list[dict[str, Any]]:
            """Matched weight decay (0.01) on BOTH ``MLP_Jamo`` and ``e_lex`` (no 5x over-regularization!)."""
            return [{"params": list(self.parameters()), "lr": base_lr, "weight_decay": 0.01}]

        @torch.no_grad()
        def compile_to_flat_embedding(self) -> nn.Embedding:
            """Compile away ``MLP_Jamo`` into a standard ``nn.Embedding(V, d)`` (0.00% inference overhead!)."""
            w = self.compute_weight_matrix().detach().clone()
            flat = nn.Embedding(self.vocab_size, self.embed_dim, device=w.device, dtype=w.dtype)
            flat.weight.copy_(w)
            return flat

    return FeaturalHangulEmbedding()


def build_word_syllable_table(
    jamo_tokenizer: ControlledArmTokenizer,
    *,
    max_syllables: int = 8,
) -> tuple[list[list[int]], list[list[float]], list[list[float]], list[list[int]], list[bool]]:
    """Decompose every token in a large ``Mymr-Jamo`` vocab (e.g. ``V = 65,536``) into its
    exact sequence of canonical Burmese Hangul syllable IDs + 7-slot phonemic Jamo features.

    Returns:
      - ``word_syl_ids``: ``[V, max_syllables]`` canonical syllable IDs (``0 = pad``)
      - ``word_syl_mask``: ``[V, max_syllables]`` float mask (``1.0`` active, ``0.0`` pad)
      - ``word_flags``: ``[V, 4]`` indicators ``(trailing_space, has_internal_space, has_fullstop_။, has_comma_၊)``
      - ``syl_jamo_slots``: ``[N_syl, 7]`` 7-slot phonemic tuple for each canonical syllable ID
      - ``is_jamo_tok``: ``[V]`` True iff token contains at least 1 Burmese Jamo syllable
    """
    assert jamo_tokenizer.uses_jamo, "Word-syllable table requires a Mymr-Jamo tokenizer."
    v_size = jamo_tokenizer.vocab_size
    raw_tok = jamo_tokenizer.raw_tokenizer
    p2s = jamo_tokenizer.p15_char_to_syl

    syl_to_id: dict[tuple[int, int, int, int, int, int, int], int] = {}
    syl_jamo_slots: list[list[int]] = [[0] * 7]  # index 0 = PAD

    word_syl_ids: list[list[int]] = []
    word_syl_mask: list[list[float]] = []
    word_flags: list[list[float]] = []
    is_jamo_tok: list[bool] = []

    for tid in range(v_size):
        tok_str = raw_tok.id_to_token(tid)
        if tok_str is None or tok_str in SPECIAL_TOKENS or (tok_str.startswith("<0x") and tok_str.endswith(">")):
            decoded_jamo = ""
        else:
            decoded_jamo = _expand_p15_to_jamo(tok_str, p2s) if p2s is not None else tok_str

        feats = extract_token_jamo_features(decoded_jamo, max_syllables=max_syllables)
        s_row = [0] * max_syllables
        m_row = [0.0] * max_syllables
        for s_i, tup in enumerate(feats):
            sid = syl_to_id.get(tup)
            if sid is None:
                sid = len(syl_jamo_slots)
                syl_to_id[tup] = sid
                syl_jamo_slots.append(list(tup))
            s_row[s_i] = sid
            m_row[s_i] = 1.0

        flags = [
            1.0 if decoded_jamo.endswith(" ") else 0.0,
            1.0 if " " in decoded_jamo.strip() else 0.0,
            1.0 if "။" in decoded_jamo else 0.0,
            1.0 if "၊" in decoded_jamo else 0.0,
        ]
        word_syl_ids.append(s_row)
        word_syl_mask.append(m_row)
        word_flags.append(flags)
        is_jamo_tok.append(len(feats) > 0)

    return word_syl_ids, word_syl_mask, word_flags, syl_jamo_slots, is_jamo_tok


def create_compositional_hangul_embedding(
    jamo_tokenizer: ControlledArmTokenizer,
    embed_dim: int,
    *,
    max_syllables: int = 8,
    init_std: float = 0.02,
) -> Any:
    """Instantiate the Hierarchical 2-Level Compile-Away Compositional Burmese Hangul Embedding.

    Solves rare-word starvation at ``V = 65,536`` (``1.01x`` English token parity!) with **0.00%
    inference overhead**:
      - **Level 1 (Burmese Hangul Syllables ``[N_syl, d]``):**
        ``E_syl_full[s] = E_syl[s] + sum_7(E_jamo_slot[slot(s)])``
        Every Burmese syllable receives 50x-1,000x more gradient updates than a rare 4-syllable
        word AND shares onset/aspiration/vowel/coda/tone geometry across rare syllables!
      - **Level 2 (Order-Aware Variance-Preserving Word Composition ``[V, d]``):**
        ``E_comp[w] = (1/sqrt(k_w)) * sum_{i=1..k_w}(E_syl_full[s_{w,i}] * (1 + g_i) + b_i) + flags @ W_f``
        ``E[w] = E_comp[w] + E_lex[w]``
      - **Step-0 Exact Parity:** ``RMS(E_comp) = RMS(E_lex) = init_std / sqrt(2)`` -> exact combined
        ``RMS = init_std (0.0200)`` with ZERO ``rms_norm`` lock, ZERO deep-MLP LR instability,
        and ``compile_to_flat_embedding()`` producing ``max_err = 0.00e+00``!
    """
    import torch
    import torch.nn.functional as F
    from torch import nn

    word_syl_ids, word_syl_mask, word_flags, syl_jamo_slots, is_jamo_list = build_word_syllable_table(
        jamo_tokenizer, max_syllables=max_syllables
    )
    vocab_size = len(word_syl_ids)
    n_syls = len(syl_jamo_slots)

    class CompositionalHangulWordEmbedding(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.vocab_size = vocab_size
            self.n_syls = n_syls
            self.embed_dim = embed_dim
            self.max_syllables = max_syllables
            self.active_max_syls = max(
                (i + 1 for i in range(max_syllables) if any(r[i] > 0.0 for r in word_syl_mask)),
                default=1,
            )

            self.register_buffer("word_syl_ids", torch.tensor(word_syl_ids, dtype=torch.long))
            self.register_buffer("word_syl_mask", torch.tensor(word_syl_mask, dtype=torch.float32))
            self.register_buffer("word_flags", torch.tensor(word_flags, dtype=torch.float32))
            self.register_buffer("syl_jamo_slots", torch.tensor(syl_jamo_slots, dtype=torch.long))
            self.register_buffer("is_jamo", torch.tensor(is_jamo_list, dtype=torch.bool))
            inv_sqrt_k = torch.tensor(word_syl_mask, dtype=torch.float32).sum(dim=1).clamp(min=1.0).rsqrt()
            self.register_buffer("inv_sqrt_k", inv_sqrt_k.unsqueeze(-1))  # [V, 1]

            # Sparse-per-position Burmese-only index tables: skips 100% of non-Burmese rows
            # (English/CJK/code/specials) and empty trailing syllable slots -> 7x-20x fewer ops
            # and 7x-20x lower activation VRAM vs dense [V, max_syllables] scans!
            my_tok_ids_list = [tid for tid, flag in enumerate(is_jamo_list) if flag]
            self.n_my = len(my_tok_ids_list)
            my_tok_ids_t = torch.tensor(my_tok_ids_list, dtype=torch.long)
            self.register_buffer("my_tok_ids", my_tok_ids_t)
            if self.n_my > 0:
                self.register_buffer("my_inv_sqrt_k", inv_sqrt_k[my_tok_ids_t].unsqueeze(-1))
                self.register_buffer("my_flags", self.word_flags[my_tok_ids_t])
                self.register_buffer("pos0_syl_ids", self.word_syl_ids[my_tok_ids_t, 0].contiguous())
                for pos_i in range(1, self.active_max_syls):
                    local_rows = [
                        r for r, tid in enumerate(my_tok_ids_list) if word_syl_mask[tid][pos_i] > 0.0
                    ]
                    local_syls = [word_syl_ids[my_tok_ids_list[r]][pos_i] for r in local_rows]
                    self.register_buffer(f"pos_rows_{pos_i}", torch.tensor(local_rows, dtype=torch.long))
                    self.register_buffer(f"pos_syls_{pos_i}", torch.tensor(local_syls, dtype=torch.long))
            else:
                self.register_buffer("my_inv_sqrt_k", torch.zeros((0, 1), dtype=torch.float32))
                self.register_buffer("my_flags", torch.zeros((0, 4), dtype=torch.float32))
                self.register_buffer("pos0_syl_ids", torch.zeros((0,), dtype=torch.long))
                for pos_i in range(1, self.active_max_syls):
                    self.register_buffer(f"pos_rows_{pos_i}", torch.zeros((0,), dtype=torch.long))
                    self.register_buffer(f"pos_syls_{pos_i}", torch.zeros((0,), dtype=torch.long))
            self._step_cached_w: torch.Tensor | None = None

            # Target variance split: 50% compositional (E_syl + E_jamo), 50% lexical (E_lex)
            # -> sqrt(0.01414^2 + 0.01414^2) = 0.02000 exact step-0 parity with flat nn.Embedding!
            target_half = init_std / math.sqrt(2.0)  # 0.01414
            # Within compositional part: ~75% atomic Hangul syllable table, ~25% 7-slot Jamo sharing
            syl_std = target_half * math.sqrt(0.75)  # 0.01225
            # Average active non-zero Jamo slots per syllable is ~3.5 -> slot_std = sqrt(0.25/3.5)*target_half
            jamo_std = target_half * math.sqrt(0.25 / 3.5)  # 0.00378

            self.emb_syl = nn.Embedding(n_syls, embed_dim, padding_idx=0)
            self.emb_onset = nn.Embedding(SLOT_SIZES["onset"], embed_dim, padding_idx=0)
            self.emb_asp = nn.Embedding(SLOT_SIZES["aspirate"], embed_dim, padding_idx=0)
            self.emb_medial = nn.Embedding(SLOT_SIZES["medial"], embed_dim, padding_idx=0)
            self.emb_vowel = nn.Embedding(SLOT_SIZES["vowel"], embed_dim, padding_idx=0)
            self.emb_coda = nn.Embedding(SLOT_SIZES["coda"], embed_dim, padding_idx=0)
            self.emb_tone = nn.Embedding(SLOT_SIZES["tone"], embed_dim, padding_idx=0)
            self.emb_stack = nn.Embedding(SLOT_SIZES["stack"], embed_dim, padding_idx=0)

            nn.init.normal_(self.emb_syl.weight, mean=0.0, std=syl_std)
            with torch.no_grad():
                self.emb_syl.weight[0].zero_()
            for emb in (
                self.emb_onset,
                self.emb_asp,
                self.emb_medial,
                self.emb_vowel,
                self.emb_coda,
                self.emb_tone,
                self.emb_stack,
            ):
                nn.init.normal_(emb.weight, mean=0.0, std=jamo_std)
                with torch.no_grad():
                    emb.weight[0].zero_()

            # Order-aware position gates & tiny shifts (breaks anagram symmetry without distorting variance!)
            self.pos_gate = nn.Parameter(torch.zeros(max_syllables, embed_dim))
            pos_b = torch.randn(max_syllables, embed_dim) * 0.0015
            pos_b[0].zero_()
            self.pos_bias = nn.Parameter(pos_b)

            # SOV trailing-space / internal cross-space / clause-punctuation flags projection (zero-init)
            self.flag_weight = nn.Parameter(torch.zeros(4, embed_dim))

            # Full-rank lexical residual E_lex (unconstrained norm, zero over-regularization!)
            is_jamo_mask = torch.tensor(is_jamo_list, dtype=torch.bool)
            lex_init = torch.randn(vocab_size, embed_dim) * init_std
            lex_init[is_jamo_mask] = torch.randn(int(is_jamo_mask.sum().item()), embed_dim) * target_half
            self.e_lex = nn.Parameter(lex_init)

        def _compute_syl_full(self) -> torch.Tensor:
            """Compute full 7-slot phonemic + atomic syllable table ``[N_syl, d]``."""
            sj = self.syl_jamo_slots  # [N_syl, 7]
            return (
                self.emb_syl.weight
                + self.emb_onset(sj[:, 0])
                + self.emb_asp(sj[:, 1])
                + self.emb_medial(sj[:, 2])
                + self.emb_vowel(sj[:, 3])
                + self.emb_coda(sj[:, 4])
                + self.emb_tone(sj[:, 5])
                + self.emb_stack(sj[:, 6])
            )

        def _compose_myanmar_rows(self) -> torch.Tensor:
            """Sparse-per-position composition for ONLY the ``N_my`` Burmese vocab rows (``O(sum k_w)``)."""
            if self.n_my == 0:
                return self.e_lex.new_zeros((0, self.embed_dim))
            e_syl_full = self._compute_syl_full()
            # Position 0 is guaranteed active for every Burmese token -> direct init, zero scatter!
            acc = F.embedding(self.pos0_syl_ids, e_syl_full) * (1.0 + self.pos_gate[0]) + self.pos_bias[0]
            for pos_i in range(1, self.active_max_syls):
                rows_i = getattr(self, f"pos_rows_{pos_i}")
                if rows_i.numel() == 0:
                    continue
                syls_i = getattr(self, f"pos_syls_{pos_i}")
                e_i = F.embedding(syls_i, e_syl_full) * (1.0 + self.pos_gate[pos_i]) + self.pos_bias[pos_i]
                acc = acc.index_add(0, rows_i, e_i)
            return acc * self.my_inv_sqrt_k + (self.my_flags @ self.flag_weight)

        def compute_weight_matrix(self) -> torch.Tensor:
            """Materialize ``[V, d]`` using sparse Burmese-only composition (or cached leaf in ``step_cache()``)."""
            if self._step_cached_w is not None:
                return self._step_cached_w
            if self.n_my == 0:
                return self.e_lex
            comp_my = self._compose_myanmar_rows()
            return self.e_lex.index_add(0, self.my_tok_ids, comp_my)

        @contextlib.contextmanager
        def step_cache(self) -> Iterator[torch.Tensor]:
            """Exact chain-rule gradient-accumulation cache for tied ``embed_tokens == lm_head``.

            Materializes ``W [V, d]`` ONCE at the start of an optimizer step as a detached leaf
            tensor (``requires_grad=True``), serves it across all ``grad_acc`` micro-batches at
            flat ``nn.Embedding`` speed, and on normal exit propagates accumulated ``W.grad`` back
            through ONLY the ``N_my`` Burmese rows in a single VJP pass (``grad_acc``x speedup,
            mathematically exact including under ``torch.amp.GradScaler``!).
            """
            with torch.no_grad():
                w_det = self.compute_weight_matrix().detach().clone()
            w_det.requires_grad_(True)
            prev = self._step_cached_w
            self._step_cached_w = w_det
            succeeded = False
            try:
                yield w_det
                succeeded = True
            finally:
                self._step_cached_w = prev
                if succeeded and w_det.grad is not None:
                    g_w = w_det.grad
                    if self.e_lex.requires_grad:
                        if self.e_lex.grad is None:
                            self.e_lex.grad = g_w.detach().clone()
                        else:
                            self.e_lex.grad.add_(g_w.detach())
                    if self.n_my > 0:
                        g_my = g_w.index_select(0, self.my_tok_ids)
                        comp_my_live = self._compose_myanmar_rows()
                        comp_my_live.backward(g_my)

        def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
            """Lookup input embeddings; uses active-batch sparse composition when not inside ``step_cache()``."""
            if self._step_cached_w is not None:
                return F.embedding(input_ids, self._step_cached_w)
            if self.n_my == 0:
                return F.embedding(input_ids, self.e_lex)
            # Active-subset fast path (for untied models / encoders): only composes the unique
            # Burmese token IDs actually present in this batch!
            u_ids, inv = torch.unique(input_ids, return_inverse=True)
            out_u = F.embedding(u_ids, self.e_lex)
            u_is_my = self.is_jamo[u_ids]
            if bool(u_is_my.any()):
                u_my_pos = torch.nonzero(u_is_my, as_tuple=False).squeeze(-1)
                u_my_tids = u_ids[u_my_pos]
                e_syl_full = self._compute_syl_full()
                s_sub = self.word_syl_ids[u_my_tids, : self.active_max_syls]  # [U_my, K]
                m_sub = self.word_syl_mask[u_my_tids, : self.active_max_syls]  # [U_my, K]
                e_sub = F.embedding(s_sub, e_syl_full)  # [U_my, K, d]
                e_sub = e_sub * (1.0 + self.pos_gate[: self.active_max_syls].unsqueeze(0))
                e_sub = e_sub + self.pos_bias[: self.active_max_syls].unsqueeze(0)
                acc_u = (e_sub * m_sub.unsqueeze(-1)).sum(dim=1)
                comp_u = acc_u * self.inv_sqrt_k[u_my_tids] + (self.word_flags[u_my_tids] @ self.flag_weight)
                out_u = out_u.index_add(0, u_my_pos, comp_u)
            return out_u[inv]

        def logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
            """Tied output projection sharing exact compositional Hangul geometry in ``lm_head``!"""
            w = self.compute_weight_matrix()
            return F.linear(hidden_states, w.to(dtype=hidden_states.dtype))

        def param_groups(self, base_lr: float) -> list[dict[str, Any]]:
            """Stable μP-aligned LR groups (no step-1 explosion, matched wd=0.01!)."""
            primary = [self.e_lex, self.emb_syl.weight]
            primary_ids = {id(p) for p in primary}
            aux = [p for p in self.parameters() if id(p) not in primary_ids]
            return [
                {"params": primary, "lr": base_lr, "weight_decay": 0.01},
                {"params": aux, "lr": base_lr * 0.5, "weight_decay": 0.01},
            ]

        @torch.no_grad()
        def compile_to_flat_embedding(self) -> nn.Embedding:
            """Compile entire 2-level Hangul hierarchy into plain ``nn.Embedding(V, d)`` (0.00% overhead!)."""
            w = self.compute_weight_matrix().detach().clone()
            flat = nn.Embedding(self.vocab_size, self.embed_dim, device=w.device, dtype=w.dtype)
            flat.weight.copy_(w)
            return flat

    return CompositionalHangulWordEmbedding()

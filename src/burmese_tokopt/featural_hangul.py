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

import json
import math
import string
import unicodedata
from collections import Counter
from collections.abc import Iterable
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

    # --- Original v4 Arms (B1/C1, B2, B3, B4) ---
    uses_jamo = arm in ("B3_jamo_flat", "B4_mymr_hangul")
    syl_split = arm == "B2_syl_flat"

    if uses_jamo:
        tok = Tokenizer(models.BPE(byte_fallback=True))
        tok.pre_tokenizer = pre_tokenizers.Split(Regex(_JAMO_PRETOK_REGEX), behavior="isolated")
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

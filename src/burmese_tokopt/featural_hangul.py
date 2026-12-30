"""4-Arm Controlled Tokenizers & Compile-Away Featural Hangul Embeddings (Mymr-Jamo).

Implements the exact 4-arm controlled scaling-law suite (identical vocab size ``V = 4,096``,
matched training UTF-8 bytes, and identical inference architecture):

- ``B1_utf8_bpe``: Standard ByteLevel BPE on raw NFC UTF-8 with Qwen3.5 ``[\\p{L}\\p{M}]+`` regex.
- ``B2_syl_flat``: Orthographic syllable-bounded ByteLevel BPE with flat ``nn.Embedding``.
- ``B3_jamo_flat``: Lossless ``Mymr-Jamo`` phonemic BPE (zero ``<unk>``, 100% UTF-8 round-trip)
  with flat ``nn.Embedding``.
- ``B4_mymr_hangul``: ``B3`` + **Compile-Away Featural Hangul Embeddings**::

      E(u) = Pool_s(MLP_Jamo(onset_s, asp_s, medial_s, vowel_s, coda_s, tone_s, stack_s) + P_s)
             + E_lex[u]

  After training, ``compile_to_flat_embedding()`` collapses ``E(u)`` into a standard ``[V, d]``
  ``nn.Embedding`` / tied ``lm_head`` matrix with **0.00% runtime overhead**!
"""

from __future__ import annotations

import json
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from burmese_tokopt.mymr_jamo import (
    _ESC_CHAR,
    _JAMO_DEC,
    SLOT_SIZES,
    extract_token_jamo_features,
    jamo_decode,
    jamo_encode,
)
from burmese_tokopt.sylbreak import segment_syllables
from burmese_tokopt.tokenizer_surgery import QWEN35_PRETOKENIZER_REGEX

SPECIAL_TOKENS: tuple[str, ...] = ("<|pad|>", "<|bos|>", "<|eos|>")

# Pre-tokenizer regex for Mymr-Jamo streams:
# Matches contiguous multi-syllable Burmese Jamo runs (analogous to [\p{L}\p{M}]+ in B1!)
# so BPE first merges phonemic Jamo into atomic syllables and then into multi-syllable words
# while never crossing whitespace, digits, punctuation, or English tokens!
_JAMO_MAX_CHAR = chr(0xE000 + len(_JAMO_DEC))
_JAMO_PRETOK_REGEX = (
    rf" ?[\uE001-{_JAMO_MAX_CHAR}]+"
    rf"|{_ESC_CHAR}."
    r"|(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
_ALL_JAMO_CHARS: list[str] = [_ESC_CHAR, *sorted(_JAMO_DEC.keys())]


@dataclass(slots=True)
class ControlledArmTokenizer:
    """Unified wrapper over HF ``tokenizers.Tokenizer`` supporting B1/B2/B3/B4 arms transparently."""

    arm: str
    raw_tokenizer: Any
    uses_jamo: bool = False
    syllable_pre_split: bool = False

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
        nfc = unicodedata.normalize("NFC", text)
        if self.uses_jamo:
            return jamo_encode(nfc)
        return nfc

    def encode(self, text: str) -> list[int]:
        if self.syllable_pre_split and not self.uses_jamo:
            # Encode each orthographic syllable span independently so B2 never splits mid-syllable
            # during training OR inference (100% lossless concatenation!).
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
        if self.uses_jamo:
            return jamo_decode(raw)
        return raw

    def save(self, out_dir: Path) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        self.raw_tokenizer.save(str(out_dir / "tokenizer.json"))
        meta = {
            "arm": self.arm,
            "uses_jamo": self.uses_jamo,
            "syllable_pre_split": self.syllable_pre_split,
            "vocab_size": self.vocab_size,
        }
        (out_dir / "arm_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, in_dir: Path) -> ControlledArmTokenizer:
        from tokenizers import Tokenizer

        meta = json.loads((in_dir / "arm_meta.json").read_text(encoding="utf-8"))
        tok = Tokenizer.from_file(str(in_dir / "tokenizer.json"))
        return cls(
            arm=str(meta["arm"]),
            raw_tokenizer=tok,
            uses_jamo=bool(meta["uses_jamo"]),
            syllable_pre_split=bool(meta["syllable_pre_split"]),
        )


def train_arm_tokenizer(
    arm: str,
    corpus: Iterable[str],
    *,
    vocab_size: int = 4096,
    min_frequency: int = 2,
) -> ControlledArmTokenizer:
    """Train one of the 4 controlled scaling-law tokenizers at identical ``vocab_size``.

    Supported ``arm`` values:
      - ``"B1_utf8_bpe"``: Raw NFC UTF-8 ByteLevel BPE with Qwen3.5 ``[\\p{L}\\p{M}]+`` regex.
      - ``"B2_syl_flat"``: Syllable-bounded ByteLevel BPE (every syllable span pre-isolated).
      - ``"B3_jamo_flat"`` / ``"B4_mymr_hangul"``: Lossless ``Mymr-Jamo`` phonemic ByteLevel BPE
        (single-syllable Jamo units + space-prefixed syllable merges, 0% ``<unk>``).
    """
    from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, trainers

    uses_jamo = arm in ("B3_jamo_flat", "B4_mymr_hangul")
    syl_split = arm == "B2_syl_flat"

    if uses_jamo:
        # Atomic character-level Jamo BPE with byte_fallback=True (Llama 3 / Gemma 3 style):
        # Every Jamo primitive is 1 atomic symbol at step 0 (ZERO merges wasted on 3-byte UTF-8!),
        # and <0x00>..<0xFF> byte fallback guarantees 100.000% zero-<unk> UTF-8 coverage!
        tok = Tokenizer(models.BPE(byte_fallback=True))
        tok.pre_tokenizer = pre_tokenizers.Split(Regex(_JAMO_PRETOK_REGEX), behavior="isolated")
        tok.decoder = decoders.Sequence([decoders.ByteFallback(), decoders.Fuse()])
        byte_tokens = [f"<0x{b:02X}>" for b in range(256)]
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
    """Precompute the deterministic ``[V, max_syllables, 7]`` featural Jamo slot table for ``B4``.

    Returns:
      - ``slot_ids``: ``[V, max_syllables, 7]`` integer slot indices ``(onset, asp, medial, vowel, coda, tone, stack)``
      - ``syl_mask``: ``[V, max_syllables]`` float mask (1.0 for active syllables, 0.0 for pad)
      - ``is_jamo_tok``: ``[V]`` boolean mask (True iff token decodes to at least one valid Jamo feature)
    """
    assert jamo_tokenizer.uses_jamo, "Featural table requires a Mymr-Jamo tokenizer (B3/B4)."
    v_size = jamo_tokenizer.vocab_size
    raw_tok = jamo_tokenizer.raw_tokenizer

    slot_table: list[list[list[int]]] = []
    mask_table: list[list[float]] = []
    is_jamo: list[bool] = []

    for tid in range(v_size):
        tok_str = raw_tok.id_to_token(tid)
        if tok_str is None or tok_str in SPECIAL_TOKENS or (tok_str.startswith("<0x") and tok_str.endswith(">")):
            decoded_jamo = ""
        else:
            decoded_jamo = tok_str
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
    max_syllables: int = 4,
    init_std: float = 0.02,
) -> Any:
    """Instantiate the PyTorch Compile-Away Featural Hangul Embedding module (``MLP_Jamo + E_lex``).

    During training:
      - Every Burmese Jamo/syllable token ``u`` computes::

            h_s = MLP_Jamo(concat(E_onset, E_asp, E_medial, E_vowel, E_coda, E_tone, E_stack))
            E_feat(u) = mean_s(h_s + P_s)
            E(u) = E_feat(u) + E_lex[u]

        where ``E_lex[u]`` is zero-initialized for Burmese tokens (forcing featural sharing first!)
        and normally initialized for non-Myanmar/ASCII/special tokens (where ``is_jamo[u] == False``).
    After training:
      - Calling ``mod.compile_to_flat_embedding()`` returns a standard ``torch.nn.Embedding(V, d)``
        whose outputs are **100% mathematically identical (atol=1e-6) with 0.00% inference overhead!**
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

            # Static precomputed featural slot table [V, S, 7] & mask [V, S]
            self.register_buffer("slot_ids", torch.tensor(slot_table, dtype=torch.long))
            self.register_buffer("syl_mask", torch.tensor(mask_table, dtype=torch.float32))
            self.register_buffer("is_jamo", torch.tensor(is_jamo_list, dtype=torch.bool))

            # 7 compact Hangul-style Jamo primitive tables (padding_idx=0 -> zero vector)
            self.emb_onset = nn.Embedding(SLOT_SIZES["onset"], slot_dim, padding_idx=0)
            self.emb_asp = nn.Embedding(SLOT_SIZES["aspirate"], slot_dim, padding_idx=0)
            self.emb_medial = nn.Embedding(SLOT_SIZES["medial"], slot_dim, padding_idx=0)
            self.emb_vowel = nn.Embedding(SLOT_SIZES["vowel"], slot_dim, padding_idx=0)
            self.emb_coda = nn.Embedding(SLOT_SIZES["coda"], slot_dim, padding_idx=0)
            self.emb_tone = nn.Embedding(SLOT_SIZES["tone"], slot_dim, padding_idx=0)
            self.emb_stack = nn.Embedding(SLOT_SIZES["stack"], slot_dim, padding_idx=0)

            # Positional embeddings across syllables 0..max_syllables-1 (pos 0 zero-anchored so
            # single-syllable tokens get ZERO rank-1 bias while multi-syllable order breaks anagrams!)
            pos_init = torch.randn(max_syllables, embed_dim) * 0.15
            pos_init[0].zero_()
            self.syl_pos_emb = nn.Parameter(pos_init)

            # Non-linear slot interaction MLP: LayerNorm after SiLU eliminates positive-mean rank-1
            # collapse across unrelated syllables while keeping crisp non-saturating gradients!
            self.mlp = nn.Sequential(
                nn.Linear(7 * slot_dim, embed_dim, bias=False),
                nn.SiLU(),
                nn.LayerNorm(embed_dim, elementwise_affine=False),
                nn.Linear(embed_dim, embed_dim, bias=False),
            )
            # Matched step-0 RMS scale == init_std (0.02) so B4 matches B1/B2/B3 logit variance!
            self.feat_scale = nn.Parameter(torch.tensor(init_std))

            # Full-rank lexical residual E_lex:
            #   - Non-Myanmar / ASCII / special tokens: standard N(0, init_std)
            #   - Burmese Jamo tokens: ZERO-initialized so featural sharing dominates early training!
            lex_init = torch.randn(vocab_size, embed_dim) * init_std
            lex_init[torch.tensor(is_jamo_list, dtype=torch.bool)] = 0.0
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
                # Unit-variance slot embeddings ensure strong, diverse MLP_Jamo pre-norm features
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
            h = self.mlp(cat) + self.syl_pos_emb.unsqueeze(0)  # [V, S, d]
            m = self.syl_mask.unsqueeze(-1)  # [V, S, 1]
            denom = m.sum(dim=1).clamp(min=1.0)
            pooled = (h * m).sum(dim=1) / denom  # [V, d]
            # Normalize featural output cleanly to embedding scale, zero out non-Jamo rows
            pooled = F.rms_norm(pooled, (self.embed_dim,)) * self.feat_scale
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
            """Return optimizer param groups (stronger weight decay on ``e_lex`` so MLP_Jamo generalizes!)."""
            jamo_params = [p for n, p in self.named_parameters() if n != "e_lex"]
            return [
                {"params": jamo_params, "lr": base_lr * 2.0, "weight_decay": 0.01},
                {"params": [self.e_lex], "lr": base_lr, "weight_decay": 0.05},
            ]

        @torch.no_grad()
        def compile_to_flat_embedding(self) -> nn.Embedding:
            """Compile away ``MLP_Jamo`` into a standard ``nn.Embedding(V, d)`` (0.00% inference overhead!)."""
            w = self.compute_weight_matrix().detach().clone()
            flat = nn.Embedding(self.vocab_size, self.embed_dim, device=w.device, dtype=w.dtype)
            flat.weight.copy_(w)
            return flat

    return FeaturalHangulEmbedding()

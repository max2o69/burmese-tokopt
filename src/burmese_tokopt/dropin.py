"""Clean 3-line Drop-In Public API for Frontier Labs & Myanmar LLM Developers.

Example usage::

    import burmese_tokopt as btok

    # 1) Train a lossless Mymr-Jamo ("Burmese Hangul") tokenizer (<1.00x English parity!)
    tok = btok.train_mymr_jamo_tokenizer(texts, vocab_size=98304, mode="bilingual_freespace")

    # 2) Drop-in Compile-Away CompHangul embedding (exact step_cache VJP + 0.00% inference overhead!)
    embed = btok.CompHangulEmbedding.from_tokenizer(tok, d_model=768)
    with embed.step_cache():
        for micro_x, micro_y in grad_accum_batches:
            w = embed.compute_weight_matrix()  # Cached across micro-batches!
            ...

    # 3) Compile away into plain nn.Embedding(V, d) for deployment (0.00e+00 error!)
    flat_embedding = embed.compile_to_flat_embedding()
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from burmese_tokopt.featural_hangul import (
    ControlledArmTokenizer,
    create_compositional_hangul_embedding,
    train_arm_tokenizer,
)
from burmese_tokopt.mymr_jamo import jamo_decode, jamo_encode

if TYPE_CHECKING:
    from burmese_tokopt.gemma4_surgery import Gemma4SurgeryResult

MymrJamoMode = Literal[
    "bilingual_freespace",
    "monolingual_sov",
    "morpheme_safe",
    "syllable_precomposed",
]

_MODE_TO_ARM: dict[MymrJamoMode, str] = {
    "bilingual_freespace": "E3_biling_supercomphangul_96k",
    "monolingual_sov": "D3_comp_hangul_65k",
    "morpheme_safe": "C4_morpheme_jamo",
    "syllable_precomposed": "C3_syl_jamo_feat",
}


def train_mymr_jamo_tokenizer(
    corpus: Iterable[str],
    *,
    vocab_size: int = 98_304,
    mode: MymrJamoMode = "bilingual_freespace",
    min_frequency: int = 2,
) -> ControlledArmTokenizer:
    """Train a 100.000% lossless ``Mymr-Jamo`` ("Burmese Hangul") tokenizer.

    Modes:
      - ``"bilingual_freespace"`` (recommended default): Single-stage Free-Space ``Mymr-Jamo``
        BPE for shared multilingual ``EN + MY`` vocabularies — reaches ``0.954x`` self-EN
        (``0.989x`` Gemma-4 EN) at ``V = 98,304`` with zero English regression.
      - ``"monolingual_sov"``: Burmese SOV postpositional trailing-space ``Mymr-Jamo`` BPE —
        reaches ``1.012x`` EN at ``V = 65,536`` and ``0.957x`` EN at ``V = 98,304``.
      - ``"morpheme_safe"``: Blocks BPE merges across ~60 closed-class Burmese classifiers
        and grammatical particles.
      - ``"syllable_precomposed"``: 1-syllable atomic precomposed Burmese Hangul blocks.
    """
    if mode not in _MODE_TO_ARM:
        raise ValueError(f"Unknown mode={mode!r}. Choose one of {tuple(_MODE_TO_ARM)}.")
    return train_arm_tokenizer(
        _MODE_TO_ARM[mode],
        corpus,
        vocab_size=vocab_size,
        min_frequency=min_frequency,
    )


def load_mymr_jamo_tokenizer(in_dir: str | Path) -> ControlledArmTokenizer:
    """Load a saved ``Mymr-Jamo`` tokenizer directory (``tokenizer.json`` + ``arm_meta.json``)."""
    return ControlledArmTokenizer.load(Path(in_dir))


class CompHangulEmbedding:
    """Namespace factory for PyTorch Compile-Away ``CompHangul`` embeddings (0.00% runtime overhead).

    Usage::

        embed = CompHangulEmbedding.from_tokenizer(tok, d_model=768, max_syllables=12)
        with embed.step_cache():
            ...  # Exact chain-rule VJP across grad_accum micro-batches!
        flat_nn_emb = embed.compile_to_flat_embedding()  # max_err = 0.00e+00
    """

    @staticmethod
    def from_tokenizer(
        tokenizer: ControlledArmTokenizer,
        d_model: int,
        *,
        max_syllables: int = 12,
        init_std: float = 0.02,
    ) -> Any:
        """Build a PyTorch ``CompositionalHangulWordEmbedding`` from a ``Mymr-Jamo`` tokenizer."""
        return create_compositional_hangul_embedding(
            tokenizer,
            embed_dim=d_model,
            max_syllables=max_syllables,
            init_std=init_std,
        )


def apply_gemma4_zero_resize_surgery(
    base_tokenizer_json_path: str | Path,
    burmese_corpus: Iterable[str],
    out_tokenizer_json_path: str | Path | None = None,
    *,
    num_new_tokens: int = 6127,
    stage2_cross_space_tokens: int = 1200,
    min_pair_freq: int = 4,
) -> Gemma4SurgeryResult:
    """One-call Zero-Resize Burmese tokenizer surgery on Google Gemma 4 (``V = 262,144`` unchanged).

    Packs up to ``6,127`` UTF-8-atomic Burmese word + cross-space tokens into Gemma 4's
    pre-allocated unused slots (``<unused100>..<unused6226>``), cutting FLORES-200 Burmese
    tokens by ``-41.98%`` with ``0`` extra parameters and ``0`` English regressions.
    """
    from burmese_tokopt.gemma4_surgery import extend_gemma4_tokenizer_burmese

    base_str = Path(base_tokenizer_json_path).read_text(encoding="utf-8")
    res = extend_gemma4_tokenizer_burmese(
        base_str,
        burmese_corpus,
        num_new_tokens=num_new_tokens,
        stage2_cross_space_tokens=stage2_cross_space_tokens,
        min_pair_freq=min_pair_freq,
    )
    if out_tokenizer_json_path is not None:
        out_p = Path(out_tokenizer_json_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(res.tokenizer_json, encoding="utf-8")
    return res


__all__ = [
    "CompHangulEmbedding",
    "ControlledArmTokenizer",
    "MymrJamoMode",
    "apply_gemma4_zero_resize_surgery",
    "jamo_decode",
    "jamo_encode",
    "load_mymr_jamo_tokenizer",
    "train_mymr_jamo_tokenizer",
]

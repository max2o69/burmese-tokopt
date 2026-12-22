"""Safe NACHOS/FVT embedding initialization, selective gradient masking, and BPB evaluation (v2).

Explicitly handles Qwen3's hidden padding embedding rows (e.g., ``151,665..151,935`` on
``Qwen3-0.6B-Base``) so every newly added Burmese token ID from ``first_new_token_id`` up
to ``extended_vocab_size - 1`` receives sub-token mean initialization, preserves exact
``embed_tokens`` / ``lm_head`` weight tying, and freezes all original embedding rows via a
zero-overhead backward gradient mask.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class InitSummary:
    """Audit summary for embedding resize and NACHOS sub-token mean initialization."""

    old_embedding_rows: int
    new_embedding_rows: int
    first_new_token_id: int
    extended_vocab_size: int
    initialized_count: int
    mean_subtokens_per_new_token: float
    weights_tied: bool


@dataclass(frozen=True, slots=True)
class BPBResult:
    """Cross-tokenizer-fair Bits-per-Byte (BPB) language modeling evaluation."""

    bpb: float
    total_nll_bits: float
    total_utf8_bytes: int
    total_tokens: int
    bytes_per_token: float


def compute_subtoken_mean_vectors(
    base_weight: Any,
    base_tokenizer: Any,
    extended_tokenizer: Any,
    *,
    first_new_token_id: int,
    extended_vocab_size: int,
) -> tuple[dict[int, Any], float]:
    """Compute NACHOS / FVT sub-token arithmetic mean vectors for every newly added token ID.

    Reads exclusively from ``base_weight`` (a frozen tensor snapshot) so initializing earlier
    IDs never pollutes later IDs, and explicitly covers IDs that occupy pre-existing padding
    rows (e.g., Qwen3's ``151,665..151,935``).
    """
    import torch

    with torch.no_grad():
        global_mean = base_weight[:first_new_token_id].float().mean(dim=0)
        ext_vocab = extended_tokenizer.get_vocab(with_added_tokens=False)
        id_to_tok = {tid: tok for tok, tid in ext_vocab.items() if first_new_token_id <= tid < extended_vocab_size}

        vectors: dict[int, Any] = {}
        total_subtokens = 0

        for tid in range(first_new_token_id, extended_vocab_size):
            tok_str = id_to_tok.get(tid)
            if tok_str is None:
                vectors[tid] = global_mean.clone()
                continue
            surface = extended_tokenizer.decoder.decode([tok_str])
            sub_ids = [
                sid
                for sid in base_tokenizer.encode(surface, add_special_tokens=False).ids
                if 0 <= sid < first_new_token_id
            ]
            if sub_ids:
                total_subtokens += len(sub_ids)
                vec = base_weight[sub_ids].float().mean(dim=0)
            else:
                vec = global_mean.clone()
            vectors[tid] = vec

        avg_subs = (total_subtokens / len(vectors)) if vectors else 0.0
        return vectors, avg_subs


def resize_and_init_tied_embeddings(
    model: Any,
    base_tokenizer: Any,
    extended_tokenizer: Any,
    *,
    first_new_token_id: int,
    extended_vocab_size: int,
    pad_to_multiple_of: int = 64,
) -> InitSummary:
    """Resize model embeddings cleanly, initialize ALL new Burmese IDs, and verify tying."""
    import torch

    in_emb = model.get_input_embeddings()
    old_rows = int(in_emb.weight.shape[0])
    # Snapshot original weights BEFORE resizing or touching any padding row
    orig_snapshot = in_emb.weight.detach().clone().cpu()

    vectors, avg_subs = compute_subtoken_mean_vectors(
        orig_snapshot,
        base_tokenizer,
        extended_tokenizer,
        first_new_token_id=first_new_token_id,
        extended_vocab_size=extended_vocab_size,
    )

    model.resize_token_embeddings(extended_vocab_size, pad_to_multiple_of=pad_to_multiple_of)
    if getattr(model.config, "tie_word_embeddings", False) and hasattr(model, "tie_weights"):
        model.tie_weights()

    new_in_emb = model.get_input_embeddings()
    new_out_emb = model.get_output_embeddings()
    new_rows = int(new_in_emb.weight.shape[0])
    tied = bool(
        new_out_emb is not None
        and new_in_emb.weight.data_ptr() == new_out_emb.weight.data_ptr()
    )

    with torch.no_grad():
        target_dtype = new_in_emb.weight.dtype
        target_device = new_in_emb.weight.device
        for tid, vec in vectors.items():
            cast_vec = vec.to(device=target_device, dtype=target_dtype)
            new_in_emb.weight[tid].copy_(cast_vec)
            if not tied and new_out_emb is not None:
                new_out_emb.weight[tid].copy_(cast_vec)

    return InitSummary(
        old_embedding_rows=old_rows,
        new_embedding_rows=new_rows,
        first_new_token_id=first_new_token_id,
        extended_vocab_size=extended_vocab_size,
        initialized_count=len(vectors),
        mean_subtokens_per_new_token=avg_subs,
        weights_tied=tied,
    )


def register_new_token_grad_mask(
    embedding_weight: Any,
    *,
    first_new_token_id: int,
    extended_vocab_size: int,
) -> Any:
    """Register a backward hook that zeroes gradients on original rows ``0..first_new_token_id-1``
    and unused tail padding rows ``>= extended_vocab_size``, training ONLY newly added Burmese IDs.
    """
    import torch

    vocab_rows = int(embedding_weight.shape[0])
    mask = torch.zeros((vocab_rows, 1), dtype=embedding_weight.dtype, device=embedding_weight.device)
    mask[first_new_token_id:extended_vocab_size] = 1.0

    def _mask_hook(grad: Any) -> Any:
        return grad * mask.to(device=grad.device, dtype=grad.dtype)

    return embedding_weight.register_hook(_mask_hook)


def evaluate_bpb(
    model: Any,
    raw_tokenizer: Any,
    texts: list[str],
    *,
    max_length: int = 512,
    batch_size: int = 8,
    bos_or_eos_id: int | None = None,
) -> BPBResult:
    """Compute deterministic-tokenization Bits-per-Byte (BPB) across a corpus of texts.

    BPB = (-sum log2 p(t_i | t_<i)) / total_utf8_bytes

    Note: Because ``UTF8(x)`` is fixed for a normalized text ``x``, BPB is directly
    comparable across models with completely different tokenizers.
    """
    import torch
    import torch.nn.functional as F

    model.eval()
    device = next(model.parameters()).device
    pad_id = bos_or_eos_id if bos_or_eos_id is not None else 0

    encoded_items: list[tuple[list[int], int]] = []
    for text in texts:
        if not text:
            continue
        ids = raw_tokenizer.encode(text, add_special_tokens=False).ids
        if len(ids) < 2:
            continue
        if len(ids) > max_length:
            ids = ids[:max_length]
            # Use exact UTF-8 byte count of the evaluated prefix so BPB stays exact
            eval_surface = raw_tokenizer.decode(ids, skip_special_tokens=False)
            n_bytes = len(eval_surface.encode("utf-8"))
        else:
            n_bytes = len(text.encode("utf-8"))
        if n_bytes > 0:
            encoded_items.append((ids, n_bytes))

    total_nll_nats = 0.0
    total_bytes = 0
    total_tokens = 0

    with torch.inference_mode():
        for i in range(0, len(encoded_items), batch_size):
            batch = encoded_items[i : i + batch_size]
            max_len = max(len(ids) for ids, _ in batch)
            input_ids = torch.full((len(batch), max_len), pad_id, dtype=torch.long, device=device)
            attn_mask = torch.zeros((len(batch), max_len), dtype=torch.long, device=device)

            for r, (ids, n_bytes) in enumerate(batch):
                L = len(ids)
                input_ids[r, :L] = torch.tensor(ids, dtype=torch.long, device=device)
                attn_mask[r, :L] = 1
                total_bytes += n_bytes
                total_tokens += L

            logits = model(input_ids=input_ids, attention_mask=attn_mask).logits
            shift_logits = logits[:, :-1, :].float()
            shift_labels = input_ids[:, 1:]
            shift_mask = attn_mask[:, 1:].float()

            per_tok_loss = F.cross_entropy(
                shift_logits.reshape(-1, shift_logits.size(-1)),
                shift_labels.reshape(-1),
                reduction="none",
            ).reshape(shift_labels.shape)

            total_nll_nats += float((per_tok_loss * shift_mask).sum().item())

    total_nll_bits = total_nll_nats / math.log(2.0)
    bpb = (total_nll_bits / total_bytes) if total_bytes > 0 else float("inf")
    bpt = (total_bytes / total_tokens) if total_tokens > 0 else 0.0

    return BPBResult(
        bpb=bpb,
        total_nll_bits=total_nll_bits,
        total_utf8_bytes=total_bytes,
        total_tokens=total_tokens,
        bytes_per_token=bpt,
    )

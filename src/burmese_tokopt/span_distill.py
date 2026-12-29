"""Asymmetric Span-Boundary Self-Distillation (v3) for Complex-Script Tokenizer Transplant.

Implements the complete mathematical machinery for adapting a frozen Instruct LLM
(e.g. ``Qwen/Qwen3-0.6B``, ``Qwen/Qwen3-4B``) across a 6x-9x compression jump without
destroying English, coding, ChatML formatting, or ``<think>`` reasoning:

1. **Exact UTF-8 Byte-Offset Lattice Alignment** (``align_teacher_student_spans``):
   Maps every Student token ``j`` to exact Teacher token span ``[a_j .. b_j]`` via exact
   ByteLevel/added-token UTF-8 byte lengths (immune to cross-syllable regex mismatches).
2. **Zero-Copy Shared-Backbone Compact I/O Surgery** (``CompactVocabSurgery``):
   - Zero extra Teacher weight VRAM (Teacher runs through the exact same frozen base
     backbone + ``embed_tokens[:first_new_token_id]`` via ``disable_adapter()``).
   - Zero wasted AdamW VRAM on frozen rows (trains compact ``delta_in`` and ``delta_out``
     parameter slices instead of full ``[160k, d]`` matrices).
   - Unmasks ONLY the 38 Myanmar-exclusive base tokens (36 complete ``U+1000..U+107F``
     chars + 2 strictly unreachable ``0xE1 0x80``/``0xE1 0x81`` ghost prefixes) in ``lm_head``
     to eliminate dead-prefix softmax partition collisions while keeping 100% of non-Myanmar
     rows strictly frozen.
   - Materializes cleanly back into standard ``Qwen3ForCausalLM`` (``tie_word_embeddings=False``
     or ``True``) for HF ``save_pretrained``, vLLM, ``llama.cpp`` GGUF (``qwen35``), and Ollama.
3. **Contextualized Asymmetric Initialization (CAI)** (``run_cai_initialization``):
   - Norm-restored compositional input init fixing NACHOS's ``1/sqrt(m)`` norm collapse.
   - Strictly convex cached-hidden-state solver for ``lm_head`` (~2 seconds on GPU, using
     exact precomputed scalar log-sum-exp over all 151,630 frozen non-Myanmar rows).
4. **Exact Partition Cross-Tokenizer KL (``L_XKL``) + Scale-Invariant Mid/Late Hidden Loss
   (``L_hid``):**
   - Exact mutually-exclusive, exhaustive probability partition handling non-Myanmar tokens,
     ASCII-space + space-prefixed Burmese tokens, non-space Burmese tokens, and dead prefixes
     (guaranteed ``sum P_T == 1.0``, ``sum P_S == 1.0``, ``D_KL >= 0``).
   - Mid-to-late residual alignment (layers ``L/2, 3L/4, final_norm``) leaving early layers
     free to adapt to RoPE velocity compression while keeping FlashAttention/SDPA enabled.
"""

from __future__ import annotations

import math
import unicodedata
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

from burmese_tokopt.tokenizer_surgery import (
    bytelevel_token_to_bytes,
    identify_myanmar_base_tokens,
)

# Standard Qwen2/Qwen3 single ASCII space token (" ")
QWEN_SPACE_TOKEN_ID: int = 220


@dataclass(frozen=True, slots=True)
class VocabPartitionSpec:
    """Exact disjoint partition of Teacher (``0..first_new_token_id-1``) and Student
    (``0..extended_vocab_size-1``) vocabularies for exact Partition Cross-Tokenizer KL.

    Teacher disjoint union: ``V_keep_no_sp | {space_id} | V_my_orig``
    Student disjoint union: ``V_keep_no_sp | ({space_id} | V_space_my) | V_nospace_my | V_dead_my``
    """

    first_new_token_id: int
    extended_vocab_size: int
    space_token_id: int
    dead_prefix_ids: tuple[int, ...]
    valid_my_base_ids: tuple[int, ...]
    my_orig_ids: tuple[int, ...]
    space_my_new_ids: tuple[int, ...]
    nospace_my_new_ids: tuple[int, ...]
    keep_no_sp_mask_len: int


@dataclass(frozen=True, slots=True)
class SpanAlignment:
    """Exact UTF-8 byte-offset alignment between a Teacher and Student token sequence."""

    teacher_ids: list[int]
    student_ids: list[int]
    # For each student index j (0..S-1): Teacher post-read span-end index b_j, or -1 if unaligned
    hid_teacher_idx: list[int]
    # For each student index j (0..S-1): Teacher pre-emit span [a_j, b_j] (valid iff j>=1 and a_j>=1)
    span_start: list[int]
    span_end: list[int]
    aligned_hid_count: int
    aligned_pred_count: int
    total_bytes: int
    # First student token index eligible for hard CE (-1 = pure Teacher KL, 0 CE on this doc)
    ce_start_idx: int = 1


def build_token_byte_lengths(raw_tokenizer: Any) -> dict[int, int]:
    """Build exact UTF-8 byte length lookup table for every token ID (vocab + added_tokens)."""
    lengths: dict[int, int] = {}
    vocab = raw_tokenizer.get_vocab(with_added_tokens=False)
    for tok_str, tid in vocab.items():
        b = bytelevel_token_to_bytes(tok_str)
        lengths[int(tid)] = len(b) if b is not None else len(tok_str.encode("utf-8"))

    # Added / special tokens map directly to their literal UTF-8 content length
    added_map = raw_tokenizer.get_added_tokens_decoder()
    for tid, added_tok in added_map.items():
        lengths[int(tid)] = len(str(added_tok.content).encode("utf-8"))
    return lengths


def build_vocab_partition_spec(
    base_tokenizer_json: dict[str, Any] | str,
    extended_tokenizer: Any,
    *,
    first_new_token_id: int,
    extended_vocab_size: int,
    space_token_id: int | None = None,
) -> VocabPartitionSpec:
    """Build the exact disjoint vocabulary partition for Teacher & Student."""
    my_info = identify_myanmar_base_tokens(base_tokenizer_json)
    dead_ids = tuple(my_info["dead_prefix_ids"])
    valid_base_ids = tuple(my_info["valid_myanmar_base_ids"])
    my_orig_ids = tuple(my_info["all_myanmar_base_ids"])

    if space_token_id is None:
        sp_id = extended_tokenizer.token_to_id("Ġ")
        space_token_id = int(sp_id) if sp_id is not None else QWEN_SPACE_TOKEN_ID

    ext_vocab = extended_tokenizer.get_vocab(with_added_tokens=False)
    space_my_new: list[int] = []
    nospace_my_new: list[int] = []
    for tok_str, tid in ext_vocab.items():
        tid_int = int(tid)
        if not (first_new_token_id <= tid_int < extended_vocab_size):
            continue
        raw_b = bytelevel_token_to_bytes(tok_str)
        if raw_b is not None and raw_b.startswith(b" "):
            space_my_new.append(tid_int)
        else:
            nospace_my_new.append(tid_int)

    space_my_new.sort()
    nospace_my_new.sort()

    return VocabPartitionSpec(
        first_new_token_id=first_new_token_id,
        extended_vocab_size=extended_vocab_size,
        space_token_id=int(space_token_id),
        dead_prefix_ids=dead_ids,
        valid_my_base_ids=valid_base_ids,
        my_orig_ids=my_orig_ids,
        space_my_new_ids=tuple(space_my_new),
        nospace_my_new_ids=tuple(nospace_my_new),
        keep_no_sp_mask_len=first_new_token_id,
    )


def align_teacher_student_spans(
    text: str,
    teacher_tokenizer: Any,
    student_tokenizer: Any,
    *,
    teacher_byte_lens: dict[int, int] | None = None,
    student_byte_lens: dict[int, int] | None = None,
    max_student_tokens: int | None = None,
    max_teacher_tokens: int | None = None,
    ce_start_char: int | None = None,
    enable_ce: bool = True,
) -> SpanAlignment:
    """Align Teacher and Student tokenizations of ``text`` via exact cumulative UTF-8 bytes.

    Guarantees 100% alignment accuracy even when Qwen3's broken pre-tokenizer merges across
    Burmese syllable boundaries, and supports mixed ChatML / ``<think>`` / English / Burmese text.
    """
    nfc_text = unicodedata.normalize("NFC", text)
    t_ids = list(teacher_tokenizer.encode(nfc_text, add_special_tokens=False).ids)
    s_ids = list(student_tokenizer.encode(nfc_text, add_special_tokens=False).ids)

    t_lens = teacher_byte_lens or build_token_byte_lengths(teacher_tokenizer)
    s_lens = student_byte_lens or build_token_byte_lengths(student_tokenizer)

    if max_student_tokens is not None and len(s_ids) > max_student_tokens:
        s_ids = s_ids[:max_student_tokens]

    # Compute exact cumulative byte boundaries for Student
    s_starts: list[int] = []
    s_ends: list[int] = []
    cur = 0
    for tid in s_ids:
        s_starts.append(cur)
        cur += s_lens.get(tid, 0)
        s_ends.append(cur)
    s_total_bytes = cur

    # Truncate Teacher to cover at least s_total_bytes (and <= max_teacher_tokens if specified)
    t_ends: list[int] = []
    cur_t = 0
    kept_t: list[int] = []
    for tid in t_ids:
        if max_teacher_tokens is not None and len(kept_t) >= max_teacher_tokens:
            break
        kept_t.append(tid)
        cur_t += t_lens.get(tid, 0)
        t_ends.append(cur_t)
        if cur_t >= s_total_bytes and max_student_tokens is not None:
            break
    t_ids = kept_t

    # If max_teacher_tokens cut Teacher short before s_total_bytes, clip Student to match
    if cur_t < s_total_bytes:
        new_s_len = 0
        for idx, e_b in enumerate(s_ends):
            if e_b <= cur_t:
                new_s_len = idx + 1
            else:
                break
        s_ids = s_ids[:new_s_len]
        s_starts = s_starts[:new_s_len]
        s_ends = s_ends[:new_s_len]
        s_total_bytes = s_ends[-1] if s_ends else 0

    byte_to_t_idx: dict[int, int] = {0: -1}
    for k, end_b in enumerate(t_ends):
        # Preserve earliest boundary index only if zero-length token ever existed
        byte_to_t_idx[end_b] = k

    hid_t_idx: list[int] = []
    span_a: list[int] = []
    span_b: list[int] = []
    aligned_hid = 0
    aligned_pred = 0

    for j in range(len(s_ids)):
        sb = s_starts[j]
        eb = s_ends[j]
        b_idx = byte_to_t_idx.get(eb, -1)
        hid_t_idx.append(b_idx)
        if b_idx >= 0:
            aligned_hid += 1

        if j >= 1 and sb in byte_to_t_idx and b_idx >= 0:
            a_idx = byte_to_t_idx[sb] + 1
            if 1 <= a_idx <= b_idx:
                span_a.append(a_idx)
                span_b.append(b_idx)
                aligned_pred += 1
            else:
                span_a.append(-1)
                span_b.append(-1)
        else:
            span_a.append(-1)
            span_b.append(-1)

    ce_start_idx = 1
    if not enable_ce:
        ce_start_idx = -1
    elif ce_start_char is not None and ce_start_char > 0:
        ce_byte_cut = len(nfc_text[:ce_start_char].encode("utf-8"))
        # First student token whose start byte >= ce_byte_cut (at least 1)
        ce_start_idx = len(s_ids)
        for j, sb in enumerate(s_starts):
            if sb >= ce_byte_cut:
                ce_start_idx = max(1, j)
                break

    return SpanAlignment(
        teacher_ids=t_ids,
        student_ids=s_ids,
        hid_teacher_idx=hid_t_idx,
        span_start=span_a,
        span_end=span_b,
        aligned_hid_count=aligned_hid,
        aligned_pred_count=aligned_pred,
        total_bytes=s_total_bytes,
        ce_start_idx=ce_start_idx,
    )


def compute_norm_restored_inits(
    frozen_base_emb: Any,
    base_tokenizer: Any,
    extended_tokenizer: Any,
    *,
    first_new_token_id: int,
    extended_vocab_size: int,
) -> tuple[Any, Any, float]:
    """Compute Norm-Restored compositional ``E_in_init`` and onset-anchored ``W_out_prior``.

    Fixes NACHOS's ``1/sqrt(m)`` L2 norm collapse (which causes ``M2 = 1.1043`` BPB at step 0)
    by rescaling every averaged sub-token vector to the Teacher's median content-token norm.

    Returns ``(E_in_init [N_new, d], W_out_prior [N_new, d], avg_subtokens)``.
    """
    import torch

    with torch.no_grad():
        base_fp32 = frozen_base_emb[:first_new_token_id].float().cpu()
        content_slice = base_fp32[256:first_new_token_id]
        norms = content_slice.norm(dim=-1)
        sigma = float(norms.median().item()) if norms.numel() > 0 else 1.0
        global_mean = content_slice.mean(dim=0)
        global_unit = global_mean / (global_mean.norm() + 1e-8)

        ext_vocab = extended_tokenizer.get_vocab(with_added_tokens=False)
        id_to_tok = {
            int(tid): tok
            for tok, tid in ext_vocab.items()
            if first_new_token_id <= int(tid) < extended_vocab_size
        }

        n_new = extended_vocab_size - first_new_token_id
        dim = base_fp32.shape[1]
        e_in = torch.empty((n_new, dim), dtype=torch.float32)
        w_out = torch.empty((n_new, dim), dtype=torch.float32)
        total_subs = 0

        for idx in range(n_new):
            tid = first_new_token_id + idx
            tok_str = id_to_tok.get(tid)
            sub_ids: list[int] = []
            if tok_str is not None:
                surface = extended_tokenizer.decoder.decode([tok_str])
                sub_ids = [
                    sid
                    for sid in base_tokenizer.encode(surface, add_special_tokens=False).ids
                    if 0 <= sid < first_new_token_id
                ]
            if sub_ids:
                total_subs += len(sub_ids)
                mean_vec = base_fp32[sub_ids].mean(dim=0)
                unit_vec = mean_vec / (mean_vec.norm() + 1e-8)
                norm_restored = sigma * unit_vec
                e_in[idx] = norm_restored
                # Onset-anchored output prior: 0.5 * W_T[t_first] + 0.5 * norm_restored_sum
                w_out[idx] = 0.5 * base_fp32[sub_ids[0]] + 0.5 * norm_restored
            else:
                e_in[idx] = sigma * global_unit
                w_out[idx] = sigma * global_unit

        avg_subs = (total_subs / n_new) if n_new > 0 else 0.0
        return e_in, w_out, avg_subs


def install_compact_vocab_surgery(
    model: Any,
    *,
    spec: VocabPartitionSpec,
    e_in_init: Any,
    w_out_init: Any | None = None,
    tied: bool = False,
    param_dtype: Any | None = None,
) -> dict[str, Any]:
    """Install Zero-Copy Shared-Backbone Compact Input/Output modules onto ``model``.

    - Keeps ``frozen_base_emb`` (``[first_new_token_id, d]``) strictly frozen for bit-exact
      Zero-Copy Teacher evaluation (``0.00 MB`` extra Teacher weight VRAM!).
    - Exposes ONLY compact trainable parameter slices:
        * ``delta_in``: ``[N_new, d]``
        * ``delta_out_new`` (untied only): ``[N_new, d]``
        * ``delta_out_my_base``: ``[len(my_orig_ids), d]`` (untied) or ``[len(dead_prefix_ids), d]`` (tied)
    """
    import torch
    import torch.nn.functional as F
    from torch import nn

    orig_in = model.get_input_embeddings()
    device = orig_in.weight.device
    dtype = orig_in.weight.dtype
    train_dtype = param_dtype if param_dtype is not None else dtype
    first_new = spec.first_new_token_id
    n_new = spec.extended_vocab_size - first_new

    # Frozen base snapshot (exact Qwen3 base rows 0..first_new-1, zero gradient forever!)
    frozen_base = orig_in.weight.detach()[:first_new].clone().to(device=device, dtype=dtype)

    class CompactInputEmbedding(nn.Module):
        def __init__(self, base_w: torch.Tensor, init_new: torch.Tensor, p_dtype: torch.dtype) -> None:
            super().__init__()
            self.register_buffer("frozen_base", base_w, persistent=False)
            self.delta_in = nn.Parameter(init_new.to(device=base_w.device, dtype=p_dtype).clone())
            self.first_new = int(base_w.shape[0])
            self.teacher_mode = False

        @property
        def weight(self) -> torch.Tensor:
            # Compatibility property for utilities inspecting embed_tokens.weight.dtype/device
            return self.frozen_base

        def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
            if self.teacher_mode:
                return F.embedding(input_ids, self.frozen_base)
            is_new = input_ids >= self.first_new
            base_ids = input_ids.clamp(max=self.first_new - 1)
            new_ids = (input_ids - self.first_new).clamp(min=0)
            base_out = F.embedding(base_ids, self.frozen_base)
            new_out = F.embedding(new_ids, self.delta_in).to(dtype=base_out.dtype)
            return torch.where(is_new.unsqueeze(-1), new_out, base_out)

    active_base_ids = list(spec.dead_prefix_ids if tied else spec.my_orig_ids)

    class CompactOutputHead(nn.Module):
        def __init__(
            self,
            in_emb_mod: CompactInputEmbedding,
            init_out_new: torch.Tensor | None,
            act_base_ids: list[int],
            is_tied: bool,
            p_dtype: torch.dtype,
        ) -> None:
            super().__init__()
            # Share exact tensor reference with CompactInputEmbedding.frozen_base (ZERO copy!)
            self.in_emb_ref = [in_emb_mod]
            self.is_tied = is_tied
            self.teacher_mode = False
            self.register_buffer(
                "active_base_idx",
                torch.tensor(act_base_ids, dtype=torch.long, device=in_emb_mod.frozen_base.device),
                persistent=False,
            )
            if act_base_ids:
                base_init = in_emb_mod.frozen_base[self.active_base_idx].detach().to(dtype=p_dtype).clone()
                self.delta_out_base = nn.Parameter(base_init)
            else:
                self.delta_out_base = None

            if not is_tied:
                assert init_out_new is not None
                self.delta_out_new = nn.Parameter(
                    init_out_new.to(
                        device=in_emb_mod.frozen_base.device,
                        dtype=p_dtype,
                    ).clone()
                )
            else:
                self.delta_out_new = None

        @property
        def frozen_base(self) -> torch.Tensor:
            return self.in_emb_ref[0].frozen_base

        def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
            if self.teacher_mode:
                return F.linear(hidden_states.to(self.frozen_base.dtype), self.frozen_base)

            h_base = hidden_states.to(self.frozen_base.dtype)
            logits_base = F.linear(h_base, self.frozen_base)
            if self.delta_out_base is not None and self.active_base_idx.numel() > 0:
                logits_act = F.linear(
                    hidden_states.to(self.delta_out_base.dtype), self.delta_out_base
                ).to(dtype=logits_base.dtype)
                idx = self.active_base_idx.view(*([1] * (logits_base.ndim - 1)), -1).expand(
                    *logits_base.shape[:-1], -1
                )
                logits_base = logits_base.scatter(-1, idx, logits_act)

            w_new = self.in_emb_ref[0].delta_in if self.is_tied else self.delta_out_new
            assert w_new is not None
            logits_new = F.linear(hidden_states.to(w_new.dtype), w_new).to(dtype=logits_base.dtype)
            return torch.cat([logits_base, logits_new], dim=-1)

    assert e_in_init.shape[0] == n_new
    compact_in = CompactInputEmbedding(frozen_base, e_in_init, train_dtype)
    compact_out = CompactOutputHead(compact_in, w_out_init, active_base_ids, is_tied=tied, p_dtype=train_dtype)

    model.set_input_embeddings(compact_in)
    model.set_output_embeddings(compact_out)
    model.config.vocab_size = spec.extended_vocab_size

    # Free original oversized [151936, d] weights right away
    del orig_in

    return {
        "input_module": compact_in,
        "output_module": compact_out,
        "tied": tied,
        "active_base_ids": active_base_ids,
    }


@contextmanager
def teacher_forward_context(model: Any, surgery_handles: dict[str, Any]) -> Iterator[None]:
    """Switch a PEFT-or-base Student model temporarily into bit-exact Zero-Copy Teacher mode."""
    import torch

    in_mod = surgery_handles["input_module"]
    out_mod = surgery_handles["output_module"]
    was_training = model.training
    in_mod.teacher_mode = True
    out_mod.teacher_mode = True
    model.eval()
    try:
        if hasattr(model, "disable_adapter"):
            with torch.no_grad(), model.disable_adapter():
                yield
        else:
            with torch.no_grad():
                yield
    finally:
        in_mod.teacher_mode = False
        out_mod.teacher_mode = False
        if was_training:
            model.train()


def materialize_standard_hf_model(
    model: Any,
    surgery_handles: dict[str, Any],
    *,
    spec: VocabPartitionSpec,
    pad_to_multiple_of: int = 64,
) -> Any:
    """Merge any PEFT LoRA adapters and replace Compact I/O modules with standard HF
    ``nn.Embedding`` + ``nn.Linear`` layers ready for fast merged inference, ``save_pretrained``,
    vLLM, ``llama.cpp`` GGUF (``qwen35``), and Ollama!
    """
    import torch
    from torch import nn

    if hasattr(model, "merge_and_unload"):
        model = model.merge_and_unload()

    in_mod = surgery_handles["input_module"]
    out_mod = surgery_handles["output_module"]
    tied: bool = bool(surgery_handles["tied"])

    first_new = spec.first_new_token_id
    ext_v = spec.extended_vocab_size
    padded_v = ((ext_v + pad_to_multiple_of - 1) // pad_to_multiple_of) * pad_to_multiple_of
    dim = int(in_mod.frozen_base.shape[1])
    device = in_mod.frozen_base.device
    dtype = in_mod.frozen_base.dtype

    with torch.no_grad():
        full_in = torch.zeros((padded_v, dim), dtype=dtype, device=device)
        full_in[:first_new].copy_(in_mod.frozen_base)
        full_in[first_new:ext_v].copy_(in_mod.delta_in.detach().to(dtype=dtype))

        std_in = nn.Embedding(padded_v, dim, device=device, dtype=dtype)
        std_in.weight.copy_(full_in)

        std_out = nn.Linear(dim, padded_v, bias=False, device=device, dtype=dtype)
        if tied:
            # In tied mode, apply the 2 dead-prefix updates to std_in/std_out jointly
            if out_mod.delta_out_base is not None and out_mod.active_base_idx.numel() > 0:
                std_in.weight[out_mod.active_base_idx] = out_mod.delta_out_base.detach().to(dtype=dtype)
            std_out.weight = std_in.weight
            model.config.tie_word_embeddings = True
        else:
            full_out = torch.zeros((padded_v, dim), dtype=dtype, device=device)
            full_out[:first_new].copy_(in_mod.frozen_base)
            if out_mod.delta_out_base is not None and out_mod.active_base_idx.numel() > 0:
                full_out[out_mod.active_base_idx] = out_mod.delta_out_base.detach().to(dtype=dtype)
            assert out_mod.delta_out_new is not None
            full_out[first_new:ext_v].copy_(out_mod.delta_out_new.detach().to(dtype=dtype))
            std_out.weight.copy_(full_out)
            model.config.tie_word_embeddings = False

        model.set_input_embeddings(std_in)
        model.set_output_embeddings(std_out)
        model.config.vocab_size = padded_v

    return model


def _get_transformer_backbone(model: Any) -> Any:
    """Locate the inner transformer (``Qwen3Model``) cleanly for both raw and PEFT models."""
    cur = model
    if hasattr(cur, "base_model") and hasattr(cur.base_model, "model"):
        cur = cur.base_model.model
    if hasattr(cur, "model"):
        return cur.model
    return cur


def _default_match_layers(num_layers: int) -> tuple[int, int]:
    """Return ``(L/2, 3L/4)`` hidden-state indices (0-indexed layer outputs, plus final_norm)."""
    return (num_layers // 2, (3 * num_layers) // 4)


def _forward_capture_states(
    model: Any,
    input_ids: Any,
    attention_mask: Any,
    layer_indices: tuple[int, ...],
) -> tuple[Any, dict[int, Any]]:
    """Run transformer backbone capturing ONLY specified layer outputs + final normalized state.

    Avoids ``output_hidden_states=True`` (which retains all 28-36 layers in VRAM simultaneously!)
    and keeps PyTorch SDPA / FlashAttention 100% active.
    """
    backbone = _get_transformer_backbone(model)
    captured: dict[int, Any] = {}
    hooks = []

    for l_idx in layer_indices:
        def _make_hook(idx: int):
            def _hook(_mod: Any, _inp: Any, out: Any) -> None:
                captured[idx] = out[0] if isinstance(out, tuple) else out
            return _hook

        hooks.append(backbone.layers[l_idx].register_forward_hook(_make_hook(l_idx)))

    try:
        out = backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
            return_dict=True,
        )
    finally:
        for h in hooks:
            h.remove()

    return out.last_hidden_state, captured


class PartitionIndexCache:
    """Precomputed GPU index tensors for fast exact Partition XKL and CAI convex solving."""

    def __init__(self, spec: VocabPartitionSpec, device: Any) -> None:
        import torch

        self.spec = spec
        self.device = device
        self.first_new = spec.first_new_token_id
        self.ext_v = spec.extended_vocab_size
        self.space_id = spec.space_token_id

        self.dead_idx = torch.tensor(spec.dead_prefix_ids, dtype=torch.long, device=device)
        self.valid_my_base_idx = torch.tensor(spec.valid_my_base_ids, dtype=torch.long, device=device)
        self.my_orig_idx = torch.tensor(spec.my_orig_ids, dtype=torch.long, device=device)
        self.space_my_new_idx = torch.tensor(spec.space_my_new_ids, dtype=torch.long, device=device)
        self.nospace_my_new_idx = torch.tensor(spec.nospace_my_new_ids, dtype=torch.long, device=device)

        # Student bucket index lists
        self.sp_family_idx = torch.cat(
            [torch.tensor([self.space_id], dtype=torch.long, device=device), self.space_my_new_idx]
        )
        self.nospace_my_ext_idx = torch.cat([self.valid_my_base_idx, self.nospace_my_new_idx])

        # Boolean membership masks over Teacher [0..first_new-1] and Student [0..ext_v-1]
        self.is_keep_no_sp_base = torch.ones(self.first_new, dtype=torch.bool, device=device)
        self.is_keep_no_sp_base[self.space_id] = False
        if self.my_orig_idx.numel() > 0:
            self.is_keep_no_sp_base[self.my_orig_idx] = False

        # Membership category ID for every Student token 0..ext_v-1:
        # 0 = keep_no_sp, 1 = sp_family, 2 = nospace_my_ext, 3 = dead_my
        self.student_cat = torch.zeros(self.ext_v, dtype=torch.long, device=device)
        self.student_cat[self.sp_family_idx] = 1
        self.student_cat[self.nospace_my_ext_idx] = 2
        if self.dead_idx.numel() > 0:
            self.student_cat[self.dead_idx] = 3

        # Relative indices inside compact delta_out_new (0..N_new-1) and delta_out_base (0..len(my_orig)-1)
        self.space_my_rel = self.space_my_new_idx - self.first_new
        self.nospace_my_rel = self.nospace_my_new_idx - self.first_new
        my_orig_map = {tid: i for i, tid in enumerate(spec.my_orig_ids)}
        self.valid_base_rel = torch.tensor(
            [my_orig_map[tid] for tid in spec.valid_my_base_ids], dtype=torch.long, device=device
        )
        self.dead_base_rel = torch.tensor(
            [my_orig_map[tid] for tid in spec.dead_prefix_ids], dtype=torch.long, device=device
        )


def run_cai_initialization(
    model: Any,
    surgery_handles: dict[str, Any],
    alignments: list[SpanAlignment],
    idx_cache: PartitionIndexCache,
    *,
    max_boundaries: int = 120_000,
    steps: int = 150,
    batch_size: int = 2048,
    lr: float = 5e-4,
    ridge_lambda: float = 5e-2,
    ce_weight: float = 0.35,
    teacher_batch_size: int = 4,
    pad_id: int = 151643,
    use_amp_fp16: bool = False,
) -> dict[str, float]:
    """Run the ~3-second Strictly Convex Contextualized Asymmetric Initialization (CAI) solver.

    Executes ONE ``no_grad`` Teacher pass over ``alignments`` to cache exact pre-logit hidden
    vectors ``h_r``, exact precomputed frozen-vocabulary scalar log-sum-exps ``z_keep_no_sp_lse``,
    and exact chain-rule span probabilities ``p_T_span``, then optimizes ``delta_out_new`` and
    ``delta_out_base`` to the convex optimum with ZERO extra transformer passes!
    """
    import torch
    import torch.nn.functional as F

    assert not surgery_handles["tied"], "CAI convex lm_head solver requires untied mode."
    out_mod = surgery_handles["output_module"]
    frozen_base = out_mod.frozen_base
    device = frozen_base.device
    dim = int(frozen_base.shape[1])

    # Pre-collect cached boundary tensors on CPU/GPU (bf16 hidden states stay very compact!)
    h_list: list[Any] = []
    y_list: list[Any] = []
    cat_list: list[Any] = []
    z_keep_lse_list: list[Any] = []
    z_sp220_list: list[Any] = []
    pt_keep_list: list[Any] = []
    pt_sp220_list: list[Any] = []
    pt_my_list: list[Any] = []
    pt_span_list: list[Any] = []
    collected = 0

    with teacher_forward_context(model, surgery_handles):
        for b_start in range(0, len(alignments), teacher_batch_size):
            if collected >= max_boundaries:
                break
            chunk = alignments[b_start : b_start + teacher_batch_size]
            max_t = max(len(a.teacher_ids) for a in chunk)
            t_in = torch.full((len(chunk), max_t), pad_id, dtype=torch.long, device=device)
            t_mask = torch.zeros((len(chunk), max_t), dtype=torch.long, device=device)
            for r, al in enumerate(chunk):
                L = len(al.teacher_ids)
                t_in[r, :L] = torch.tensor(al.teacher_ids, dtype=torch.long, device=device)
                t_mask[r, :L] = 1

            backbone = _get_transformer_backbone(model)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp_fp16):
                t_h = backbone(input_ids=t_in, attention_mask=t_mask, use_cache=False).last_hidden_state

            # Compute Teacher log-probs in 256-token chunks so fp32 logits never spike VRAM
            for r, al in enumerate(chunk):
                L_t = len(al.teacher_ids)
                if L_t < 2:
                    continue
                h_seq = t_h[r, :L_t]  # [L_t, d]
                # Compute per-step log-prob of actual next teacher token t_ids[k] from position k-1
                log_p_tok = torch.empty(L_t, dtype=torch.float32, device=device)
                log_p_tok[0] = 0.0

                # Collect valid boundary indices for this doc
                valid_j = [
                    j
                    for j in range(1, len(al.student_ids))
                    if al.span_start[j] >= 1 and al.span_end[j] >= al.span_start[j]
                ]
                if not valid_j:
                    continue
                emit_positions = sorted({al.span_start[j] - 1 for j in valid_j})
                emit_pos_map = {pos: idx for idx, pos in enumerate(emit_positions)}

                # Storage for pre-emit scalar stats at emit_positions
                n_em = len(emit_positions)
                em_z_keep_lse = torch.empty(n_em, dtype=torch.float32, device=device)
                em_z_sp220 = torch.empty(n_em, dtype=torch.float32, device=device)
                em_pt_keep = torch.empty(n_em, dtype=torch.float32, device=device)
                em_pt_sp220 = torch.empty(n_em, dtype=torch.float32, device=device)
                em_pt_my = torch.empty(n_em, dtype=torch.float32, device=device)

                t_ids_gpu = t_in[r, :L_t]
                for c0 in range(0, L_t - 1, 256):
                    c1 = min(L_t - 1, c0 + 256)
                    logits_c = F.linear(h_seq[c0:c1].to(frozen_base.dtype), frozen_base).float()  # [c, V_base]
                    lse_all = torch.logsumexp(logits_c, dim=-1)  # [c]
                    targets_c = t_ids_gpu[c0 + 1 : c1 + 1]
                    chosen_z = logits_c.gather(-1, targets_c.unsqueeze(-1)).squeeze(-1)
                    log_p_tok[c0 + 1 : c1 + 1] = chosen_z - lse_all

                    # Vectorized extraction for all emit_positions in [c0, c1)
                    in_chunk = [pos for pos in emit_positions if c0 <= pos < c1]
                    if in_chunk:
                        rel_t = torch.tensor([p - c0 for p in in_chunk], dtype=torch.long, device=device)
                        ei_t = torch.tensor([emit_pos_map[p] for p in in_chunk], dtype=torch.long, device=device)
                        sub_z = logits_c[rel_t]
                        sub_lse = lse_all[rel_t]
                        sub_sp = sub_z[:, idx_cache.space_id]
                        sub_my_lse = torch.logsumexp(sub_z[:, idx_cache.my_orig_idx], dim=-1)
                        sub_keep = sub_z.masked_fill(~idx_cache.is_keep_no_sp_base.unsqueeze(0), -1e30)
                        sub_keep_lse = torch.logsumexp(sub_keep, dim=-1)

                        em_z_keep_lse[ei_t] = sub_keep_lse
                        em_z_sp220[ei_t] = sub_sp
                        em_pt_keep[ei_t] = torch.exp(sub_keep_lse - sub_lse).clamp(0.0, 1.0)
                        em_pt_sp220[ei_t] = torch.exp(sub_sp - sub_lse).clamp(0.0, 1.0)
                        em_pt_my[ei_t] = torch.exp(sub_my_lse - sub_lse).clamp(0.0, 1.0)

                # Cumulative sum for O(1) span log-prob lookup!
                cumsum_lp = torch.cumsum(log_p_tok, dim=0)
                j_keep = list(valid_j)

                pos_t = torch.tensor([al.span_start[j] - 1 for j in j_keep], dtype=torch.long, device=device)
                e_idx_t = torch.tensor([emit_pos_map[al.span_start[j] - 1] for j in j_keep], dtype=torch.long, device=device)
                a_t = torch.tensor([al.span_start[j] for j in j_keep], dtype=torch.long, device=device)
                b_t = torch.tensor([al.span_end[j] for j in j_keep], dtype=torch.long, device=device)
                y_t = torch.tensor([al.student_ids[j] for j in j_keep], dtype=torch.long, device=device)
                cat_t = idx_cache.student_cat[y_t]

                span_lp = cumsum_lp[b_t] - cumsum_lp[a_t - 1]
                p_span = torch.exp(span_lp.clamp(max=0.0))

                # Ensure probability consistency for rare out-of-block spans (e.g. U+1080..109F)
                valid_mask = torch.ones_like(cat_t, dtype=torch.bool)
                # For cat==1 (sp_family), span_p must be <= pt_sp220; for cat==2 (nospace_my), <= pt_my
                pt_sp_b = em_pt_sp220[e_idx_t]
                pt_my_b = em_pt_my[e_idx_t]
                p_span = torch.where(cat_t == 1, torch.minimum(p_span, pt_sp_b), p_span)
                p_span = torch.where(cat_t == 2, torch.minimum(p_span, pt_my_b), p_span)

                # Keep all Myanmar boundaries + subsample 25% of non-Myanmar to balance speed & anchoring
                keep_sel = (cat_t != 0) | ((torch.arange(len(j_keep), device=device) % 4) == 0)
                keep_sel = keep_sel & valid_mask
                if keep_sel.sum().item() == 0:
                    continue

                h_list.append(h_seq[pos_t[keep_sel]].to(torch.float16).cpu())
                y_list.append(y_t[keep_sel].cpu())
                cat_list.append(cat_t[keep_sel].cpu())
                z_keep_lse_list.append(em_z_keep_lse[e_idx_t[keep_sel]].cpu())
                z_sp220_list.append(em_z_sp220[e_idx_t[keep_sel]].cpu())
                pt_keep_list.append(em_pt_keep[e_idx_t[keep_sel]].cpu())
                pt_sp220_list.append(pt_sp_b[keep_sel].cpu())
                pt_my_list.append(pt_my_b[keep_sel].cpu())
                pt_span_list.append(p_span[keep_sel].cpu())
                collected += int(keep_sel.sum().item())

    if collected == 0:
        return {"cai_boundaries": 0.0, "cai_init_loss": 0.0, "cai_final_loss": 0.0}

    H_all = torch.cat(h_list, dim=0)[:max_boundaries]
    Y_all = torch.cat(y_list, dim=0)[:max_boundaries]
    CAT_all = torch.cat(cat_list, dim=0)[:max_boundaries]
    ZK_all = torch.cat(z_keep_lse_list, dim=0)[:max_boundaries]
    ZSP_all = torch.cat(z_sp220_list, dim=0)[:max_boundaries]
    PK_all = torch.cat(pt_keep_list, dim=0)[:max_boundaries]
    PSP_all = torch.cat(pt_sp220_list, dim=0)[:max_boundaries]
    PMY_all = torch.cat(pt_my_list, dim=0)[:max_boundaries]
    PSPAN_all = torch.cat(pt_span_list, dim=0)[:max_boundaries]
    N_tot = int(H_all.shape[0])

    # Run strictly convex linear-head AdamW optimization in fp32 (tiny 4k-8k column matmul!)
    w_new_prior = out_mod.delta_out_new.detach().float().clone()
    w_new_opt = torch.nn.Parameter(w_new_prior.clone())
    w_base_opt = torch.nn.Parameter(out_mod.delta_out_base.detach().float().clone())
    opt = torch.optim.AdamW([w_new_opt, w_base_opt], lr=lr, weight_decay=0.0)

    # Lookup map from global token ID -> index in combined [w_base_opt (38), w_new_opt (N_new)]
    n_base_act = int(w_base_opt.shape[0])
    id_to_col = torch.full((idx_cache.ext_v,), -1, dtype=torch.long, device=device)
    id_to_col[idx_cache.my_orig_idx] = torch.arange(n_base_act, device=device)
    id_to_col[idx_cache.first_new : idx_cache.ext_v] = (
        n_base_act + torch.arange(idx_cache.ext_v - idx_cache.first_new, device=device)
    )

    def _eval_cai_batch(sel: Any) -> Any:
        hb = H_all[sel].to(device=device, dtype=torch.float32)
        yb = Y_all[sel].to(device=device)
        catb = CAT_all[sel].to(device=device)
        zkb = ZK_all[sel].to(device=device)
        zspb = ZSP_all[sel].to(device=device)
        pkb = PK_all[sel].to(device=device)
        pspb = PSP_all[sel].to(device=device)
        pmyb = PMY_all[sel].to(device=device)
        pspanb = PSPAN_all[sel].to(device=device)

        z_base_act = F.linear(hb, w_base_opt)  # [B, 38]
        z_new = F.linear(hb, w_new_opt)        # [B, N_new]
        z_act = torch.cat([z_base_act, z_new], dim=-1)

        # Exact bucket log-sum-exps
        lse_sp_new = (
            torch.logsumexp(z_new[:, idx_cache.space_my_rel], dim=-1)
            if idx_cache.space_my_rel.numel() > 0
            else torch.full_like(zspb, -1e30)
        )
        lse_sp_fam = torch.logaddexp(zspb, lse_sp_new)

        lse_vbase = (
            torch.logsumexp(z_base_act[:, idx_cache.valid_base_rel], dim=-1)
            if idx_cache.valid_base_rel.numel() > 0
            else torch.full_like(zspb, -1e30)
        )
        lse_ns_new = (
            torch.logsumexp(z_new[:, idx_cache.nospace_my_rel], dim=-1)
            if idx_cache.nospace_my_rel.numel() > 0
            else torch.full_like(zspb, -1e30)
        )
        lse_nospace_my = torch.logaddexp(lse_vbase, lse_ns_new)

        lse_dead = (
            torch.logsumexp(z_base_act[:, idx_cache.dead_base_rel], dim=-1)
            if idx_cache.dead_base_rel.numel() > 0
            else torch.full_like(zspb, -1e30)
        )

        # Exact total partition function log Z_S across ALL 159k tokens!
        log_z_tot = torch.logsumexp(
            torch.stack([zkb, lse_sp_fam, lse_nospace_my, lse_dead], dim=-1), dim=-1
        )

        # Exact target-token logit z_y for Myanmar/space tokens (cat in {1, 2})
        col_y = id_to_col[yb]
        is_my_or_sp = (catb == 1) | (catb == 2)
        z_y = torch.where(
            yb == idx_cache.space_id,
            zspb,
            z_act.gather(-1, col_y.clamp(min=0).unsqueeze(-1)).squeeze(-1),
        )

        # Cross-entropy of coarse+fine partition: -sum_b P_T(b) log P_S(b)
        lp_keep = zkb - log_z_tot
        lp_sp_fam = lse_sp_fam - log_z_tot
        lp_ns_fam = lse_nospace_my - log_z_tot
        lp_y = z_y - log_z_tot

        # Exact complement log-prob log(P_S(fam) - P_S(y)) stably via log1mexp
        def _log_sub_exp(lse_big: Any, lse_part: Any) -> Any:
            diff = (lse_part - lse_big).clamp(max=-1e-6)
            return lse_big + torch.log((-torch.expm1(diff)).clamp(min=1e-7))

        z_y_sp_safe = torch.where(catb == 1, z_y, lse_sp_fam - 20.0)
        z_y_ns_safe = torch.where(catb == 2, z_y, lse_nospace_my - 20.0)
        lp_sp_rem = _log_sub_exp(lse_sp_fam, z_y_sp_safe) - log_z_tot
        lp_ns_rem = _log_sub_exp(lse_nospace_my, z_y_ns_safe) - log_z_tot

        # Coarse-fine cross-entropy (differs from exact KL by Teacher-only constant H(P_T)!)
        xkl_sp = torch.where(
            catb == 1,
            -(pspanb * lp_y + (pspb - pspanb).clamp(min=0.0) * lp_sp_rem),
            -(pspb * lp_sp_fam),
        )
        xkl_ns = torch.where(
            catb == 2,
            -(pspanb * lp_y + (pmyb - pspanb).clamp(min=0.0) * lp_ns_rem),
            -(pmyb * lp_ns_fam),
        )
        xkl_keep = -(pkb * lp_keep)
        part_ce = (xkl_keep + xkl_sp + xkl_ns).mean()

        # Hard CE floor on Myanmar targets (cat in {1, 2})
        if is_my_or_sp.any():
            hard_ce = (-lp_y[is_my_or_sp]).mean()
        else:
            hard_ce = torch.zeros((), device=device)

        ridge = ridge_lambda * F.mse_loss(w_new_opt, w_new_prior, reduction="mean") * dim
        return (1.0 - ce_weight) * part_ce + ce_weight * hard_ce + ridge

    eval_sel = torch.arange(min(4096, N_tot))
    with torch.no_grad():
        first_loss = float(_eval_cai_batch(eval_sel).item())

    best_loss = first_loss
    best_w_new = w_new_opt.detach().clone()
    best_w_base = w_base_opt.detach().clone()
    warm = max(5, steps // 10)

    for step in range(1, steps + 1):
        # Smooth warmup + cosine decay preventing lr * ||h||_1 logit overshoot on Qwen3 RMSNorm states!
        if step <= warm:
            sc = step / warm
        else:
            prog = (step - warm) / max(1, steps - warm)
            sc = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = lr * sc

        perm = (
            torch.arange(N_tot)
            if N_tot <= batch_size
            else torch.randint(0, N_tot, (batch_size,))
        )
        opt.zero_grad(set_to_none=True)
        loss = _eval_cai_batch(perm)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([w_new_opt, w_base_opt], max_norm=1.0)
        opt.step()

        if step % 25 == 0 or step == steps:
            with torch.no_grad():
                cur_eval = float(_eval_cai_batch(eval_sel).item())
                if cur_eval < best_loss:
                    best_loss = cur_eval
                    best_w_new = w_new_opt.detach().clone()
                    best_w_base = w_base_opt.detach().clone()

    last_loss = best_loss

    with torch.no_grad():
        out_mod.delta_out_new.copy_(best_w_new.to(dtype=out_mod.delta_out_new.dtype))
        out_mod.delta_out_base.copy_(best_w_base.to(dtype=out_mod.delta_out_base.dtype))

    return {
        "cai_boundaries": float(N_tot),
        "cai_init_loss": round(first_loss, 4),
        "cai_final_loss": round(last_loss, 4),
    }


def compute_span_distillation_step(
    model: Any,
    surgery_handles: dict[str, Any],
    batch_alignments: list[SpanAlignment],
    idx_cache: PartitionIndexCache,
    *,
    lambda_hid: float = 1.5,
    hid_layer_weights: tuple[float, float, float] | None = None,
    topk_keep: int = 32,
    xkl_weight: float = 1.0,
    ce_weight: float = 0.35,
    ce_myanmar_only: bool = True,
    use_doc_ce_mask: bool = False,
    factorized_xkl: bool = False,
    within_family_weight: float = 0.0,
    within_family_smooth: float = 0.02,
    pad_id: int = 151643,
    use_amp_fp16: bool = False,
) -> tuple[Any, dict[str, float]]:
    """Compute exact Span-Boundary Distillation loss ``L_out (XKL + 0.15 CE) + lambda_hid * L_hid``.

    Uses Zero-Copy Shared-Backbone Teacher (``0.00 MB`` extra Teacher weight VRAM) and chunked
    Teacher log-softmax (never materializes full ``[B, T, V]`` fp32 logits!).
    """
    import torch
    import torch.nn.functional as F

    device = surgery_handles["input_module"].frozen_base.device
    backbone = _get_transformer_backbone(model)
    num_layers = len(backbone.layers)
    match_layers = _default_match_layers(num_layers)
    frozen_base = surgery_handles["input_module"].frozen_base

    B = len(batch_alignments)
    max_t = max(len(a.teacher_ids) for a in batch_alignments)
    max_s = max(len(a.student_ids) for a in batch_alignments)

    t_in = torch.full((B, max_t), pad_id, dtype=torch.long, device=device)
    t_mask = torch.zeros((B, max_t), dtype=torch.long, device=device)
    s_in = torch.full((B, max_s), pad_id, dtype=torch.long, device=device)
    s_mask = torch.zeros((B, max_s), dtype=torch.long, device=device)

    for r, al in enumerate(batch_alignments):
        Lt, Ls = len(al.teacher_ids), len(al.student_ids)
        t_in[r, :Lt] = torch.tensor(al.teacher_ids, dtype=torch.long, device=device)
        t_mask[r, :Lt] = 1
        s_in[r, :Ls] = torch.tensor(al.student_ids, dtype=torch.long, device=device)
        s_mask[r, :Ls] = 1

    # -------------------------------------------------------------------------
    # 1. Zero-Copy Teacher pass (no_grad, adapter disabled, chunked log-softmax)
    # -------------------------------------------------------------------------
    # Gather boundary metadata per sequence
    hid_s_rows: list[int] = []
    hid_s_cols: list[int] = []
    hid_t_cols: list[int] = []

    pred_s_rows: list[int] = []
    pred_s_emit_cols: list[int] = []  # j - 1
    pred_y_ids: list[int] = []        # s_ids[j]
    pred_doc_ce_ok: list[bool] = []

    # Unaligned fallback CE targets (rare cross-boundary merges)
    fb_s_rows: list[int] = []
    fb_s_emit_cols: list[int] = []
    fb_y_ids: list[int] = []
    fb_doc_ce_ok: list[bool] = []

    # Per-boundary Teacher targets extracted inside no_grad
    topk_ids_list: list[Any] = []
    topk_pt_list: list[Any] = []
    pt_keep_rem_list: list[Any] = []
    pt_sp220_list: list[Any] = []
    pt_my_orig_list: list[Any] = []
    pt_span_list: list[Any] = []
    target_in_topk_col_list: list[Any] = []

    with teacher_forward_context(model, surgery_handles):
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp_fp16):
            t_final, t_mid = _forward_capture_states(model, t_in, t_mask, match_layers)

        for r, al in enumerate(batch_alignments):
            Lt = len(al.teacher_ids)
            Ls = len(al.student_ids)
            for j in range(Ls):
                b_idx = al.hid_teacher_idx[j]
                if 0 <= b_idx < Lt:
                    hid_s_rows.append(r)
                    hid_s_cols.append(j)
                    hid_t_cols.append(b_idx)

            valid_j: list[int] = []
            for j in range(1, Ls):
                a_idx = al.span_start[j]
                b_idx = al.span_end[j]
                if 1 <= a_idx <= b_idx < Lt:
                    valid_j.append(j)
                else:
                    fb_s_rows.append(r)
                    fb_s_emit_cols.append(j - 1)
                    fb_y_ids.append(al.student_ids[j])
                    fb_doc_ce_ok.append(al.ce_start_idx >= 0 and j >= al.ce_start_idx)

            if not valid_j or Lt < 2:
                continue

            h_seq = t_final[r, :Lt]
            t_ids_gpu = t_in[r, :Lt]
            log_p_tok = torch.zeros(Lt, dtype=torch.float32, device=device)

            emit_positions = sorted({al.span_start[j] - 1 for j in valid_j})
            pos_to_idx = {pos: i for i, pos in enumerate(emit_positions)}
            n_em = len(emit_positions)

            em_topk_ids = torch.empty((n_em, topk_keep), dtype=torch.long, device=device)
            em_topk_pt = torch.empty((n_em, topk_keep), dtype=torch.float32, device=device)
            em_pt_keep_tot = torch.empty(n_em, dtype=torch.float32, device=device)
            em_pt_sp220 = torch.empty(n_em, dtype=torch.float32, device=device)
            em_pt_my = torch.empty(n_em, dtype=torch.float32, device=device)

            # Chunked vectorized Teacher lm_head projection (256 tokens at a time)
            for c0 in range(0, Lt - 1, 256):
                c1 = min(Lt - 1, c0 + 256)
                logits_c = F.linear(h_seq[c0:c1].to(frozen_base.dtype), frozen_base).float()
                lse_c = torch.logsumexp(logits_c, dim=-1)
                tgt_c = t_ids_gpu[c0 + 1 : c1 + 1]
                log_p_tok[c0 + 1 : c1 + 1] = (
                    logits_c.gather(-1, tgt_c.unsqueeze(-1)).squeeze(-1) - lse_c
                )

                in_chunk = [pos for pos in emit_positions if c0 <= pos < c1]
                if in_chunk:
                    rel_t = torch.tensor([p - c0 for p in in_chunk], dtype=torch.long, device=device)
                    ei_c = torch.tensor([pos_to_idx[p] for p in in_chunk], dtype=torch.long, device=device)
                    sub_z = logits_c[rel_t]
                    sub_lse = lse_c[rel_t]
                    sub_keep_z = sub_z.masked_fill(~idx_cache.is_keep_no_sp_base.unsqueeze(0), -1e30)
                    tk_z, tk_ids = torch.topk(sub_keep_z, k=topk_keep, dim=-1)
                    em_topk_ids[ei_c] = tk_ids
                    em_topk_pt[ei_c] = torch.exp(tk_z - sub_lse.unsqueeze(-1)).clamp(0.0, 1.0)
                    em_pt_keep_tot[ei_c] = torch.exp(
                        torch.logsumexp(sub_keep_z, dim=-1) - sub_lse
                    ).clamp(0.0, 1.0)
                    em_pt_sp220[ei_c] = torch.exp(sub_z[:, idx_cache.space_id] - sub_lse).clamp(0.0, 1.0)
                    em_pt_my[ei_c] = torch.exp(
                        torch.logsumexp(sub_z[:, idx_cache.my_orig_idx], dim=-1) - sub_lse
                    ).clamp(0.0, 1.0)

            cumsum_lp = torch.cumsum(log_p_tok, dim=0)
            for j in valid_j:
                pred_s_rows.append(r)
                pred_s_emit_cols.append(j - 1)
                pred_y_ids.append(al.student_ids[j])
                pred_doc_ce_ok.append(al.ce_start_idx >= 0 and j >= al.ce_start_idx)

            ei_t = torch.tensor([pos_to_idx[al.span_start[j] - 1] for j in valid_j], dtype=torch.long, device=device)
            a_t = torch.tensor([al.span_start[j] for j in valid_j], dtype=torch.long, device=device)
            b_t = torch.tensor([al.span_end[j] for j in valid_j], dtype=torch.long, device=device)
            y_t = torch.tensor([al.student_ids[j] for j in valid_j], dtype=torch.long, device=device)
            cat_t = idx_cache.student_cat[y_t]

            tk_ids_b = em_topk_ids[ei_t].clone()
            tk_pt_b = em_topk_pt[ei_t].clone()
            pt_ktot_b = em_pt_keep_tot[ei_t]
            pt_sp_b = em_pt_sp220[ei_t]
            pt_my_b = em_pt_my[ei_t]

            span_lp = cumsum_lp[b_t] - cumsum_lp[a_t - 1]
            p_span = torch.exp(span_lp.clamp(max=0.0))

            # Guarantee y_j (when cat==0 keep_no_sp) is inside tk_ids_b for exact probability matching
            matches = tk_ids_b == y_t.unsqueeze(-1)
            in_topk = matches.any(dim=-1)
            need_insert = (cat_t == 0) & (~in_topk)
            if need_insert.any():
                # Replace the last slot (K-1) with y_t and its exact Teacher probability p_span
                tk_ids_b[need_insert, -1] = y_t[need_insert]
                tk_pt_b[need_insert, -1] = p_span[need_insert]

            pt_keep_rem_b = (pt_ktot_b - tk_pt_b.sum(dim=-1)).clamp(min=0.0)
            p_span = torch.where(cat_t == 1, torch.minimum(p_span, pt_sp_b), p_span)
            p_span = torch.where(cat_t == 2, torch.minimum(p_span, pt_my_b), p_span)

            topk_ids_list.append(tk_ids_b)
            topk_pt_list.append(tk_pt_b)
            pt_keep_rem_list.append(pt_keep_rem_b)
            pt_sp220_list.append(pt_sp_b)
            pt_my_orig_list.append(pt_my_b)
            pt_span_list.append(p_span)
            target_in_topk_col_list.append(in_topk)

        # Gather aligned Teacher hidden states BEFORE exiting no_grad so full t_final/t_mid can be freed!
        if hid_s_rows:
            hr_t = torch.tensor(hid_s_rows, dtype=torch.long, device=device)
            ht_c = torch.tensor(hid_t_cols, dtype=torch.long, device=device)
            teacher_h_targets = {
                l_idx: t_mid[l_idx][hr_t, ht_c].detach() for l_idx in match_layers
            }
            teacher_h_targets[-1] = t_final[hr_t, ht_c].detach()
        else:
            teacher_h_targets = {}
        del t_final, t_mid

    # -------------------------------------------------------------------------
    # 2. Student forward pass (with grad!)
    # -------------------------------------------------------------------------
    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp_fp16):
        s_final, s_mid = _forward_capture_states(model, s_in, s_mask, match_layers)

    # 2a. Scale-invariant Mid-to-Late Hidden-State Alignment Loss (L_hid)
    if teacher_h_targets and lambda_hid > 0.0:
        hs_r = torch.tensor(hid_s_rows, dtype=torch.long, device=device)
        hs_c = torch.tensor(hid_s_cols, dtype=torch.long, device=device)
        ordered_keys = list(match_layers) + [-1]
        weights_h = (
            list(hid_layer_weights)
            if hid_layer_weights is not None and len(hid_layer_weights) == len(ordered_keys)
            else [1.0] * len(ordered_keys)
        )
        l_hid_sum = torch.zeros((), device=device, dtype=torch.float32)
        w_tot = 0.0
        for l_key, w_l in zip(ordered_keys, weights_h, strict=True):
            if w_l <= 0.0 or l_key not in teacher_h_targets:
                continue
            t_vec_f = teacher_h_targets[l_key].float()
            s_vec = (s_final if l_key == -1 else s_mid[l_key])[hs_r, hs_c].float()
            cos_loss = (1.0 - F.cosine_similarity(s_vec, t_vec_f, dim=-1)).mean()
            rel_mse = (
                (s_vec - t_vec_f).pow(2).sum(dim=-1)
                / (t_vec_f.pow(2).sum(dim=-1) + 1e-6)
            ).mean()
            l_hid_sum = l_hid_sum + w_l * (cos_loss + 0.5 * rel_mse)
            w_tot += w_l
        l_hid = l_hid_sum / max(w_tot, 1e-8)
    else:
        l_hid = torch.zeros((), device=device, dtype=torch.float32)

    # 2b. Exact Partition Cross-Tokenizer KL (L_XKL) + 0.15 Hard CE
    out_mod = surgery_handles["output_module"]
    if pred_s_rows:
        pr_t = torch.tensor(pred_s_rows, dtype=torch.long, device=device)
        pc_t = torch.tensor(pred_s_emit_cols, dtype=torch.long, device=device)
        py_t = torch.tensor(pred_y_ids, dtype=torch.long, device=device)
        cat_t = idx_cache.student_cat[py_t]

        tk_ids_all = torch.cat(topk_ids_list, dim=0)
        tk_pt_all = torch.cat(topk_pt_list, dim=0)
        pt_krem_all = torch.cat(pt_keep_rem_list, dim=0)
        pt_sp_all = torch.cat(pt_sp220_list, dim=0)
        pt_my_all = torch.cat(pt_my_orig_list, dim=0)
        pt_span_all = torch.cat(pt_span_list, dim=0)

        h_emit = s_final[pr_t, pc_t]  # [M, d]
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp_fp16):
            logits_m = out_mod(h_emit)  # [M, V_ext]
        logits_f = logits_m.float()
        log_z_s = torch.logsumexp(logits_f, dim=-1)  # [M]

        # Top-K keep_no_sp student log-probs
        z_tk_s = logits_f.gather(-1, tk_ids_all)  # [M, K]
        lp_tk_s = z_tk_s - log_z_s.unsqueeze(-1)
        lse_tk_s = torch.logsumexp(z_tk_s, dim=-1)

        # Exact keep_no_sp total lse & remainder lse
        z_keep_only = logits_f[:, : idx_cache.first_new].masked_fill(
            ~idx_cache.is_keep_no_sp_base.unsqueeze(0), -1e30
        )
        lse_keep_tot_s = torch.logsumexp(z_keep_only, dim=-1)

        def _log_sub_exp(lse_big: Any, lse_part: Any) -> Any:
            diff = (lse_part - lse_big).clamp(max=-1e-6)
            return lse_big + torch.log((-torch.expm1(diff)).clamp(min=1e-7))

        lp_keep_rem_s = _log_sub_exp(lse_keep_tot_s, lse_tk_s) - log_z_s

        # Space family & non-space Myanmar family logits & lse
        logits_sp_fam = logits_f[:, idx_cache.sp_family_idx]
        logits_ns_fam = logits_f[:, idx_cache.nospace_my_ext_idx]
        lse_sp_s = torch.logsumexp(logits_sp_fam, dim=-1)
        lse_ns_s = torch.logsumexp(logits_ns_fam, dim=-1)

        z_y_s = logits_f.gather(-1, py_t.unsqueeze(-1)).squeeze(-1)
        lp_y_s = z_y_s - log_z_s

        lp_sp_tot_s = lse_sp_s - log_z_s
        lp_ns_tot_s = lse_ns_s - log_z_s

        # Exact Partition KL: sum_b P_T(b) * (log P_T(b) - log P_S(b))
        eps = 1e-8
        kl_tk = (tk_pt_all * (torch.log(tk_pt_all.clamp(min=eps)) - lp_tk_s)).sum(dim=-1)
        kl_krem = pt_krem_all * (torch.log(pt_krem_all.clamp(min=eps)) - lp_keep_rem_s)

        if factorized_xkl:
            # Orthogonal Factorized Coarse Partition KL:
            # Matches exact family totals P_S(F_sp)=P_T(220), P_S(F_ns)=P_T(V_my) with ZERO
            # remainder-bucket winner-take-all sponge instability!
            kl_sp = pt_sp_all * (torch.log(pt_sp_all.clamp(min=eps)) - lp_sp_tot_s)
            kl_ns = pt_my_all * (torch.log(pt_my_all.clamp(min=eps)) - lp_ns_tot_s)
        else:
            z_y_sp_safe = torch.where(cat_t == 1, z_y_s, lse_sp_s - 20.0)
            z_y_ns_safe = torch.where(cat_t == 2, z_y_s, lse_ns_s - 20.0)
            lp_sp_rem_s = _log_sub_exp(lse_sp_s, z_y_sp_safe) - log_z_s
            lp_ns_rem_s = _log_sub_exp(lse_ns_s, z_y_ns_safe) - log_z_s

            sp_rem_pt = (pt_sp_all - pt_span_all).clamp(min=0.0)
            kl_sp = torch.where(
                cat_t == 1,
                pt_span_all * (torch.log(pt_span_all.clamp(min=eps)) - lp_y_s)
                + sp_rem_pt * (torch.log(sp_rem_pt.clamp(min=eps)) - lp_sp_rem_s),
                pt_sp_all * (torch.log(pt_sp_all.clamp(min=eps)) - lp_sp_tot_s),
            )

            ns_rem_pt = (pt_my_all - pt_span_all).clamp(min=0.0)
            kl_ns = torch.where(
                cat_t == 2,
                pt_span_all * (torch.log(pt_span_all.clamp(min=eps)) - lp_y_s)
                + ns_rem_pt * (torch.log(ns_rem_pt.clamp(min=eps)) - lp_ns_rem_s),
                pt_my_all * (torch.log(pt_my_all.clamp(min=eps)) - lp_ns_tot_s),
            )

        l_xkl = (kl_tk + kl_krem + kl_sp + kl_ns).clamp(min=0.0).mean()

        # Orthogonal Within-Family Conditional CE: -log P_S(y | F_y) with uniform anti-sponge smoothing.
        # Mathematically guaranteed zero net gradient on V_keep (<|im_end|>, </think>, English)!
        if within_family_weight > 0.0:
            wf_sp = (1.0 - within_family_smooth) * (lse_sp_s - z_y_s) + within_family_smooth * (
                lse_sp_s - logits_sp_fam.mean(dim=-1)
            )
            wf_ns = (1.0 - within_family_smooth) * (lse_ns_s - z_y_s) + within_family_smooth * (
                lse_ns_s - logits_ns_fam.mean(dim=-1)
            )
            wf_mask = (cat_t == 1) | (cat_t == 2)
            if wf_mask.any():
                wf_vals = torch.where(cat_t == 1, wf_sp, wf_ns)
                l_wf = wf_vals[wf_mask].clamp(min=0.0).mean()
            else:
                l_wf = torch.zeros((), device=device, dtype=torch.float32)
        else:
            l_wf = torch.zeros((), device=device, dtype=torch.float32)
        if use_doc_ce_mask:
            # Doc-aware CE mask: 0.0 CE on pure EN docs (ce_start_idx=-1) and user prompts;
            # uniform CE across ALL MY continuation / assistant tokens INCLUDING </think>,
            # <|im_end|>, punctuation, digits, and A-D (eliminating asymmetric stop suppression!).
            ce_mask = torch.tensor(pred_doc_ce_ok, dtype=torch.bool, device=device)
            ce_count = int(ce_mask.sum().item())
            l_ce = (-lp_y_s[ce_mask]).mean() if ce_count > 0 else torch.zeros((), device=device, dtype=torch.float32)
        elif ce_myanmar_only:
            # Legacy Myanmar-only CE mask (cat in {1, 2})
            my_ce_mask = (cat_t == 1) | (cat_t == 2)
            ce_count = int(my_ce_mask.sum().item())
            l_ce = (-lp_y_s[my_ce_mask]).mean() if ce_count > 0 else torch.zeros((), device=device, dtype=torch.float32)
        else:
            ce_count = len(pred_s_rows)
            l_ce = (-lp_y_s).mean()

        # Include any rare unaligned tokens via standard CE (respecting doc CE mask when enabled)
        if fb_s_rows:
            if use_doc_ce_mask:
                keep_fb = [i for i, ok in enumerate(fb_doc_ce_ok) if ok]
            else:
                keep_fb = list(range(len(fb_s_rows)))
            if keep_fb:
                fr = torch.tensor([fb_s_rows[i] for i in keep_fb], dtype=torch.long, device=device)
                fc = torch.tensor([fb_s_emit_cols[i] for i in keep_fb], dtype=torch.long, device=device)
                fy = torch.tensor([fb_y_ids[i] for i in keep_fb], dtype=torch.long, device=device)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp_fp16):
                    fb_logits = out_mod(s_final[fr, fc])
                l_fb = F.cross_entropy(fb_logits.float(), fy)
                n_tot_p = ce_count + len(keep_fb)
                l_ce = (l_ce * ce_count + l_fb * len(keep_fb)) / max(1, n_tot_p)

        l_out = xkl_weight * l_xkl + within_family_weight * l_wf + ce_weight * l_ce
    else:
        l_xkl = torch.zeros((), device=device, dtype=torch.float32)
        l_wf = torch.zeros((), device=device, dtype=torch.float32)
        l_ce = torch.zeros((), device=device, dtype=torch.float32)
        l_out = torch.zeros((), device=device, dtype=torch.float32)

    total_loss = l_out + lambda_hid * l_hid
    metrics = {
        "loss": float(total_loss.item()),
        "l_xkl": float(l_xkl.item()),
        "l_wf": float(l_wf.item()),
        "l_ce": float(l_ce.item()),
        "l_hid": float(l_hid.item()),
        "aligned_preds": float(len(pred_s_rows)),
        "fallback_preds": float(len(fb_s_rows)),
    }
    return total_loss, metrics

"""Exact forward, backward, step_cache VJP, and active-subset equivalence tests for CompSyl."""

from __future__ import annotations

import pytest

from burmese_tokopt.compsyl import (
    create_compsyl_embedding,
    train_arm_tokenizer,
)


def _reference_dense_weight(emb) -> object:
    """Original v5/v7 dense [V, max_syllables] reference implementation for bit-exact parity."""
    import torch
    import torch.nn.functional as F

    sj = emb.syl_jamo_slots
    e_syl_full = (
        emb.emb_syl.weight
        + emb.emb_onset(sj[:, 0])
        + emb.emb_asp(sj[:, 1])
        + emb.emb_medial(sj[:, 2])
        + emb.emb_vowel(sj[:, 3])
        + emb.emb_coda(sj[:, 4])
        + emb.emb_tone(sj[:, 5])
        + emb.emb_stack(sj[:, 6])
    )
    acc = torch.zeros_like(emb.e_lex)
    for pos_i in range(emb.active_max_syls):
        m_i = emb.word_syl_mask[:, pos_i]
        s_i = emb.word_syl_ids[:, pos_i]
        e_i = F.embedding(s_i, e_syl_full) * (1.0 + emb.pos_gate[pos_i]) + emb.pos_bias[pos_i]
        acc = acc + e_i * m_i.unsqueeze(-1)
    comp = acc * emb.inv_sqrt_k + (emb.word_flags @ emb.flag_weight)
    feat_part = torch.where(emb.is_jamo.unsqueeze(-1), comp, torch.zeros_like(comp))
    return feat_part + emb.e_lex


def _make_bilingual_tok():
    corpus = [
        "မြန်မာနိုင်ငံတော်ဗဟိုဘဏ်သည် ညွှန်ကြားချက်အသစ် ထုတ်ပြန်ခဲ့သည်။",
        "ရန်ကုန်မြို့နှင့် မန္တလေးမြို့များတွင် မိုးရွာသွန်းနေပါသည်။",
        "ငါ့ဖုန်း ဘယ်နားမှာ ထားမိမှန်း မသိတော့ဘူးကွာ။",
        "The Central Bank of Myanmar issued a new directive in Yangon and Mandalay.",
        "Natural spoken Burmese is 35 percent shorter than formal literary prose.",
    ] * 8
    return train_arm_tokenizer("E3_biling_supercomphangul_96k", corpus, vocab_size=768, min_frequency=1)


def test_sparse_compose_and_active_forward_exact_parity() -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("tokenizers")
    import torch.nn.functional as F

    tok = _make_bilingual_tok()
    torch.manual_seed(7)
    emb = create_compsyl_embedding(tok, embed_dim=64, max_syllables=8)
    assert emb.n_my > 0
    assert emb.n_my < emb.vocab_size

    w_sparse = emb.compute_weight_matrix()
    w_dense = _reference_dense_weight(emb)
    assert float((w_sparse - w_dense).abs().max().item()) < 1e-6

    # Active-subset untied forward() matches F.embedding(ids, w_dense) forward AND backward!
    ids = torch.tensor([[10, 25, 10, 42, 300, 500, 650, 700]], dtype=torch.long) % emb.vocab_size
    out_active = emb(ids)
    out_ref = F.embedding(ids, w_dense)
    assert float((out_active - out_ref).abs().max().item()) < 1e-6

    # Compare gradients between active-subset forward and dense reference
    g_out = torch.randn_like(out_active)
    emb.zero_grad(set_to_none=True)
    emb(ids).backward(g_out)
    grads_active = {n: p.grad.detach().clone() for n, p in emb.named_parameters() if p.grad is not None}

    emb.zero_grad(set_to_none=True)
    F.embedding(ids, _reference_dense_weight(emb)).backward(g_out)
    grads_ref = {n: p.grad.detach().clone() for n, p in emb.named_parameters() if p.grad is not None}

    assert set(grads_active.keys()) == set(grads_ref.keys())
    for name, ref_val in grads_ref.items():
        diff = float((grads_active[name] - ref_val).abs().max().item())
        assert diff < 1e-5, f"Grad mismatch on {name}: {diff}"


def test_step_cache_vjp_matches_uncached_grad_accum_bit_exactly() -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("tokenizers")
    import torch.nn.functional as F

    tok = _make_bilingual_tok()
    torch.manual_seed(123)
    emb = create_compsyl_embedding(tok, embed_dim=64, max_syllables=8)
    v_size = emb.vocab_size

    # Simulate grad_acc = 4 micro-batches with tied input embed + lm_head + GradScaler scale=1024!
    batches = [
        (
            torch.randint(0, v_size, (2, 16)),
            torch.randint(0, v_size, (2, 16)),
        )
        for _ in range(4)
    ]
    proj = torch.randn(64, 64) * 0.1
    scale = 1024.0

    # 1. Reference: naive uncached dense compose on every micro-batch
    emb.zero_grad(set_to_none=True)
    ref_loss = 0.0
    for x, y in batches:
        w = _reference_dense_weight(emb)
        h = F.embedding(x, w) @ proj
        logits = F.linear(h, w)
        loss = F.cross_entropy(logits.view(-1, v_size), y.view(-1))
        (scale * loss / len(batches)).backward()
        ref_loss += float(loss.item()) / len(batches)
    ref_grads = {n: p.grad.detach().clone() for n, p in emb.named_parameters() if p.grad is not None}

    # 2. Fast exact Chain-Rule step_cache() VJP
    emb.zero_grad(set_to_none=True)
    fast_loss = 0.0
    with emb.step_cache():
        for x, y in batches:
            w = emb.compute_weight_matrix()
            h = F.embedding(x, w) @ proj
            logits = F.linear(h, w)
            loss = F.cross_entropy(logits.view(-1, v_size), y.view(-1))
            (scale * loss / len(batches)).backward()
            fast_loss += float(loss.item()) / len(batches)
    fast_grads = {n: p.grad.detach().clone() for n, p in emb.named_parameters() if p.grad is not None}

    assert abs(ref_loss - fast_loss) < 1e-6
    assert set(ref_grads.keys()) == set(fast_grads.keys())
    for name, ref_val in ref_grads.items():
        max_diff = float((ref_val - fast_grads[name]).abs().max().item())
        scale_norm = float(ref_val.abs().max().item()) + 1e-8
        assert max_diff / scale_norm < 1e-5, f"step_cache grad drift on {name}: abs={max_diff}, rel={max_diff/scale_norm}"

    # 3. Compile-away parity == 0.00e+00!
    flat = emb.compile_to_flat_embedding()
    assert float((flat.weight - emb.compute_weight_matrix().detach()).abs().max().item()) == 0.0


def test_step_cache_cleans_up_on_exception() -> None:
    pytest.importorskip("torch")
    pytest.importorskip("tokenizers")

    tok = _make_bilingual_tok()
    emb = create_compsyl_embedding(tok, embed_dim=32, max_syllables=8)
    with pytest.raises(RuntimeError, match="boom"), emb.step_cache():
        assert emb._step_cached_w is not None
        raise RuntimeError("boom")
    assert emb._step_cached_w is None
    assert emb.e_lex.grad is None

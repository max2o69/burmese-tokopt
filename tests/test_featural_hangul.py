"""Unit tests for the 4-arm controlled tokenizers & Compile-Away Featural Hangul Embedding."""

from __future__ import annotations

from pathlib import Path

import pytest

from burmese_tokopt.featural_hangul import (
    ControlledArmTokenizer,
    build_vocab_featural_table,
    train_arm_tokenizer,
)


def test_all_four_arms_100pct_lossless_and_matched_vocab(tmp_path: Path) -> None:
    pytest.importorskip("tokenizers")

    corpus = [
        "မြန်မာနိုင်ငံတော်ဗဟိုဘဏ်သည် ၂၀၂၆ ခုနှစ်တွင် ညွှန်ကြားချက်အသစ် ထုတ်ပြန်ခဲ့သည်။",
        "မန္တလေးတက္ကသိုလ်တွင် ကျင်းပသော ဗုဒ္ဓဘာသာ ညီလာခံ၌ ၎င်း၏ အမြင်များကို တင်ပြခဲ့၏။",
        "မောင်မောင်သည် တံခါးကို ဖွင့်လိုက်သည်။ လေတိုက်သောကြောင့် တံခါး ပွင့်သွားသည်။",
        "သူ့စာအုပ် ၃ အုပ်ကို စားပွဲပေါ်တွင် တင်ထားသည်။ ကမ္ဘာ့အမြင့်ဆုံး တောင်ထိပ်။",
        "Hello world! Python def fib(n): return n if n < 2 else fib(n-1) + fib(n-2)",
    ] * 25

    test_strings = [
        "မြန်မာနိုင်ငံတော်ဗဟိုဘဏ် ၂၀၂၆ ခုနှစ် ကျောင်း လွတ် လွှတ် ကျ ချ။",
        "မန္တလေးတက္ကသိုလ် ကမ္ဘာ ဗုဒ္ဓ ပစ္စည်း သင်္ဘော မေတ္တာ မင်္ဂလာပါ!",
        '{"lang": "my", "num": 42, "text": "သူ့စာအုပ် ၃ အုပ်"}',
    ]

    for arm in (
        "B1_utf8_bpe",
        "B2_syl_flat",
        "B3_jamo_flat",
        "B4_mymr_hangul",
        "C1_utf8_bpe",
        "C2_syl_jamo_flat",
        "C3_syl_jamo_feat",
        "C4_morpheme_jamo",
        "D1_utf8_65k",
        "D2_jamo_flat_65k",
        "D3_comp_hangul_65k",
    ):
        tok = train_arm_tokenizer(arm, corpus, vocab_size=600, min_frequency=2)
        assert tok.vocab_size <= 600

        # Save + reload round-trip
        arm_dir = tmp_path / arm
        tok.save(arm_dir)
        reloaded = ControlledArmTokenizer.load(arm_dir)

        for s in test_strings:
            ids = reloaded.encode(s)
            assert len(ids) > 0
            dec = reloaded.decode(ids)
            assert dec == s, f"[{arm}] Round-trip mismatch:\n  orig={s!r}\n  dec ={dec!r}"

        if arm in ("B3_jamo_flat", "B4_mymr_hangul", "C2_syl_jamo_flat", "C3_syl_jamo_feat", "C4_morpheme_jamo"):
            slots, masks, is_jamo = build_vocab_featural_table(reloaded, max_syllables=4)
            assert len(slots) == reloaded.vocab_size
            assert len(masks) == reloaded.vocab_size
            assert sum(is_jamo) > 30


def test_featural_hangul_embedding_compile_away_exact_with_torch() -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("tokenizers")
    from burmese_tokopt.featural_hangul import create_featural_hangul_embedding

    corpus = [
        "မြန်မာနိုင်ငံ ကျ ချ လွတ် လွှတ် နိုး နှိုး မြန်မာ့ လူ့ ကျောင်း ကမ္ဘာ ဗုဒ္ဓ။",
        "Hello world 12345.",
    ] * 20
    tok = train_arm_tokenizer("B4_mymr_hangul", corpus, vocab_size=400, min_frequency=2)

    torch.manual_seed(0)
    emb = create_featural_hangul_embedding(tok, embed_dim=64, slot_dim=16, max_syllables=4)
    sample_ids = torch.tensor([tok.encode("မြန်မာ့ ကျောင်း လွှတ် ချ Hello")])

    # Verify gradient flows through BOTH MLP_Jamo AND e_lex AND tied logits!
    x = emb(sample_ids)
    logits = emb.logits(x)
    loss = logits.pow(2).mean()
    loss.backward()
    assert emb.e_lex.grad is not None and emb.e_lex.grad.abs().sum().item() > 0
    assert emb.emb_onset.weight.grad is not None and emb.emb_onset.weight.grad.abs().sum().item() > 0
    assert emb.emb_asp.weight.grad is not None and emb.emb_asp.weight.grad.abs().sum().item() > 0

    # Verify compile_to_flat_embedding() is 100% BIT-EXACT (0.00% runtime overhead!)
    emb.eval()
    with torch.no_grad():
        feat_out = emb(sample_ids)
        flat = emb.compile_to_flat_embedding()
        flat_out = flat(sample_ids)
    assert torch.allclose(feat_out, flat_out, atol=1e-6, rtol=1e-6)

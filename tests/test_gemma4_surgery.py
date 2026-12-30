"""Unit tests for Zero-Regression Gemma-4 Burmese Vocabulary Surgery."""

from __future__ import annotations

import json

import pytest

from burmese_tokopt.gemma4_surgery import extend_gemma4_tokenizer_burmese


def test_gemma4_zero_resize_surgery_preserves_english_and_roundtrips() -> None:
    tokenizers = pytest.importorskip("tokenizers")
    from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers

    # Build a minimal Gemma-4-style SentencePiece BPE tokenizer with <unused> slots!
    my_chars = sorted(set("မြန်မာနိုင်ငံတော်ဗဟိုဘဏ်စာအုပ်ကျောင်းသားရန်ကုန်မန္တလေးသည်။၊"))
    en_chars = list("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.,!?() ")
    vocab: dict[str, int] = {"<pad>": 0, "<bos>": 1, "<eos>": 2, "▁": 3}
    # Add 40 <unused100>..<unused139> slots + <unused0>..<unused9> reserved
    for k in range(10):
        vocab[f"<unused{k}>"] = len(vocab)
    for ch in en_chars + my_chars:
        if ch != " " and ch not in vocab:
            vocab[ch] = len(vocab)
    for k in range(100, 140):
        vocab[f"<unused{k}>"] = len(vocab)

    tok = Tokenizer(models.BPE(vocab=vocab, merges=[], byte_fallback=True))
    tok.normalizer = normalizers.Replace(" ", "▁")
    tok.pre_tokenizer = pre_tokenizers.Split(" ", behavior="merged_with_previous")
    tok.decoder = decoders.Sequence([decoders.Replace("▁", " "), decoders.ByteFallback(), decoders.Fuse()])
    base_json = tok.to_str()

    docs = [
        "မြန်မာနိုင်ငံတော် ရန်ကုန် မန္တလေး စာအုပ် ကျောင်းသား ဗဟိုဘဏ်။",
        "မြန်မာနိုင်ငံတော် ကျောင်းသား စာအုပ် မန္တလေး ရန်ကုန်သည်။",
    ] * 10

    res = extend_gemma4_tokenizer_burmese(
        base_json,
        docs,
        num_new_tokens=30,
        stage2_cross_space_tokens=8,
        reuse_unused_from=100,
        min_pair_freq=2,
    )
    # Zero resize: all 30 fit cleanly inside <unused100..139>!
    assert res.reused_unused_count == res.added_count
    assert res.appended_new_rows == 0
    assert res.final_vocab_size == len(vocab)
    assert res.added_count > 10

    ext_tok = tokenizers.Tokenizer.from_str(res.tokenizer_json)
    # 1. 100% Zero English Regression
    for en in ("Hello world 2026!", "def fib(n): return n", "Apple and orange."):
        assert ext_tok.encode(en, add_special_tokens=False).ids == tok.encode(en, add_special_tokens=False).ids
    # 2. 100% Lossless Burmese round-trip + compression win
    for my in docs[:2]:
        orig_ids = tok.encode(my, add_special_tokens=False).ids
        ext_ids = ext_tok.encode(my, add_special_tokens=False).ids
        assert len(ext_ids) < len(orig_ids)
        assert ext_tok.decode(ext_ids, skip_special_tokens=False) == my
    # 3. Every new token has exact valid teacher decomposition!
    for nid, (t_str, decomp) in res.new_token_map.items():
        assert len(decomp) >= 2
        assert json.loads(res.tokenizer_json)["model"]["vocab"][t_str] == nid

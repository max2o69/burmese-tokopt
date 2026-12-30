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
    # 3. Every new token has exact valid teacher decomposition & zero Burmese digits!
    for nid, (t_str, decomp) in res.new_token_map.items():
        assert len(decomp) >= 2
        assert json.loads(res.tokenizer_json)["model"]["vocab"][t_str] == nid
        assert not any(0x1040 <= ord(c) <= 0x1049 for c in t_str)

    # 4. Exact partition spec, span alignment, and 2-level CompHangul tables!
    from burmese_tokopt.gemma4_comphangul import (
        align_gemma4_spans,
        build_gemma4_comphangul_tables,
        build_gemma4_partition_spec,
    )

    spec = build_gemma4_partition_spec(base_json, res)
    assert spec.vocab_size == len(vocab)
    assert len(spec.new_ids) == res.added_count
    assert set(spec.new_ids).isdisjoint(set(spec.base_my_all_ids))
    assert spec.space_id not in set(spec.new_ids)

    al = align_gemma4_spans(docs[0], tok, ext_tok, prepend_bos=False)
    assert al.aligned_pred_count == len(al.student_ids) - 1
    assert al.aligned_hid_count == len(al.student_ids)

    ws_ids, ws_mask, w_flags, syl_slots, is_j = build_gemma4_comphangul_tables(spec.new_ids, res.new_token_map)
    assert len(ws_ids) == len(spec.new_ids)
    assert len(ws_mask) == len(spec.new_ids)
    assert len(w_flags) == len(spec.new_ids)
    assert sum(is_j) >= len(spec.new_ids) // 3
    assert len(syl_slots) >= 4



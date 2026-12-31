"""Unit tests for v7 Bilingual Free-Space Mymr-Jamo BPE and 4-flag CompHangul tables."""

from __future__ import annotations

import pytest

from burmese_tokopt.featural_hangul import build_word_syllable_table, train_arm_tokenizer


def test_bilingual_freespace_jamo_roundtrip_and_4flag_table() -> None:
    pytest.importorskip("tokenizers")
    docs = [
        "မြန်မာနိုင်ငံတော် ရန်ကုန် မန္တလေး စာအုပ် ကျောင်းသား ဖြစ်ပါသည်။",
        "မြန်မာနိုင်ငံတော် ကျောင်းသား စာအုပ် ဖြစ်ပါသည်။ ရန်ကုန် မန္တလေး။",
        "The quick brown fox jumps over the lazy dog in Yangon and Mandalay 2026.",
        "Open source Burmese tokenization solves the frontier token tax cleanly.",
    ] * 8

    tok = train_arm_tokenizer("E2_biling_freejamo_flat_96k", docs, vocab_size=700, min_frequency=2)

    for sample in docs[:4]:
        ids = tok.encode(sample)
        assert tok.decode(ids) == sample

    ws_ids, ws_mask, w_flags, syl_slots, is_jamo = build_word_syllable_table(tok, max_syllables=12)
    assert len(ws_ids) == tok.vocab_size
    assert len(ws_mask) == tok.vocab_size
    assert all(len(f) == 4 for f in w_flags)
    assert len(syl_slots) >= 4
    # Both Burmese (is_jamo=True) and English/non-MY (is_jamo=False) tokens coexist cleanly!
    assert any(is_jamo)
    assert any(not x for x in is_jamo)

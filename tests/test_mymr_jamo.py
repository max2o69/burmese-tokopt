"""Unit tests for Mymr-Jamo ("Burmese Hangul") 100% lossless phonemic featural transducer."""

from __future__ import annotations

from burmese_tokopt.mymr_jamo import (
    JAMO_ALPHABET_SIZE,
    SLOT_SIZES,
    extract_token_jamo_features,
    jamo_decode,
    jamo_encode,
    parse_myanmar_syllable,
    reconstruct_syllable,
)


def test_phonemic_illusions_resolved_cleanly() -> None:
    # 1. -ော် / -ေါ် must be atomic vowel (coda == ""), NEVER colliding with closed coda asat!
    f_taw = parse_myanmar_syllable("တော်")
    assert f_taw is not None
    assert f_taw.onset == "တ"
    assert f_taw.vowel == "\u1031\u102C\u103A"
    assert f_taw.coda == ""
    assert reconstruct_syllable(f_taw) == "တော်"

    f_kaw = parse_myanmar_syllable("ခေါ်")
    assert f_kaw is not None
    assert f_kaw.onset == "က" and f_kaw.aspirate == "stop_asp"
    assert f_kaw.vowel == "\u1031\u102B\u103A"
    assert f_kaw.coda == ""
    assert reconstruct_syllable(f_kaw) == "ခေါ်"

    # 2. -ို must be atomic vowel V_O, NOT i + u
    f_ko = parse_myanmar_syllable("ကို")
    assert f_ko is not None
    assert f_ko.vowel == "\u102D\u102F"
    assert reconstruct_syllable(f_ko) == "ကို"


def test_burmese_causative_aspiration_and_creaky_sandhi_morphology() -> None:
    # Causative stop-aspiration pair: ကျ (fall) vs ချ (drop) -> SAME onset/medial, ONLY aspirate differs!
    f_kya = parse_myanmar_syllable("ကျ")
    f_khya = parse_myanmar_syllable("ချ")
    assert f_kya is not None and f_khya is not None
    assert f_kya.onset == f_khya.onset == "က"
    assert f_kya.medial == f_khya.medial == "ျ"
    assert f_kya.aspirate == "plain" and f_khya.aspirate == "stop_asp"

    # Causative Ha-hto pair: လွတ် (free) vs လွှတ် (release) -> SAME onset/medial/coda, ONLY aspirate differs!
    f_lwat = parse_myanmar_syllable("လွတ်")
    f_hlwat = parse_myanmar_syllable("လွှတ်")
    assert f_lwat is not None and f_hlwat is not None
    assert f_lwat.onset == f_hlwat.onset == "လ"
    assert f_lwat.medial == f_hlwat.medial == "ွ"
    assert f_lwat.coda == f_hlwat.coda == "တ"
    assert f_lwat.aspirate == "plain" and f_hlwat.aspirate == "ha_hto"

    # Creaky-tone oblique/possessive sandhi: လူ (person) vs လူ့ (person's), နှင့် (with), သည့် (that)
    f_lu = parse_myanmar_syllable("လူ")
    f_lu_c = parse_myanmar_syllable("လူ့")
    assert f_lu is not None and f_lu_c is not None
    assert f_lu.onset == f_lu_c.onset == "လ" and f_lu.vowel == f_lu_c.vowel == "\u1030"
    assert f_lu.tone == "level" and f_lu_c.tone == "creaky"

    for nfc_creaky_coda in ("နှင့်", "သည့်", "ဖြင့်", "ကြောင့်", "မြင့်"):
        fp = parse_myanmar_syllable(nfc_creaky_coda)
        assert fp is not None, f"Failed parsing {nfc_creaky_coda}"
        assert fp.tone == "creaky"
        assert reconstruct_syllable(fp) == nfc_creaky_coda


def test_pali_stacks_kinzi_and_100pct_lossless_roundtrip() -> None:
    samples = [
        "မြန်မာနိုင်ငံတော်ဗဟိုဘဏ်သည် ၂၀၂၆ ခုနှစ်တွင် ညွှန်ကြားချက်အသစ် ထုတ်ပြန်ခဲ့သည်။",
        "မန္တလေးတက္ကသိုလ်တွင် ကျင်းပသော ဗုဒ္ဓဘာသာ ညီလာခံ၌ ၎င်း၏ အမြင်များကို တင်ပြခဲ့၏။",
        "မင်္ဂလာပါ! ပစ္စည်း ကမ္ဘာ ကျောင်း လွတ် လွှတ် ကျ ချ နိုး နှိုး။",
        '{"lang": "my", "code": "def f(x): return x + 1", "pua": "\uE000\uE005\uE0FF", "emoji": "🇲🇲"}',
        "ကွန်ပျူတာ ဖေ့စ်ဘွတ်ခ် ဘတ်စ်ကား ၁၂၃၄၅ ။ ၊ ၌ ၍ ၎ ၏",
    ]
    for s in samples:
        enc = jamo_encode(s)
        dec = jamo_decode(enc)
        assert dec == s, f"Round-trip mismatch:\n  orig={s!r}\n  dec ={dec!r}"

    # Verify Pali stacked syllable & 2-syllable Pali words parse directly into stack slot!
    from burmese_tokopt.mymr_jamo import parse_myanmar_syllables_in_chunk

    f_kinzi = parse_myanmar_syllable("င်္ဂ")
    assert f_kinzi is not None and f_kinzi.stack == "kinzi" and f_kinzi.onset == "ဂ"
    f_stack = parse_myanmar_syllable("န္တ")
    assert f_stack is not None and f_stack.onset == "န" and f_stack.stack == "\u1039တ"

    for pali_word in ("ကမ္ဘာ", "ဗုဒ္ဓ", "ပစ္စည်း", "သင်္ဘော", "မေတ္တာ", "မန္တ", "တက္က", "ဆန္ဒ"):
        parsed_list = parse_myanmar_syllables_in_chunk(pali_word)
        assert parsed_list is not None and len(parsed_list) >= 2, f"Failed Pali chunk parse: {pali_word}"
        assert "".join(reconstruct_syllable(f) for f in parsed_list) == pali_word

    # Verify token featural extraction works for multi-syllable Jamo tokens!
    enc_word = jamo_encode("မြန်မာ")
    feats = extract_token_jamo_features(enc_word)
    assert len(feats) == 2
    assert JAMO_ALPHABET_SIZE < 180
    assert SLOT_SIZES["aspirate"] == 4

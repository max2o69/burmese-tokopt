"""Tests for conservative Burmese normalization and losslessness contracts."""

from burmese_tokopt.normalize import (
    LosslessMode,
    NormalizeConfig,
    detect_zawgyi_probability,
    has_cousin_script_chars,
    normalize_text,
)
from burmese_tokopt.samples import MESSY_ZAWGYI_SAMPLE


def test_exact_mode_never_mutates_text() -> None:
    res = normalize_text(MESSY_ZAWGYI_SAMPLE, NormalizeConfig(mode=LosslessMode.EXACT))
    assert res.text == MESSY_ZAWGYI_SAMPLE
    assert res.changed is False
    assert res.actions == ()


def test_canonical_mode_preserves_valid_unicode() -> None:
    clean = "မင်္ဂလာပါ မြန်မာနိုင်ငံ။ ရန်ကုန်မြို့မှ မန္တလေးမြို့သို့။"
    res = normalize_text(clean, NormalizeConfig(mode=LosslessMode.CANONICAL))
    assert res.text == clean
    assert res.changed is False
    assert res.zawgyi_converted is False
    assert res.zawgyi_probability < 0.05


def test_canonical_mode_converts_high_confidence_zawgyi_and_hygiene() -> None:
    zg = "မဂၤလာပါ\u200b ျမန္မာႏိုင္ငံ  ၂၀၂၆"
    assert detect_zawgyi_probability(zg) > 0.95
    res = normalize_text(zg, NormalizeConfig(mode=LosslessMode.CANONICAL))
    assert res.zawgyi_converted is True
    assert res.text == "မင်္ဂလာပါ မြန်မာနိုင်ငံ 2026"
    assert "strip_invisible" in res.actions
    assert "burmese_digits_to_ascii" in res.actions
    assert "collapse_spaces" in res.actions


def test_canonical_mode_fixes_utn11_visual_order_pairs() -> None:
    # Asat before dot-below (\u103A\u1037 -> NFC \u1037\u103A) and anusvara before lower u (\u1036\u102F -> \u102F\u1036)
    non_canonical = "ကြောင\u103a\u1037 သ\u1036\u102fး"
    res = normalize_text(non_canonical, NormalizeConfig(mode=LosslessMode.CANONICAL))
    assert res.text == "ကြောင\u1037\u103a သ\u102f\u1036း"
    assert "fix_utn11_mark_pairs" in res.actions


def test_canonical_mode_respects_keep_digits() -> None:
    text = "၂၀၂၆ ခုနှစ်"
    res = normalize_text(text, NormalizeConfig(mode=LosslessMode.CANONICAL, normalize_digits=False))
    assert res.text == text


def test_cousin_script_guard_protects_shan_and_mon_text() -> None:
    # Shan text is protected statistically by ZawgyiDetector (p << 0.95)
    shan = "မႂ်ႇသုင်ၶႃႈ ၵိၼ်ၶဝ်ႈယဝ်ႉႁႃႉ ယူႇလီယူႇႁႃႉ"
    res_shan = normalize_text(shan, NormalizeConfig(mode=LosslessMode.CANONICAL))
    assert res_shan.zawgyi_probability < 0.05
    assert res_shan.zawgyi_converted is False
    assert res_shan.text == shan

    # Non-Zawgyi cousin-script codepoints (Mon U+105B..105D / Shan digits U+1090..1099) trigger guard
    mon = "မ္ၚဵုရအဴ ၜၝ ႐႑႒"
    assert has_cousin_script_chars(mon) is True
    res_mon = normalize_text(mon, NormalizeConfig(mode=LosslessMode.CANONICAL))
    assert res_mon.has_cousin_script_chars is True
    assert res_mon.zawgyi_converted is False


def test_short_string_guard_avoids_blind_zawgyi_conversion() -> None:
    short_zg = "မ်း"  # fewer than 8 Myanmar codepoints
    res = normalize_text(short_zg, NormalizeConfig(mode=LosslessMode.CANONICAL))
    assert res.zawgyi_converted is False


def test_corpus_cleaner_purges_mixed_unicode_and_zawgyi_docs_while_keeping_pali() -> None:
    from burmese_tokopt.corpus_cleaner import _ZAWGYI_RESIDUAL_RE, clean_burmese_corpus

    mixed_doc = (
        "မြန်မာနိုင်ငံတော်ဗဟိုဘဏ်သည် ၂၀၂၆ ခုနှစ်တွင် ညွှန်ကြားချက်အသစ် ထုတ်ပြန်ခဲ့သည်။\n"
        "စာအုပ္ကိုလည္း ၃ မ်ိဳး ထည့္သြင္းထားပါသည္။ နိုင္ငံတကာ သတင္းမ်ား။\n"
        "မန္တလေးတက္ကသိုလ်တွင် ကျင်းပသော ဗုဒ္ဓဘာသာ ညီလာခံ မင်္ဂလာပါ။"
    )
    pali_doc = "မန္တလေးတက္ကသိုလ်နှင့် ရန်ကုန်တက္ကသိုလ်တို့တွင် ဗုဒ္ဓဘာသာနှင့် မင်္ဂလာတရားတော်အကြောင်း သင်ကြားပို့ချလျက်ရှိသည်။"

    kept, stats = clean_burmese_corpus([mixed_doc, pali_doc], min_chars=20)
    assert stats.kept_docs == 2
    assert all(not _ZAWGYI_RESIDUAL_RE.search(doc) for doc in kept)
    assert "လည်း" in kept[0] and "နိုင်ငံ" in kept[0]
    assert "မန္တလေးတက္ကသိုလ်" in kept[1] and "ဗုဒ္ဓဘာသာ" in kept[1]


def test_contains_zawgyi_residue_catches_1060_1097_and_visual_e_without_false_positives() -> None:
    from burmese_tokopt.corpus_cleaner import contains_zawgyi_residue

    # Clean standard Unicode + Pali + medials + digits must pass cleanly
    clean_samples = [
        "မြန်မာနိုင်ငံတော်ဗဟိုဘဏ်သည် ၂၀၂၆ ခုနှစ်တွင် ညွှန်ကြားချက်အသစ် ထုတ်ပြန်ခဲ့သည်။",
        "မန္တလေးတက္ကသိုလ် ဗုဒ္ဓဘာသာ မင်္ဂလာ ကျောင်း ရွှေ ခွေး အေး သြော် ဧရာဝတီ ၎င်း",
    ]
    for s in clean_samples:
        assert contains_zawgyi_residue(s) is False, f"False positive on: {s}"

    # Subtle mixed-line Zawgyi signatures must be caught!
    zg_samples = [
        "တနဂၤေႏြသားသမီးမ်ား",
        "ဒါပေမယ့် လုံၿခဳံမႈ မရွိေတာ့",
        "အစိုးရက လယ္လုပ္ဖို႔ ႏြား ၂ ကောင်",
        "“ေပြာတာပါ”",
    ]
    for s in zg_samples:
        assert contains_zawgyi_residue(s) is True, f"Missed Zawgyi: {s}"

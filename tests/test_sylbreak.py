"""Tests for lossless Burmese syllable segmentation."""

import pytest

from burmese_tokopt.samples import MESSY_ZAWGYI_SAMPLE, PARALLEL_MY, REPEATED_ENTITY_REPORT
from burmese_tokopt.sylbreak import burmese_syllables, count_burmese_syllables, segment_syllables


@pytest.mark.parametrize(
    "text",
    [
        "",
        "   \n\t  ",
        "Hello world 123!",
        "မင်္ဂလာပါ",
        "မြန်မာနိုင်ငံ",
        "ရန်ကုန်မြို့မှ မန္တလေးမြို့သို့",
        "တက္ကသိုလ် ဗုဒ္ဓ ပြဿနာ ၎င်း ယောက်ျား",
        "ကွန်ပျူတာ (Computer) ၂၀၂၆ ခုနှစ် ၁၅ ရက်နေ့။",
        "မောင်အောင်\nLines\twith\r\nmixed emojis 🚀 နှင့် စာသား။",
        "\u1031က",  # noisy orphaned leading vowel sign
        PARALLEL_MY,
        MESSY_ZAWGYI_SAMPLE,
        REPEATED_ENTITY_REPORT,
    ],
)
def test_exact_roundtrip_and_offsets(text: str) -> None:
    spans = segment_syllables(text)
    assert "".join(sp.text for sp in spans) == text
    pos = 0
    for sp in spans:
        assert sp.start == pos
        assert sp.end == pos + len(sp.text)
        assert text[sp.start : sp.end] == sp.text
        pos = sp.end
    assert pos == len(text)


def test_expected_burmese_syllables() -> None:
    assert burmese_syllables("မြန်မာနိုင်ငံ") == ["မြန်", "မာ", "နိုင်", "ငံ"]
    assert burmese_syllables("ရန်ကုန်မြို့") == ["ရန်", "ကုန်", "မြို့"]
    assert burmese_syllables("ကျေးဇူးတင်ပါတယ်") == ["ကျေး", "ဇူး", "တင်", "ပါ", "တယ်"]
    assert burmese_syllables("မင်္ဂလာပါ") == ["မင်္ဂ", "လာ", "ပါ"]
    assert burmese_syllables("မန္တလေး") == ["မန္တ", "လေး"]
    assert burmese_syllables("တက္ကသိုလ်") == ["တက္က", "သိုလ်"]
    assert burmese_syllables("၎င်း") == ["၎င်း"]


def test_syllable_count_excludes_digits_and_english() -> None:
    assert count_burmese_syllables("၂၀၂၆ ခုနှစ် GPT-5") == 2

"""Validation tests for BLiMP-Myanmar-Spoken-120 and Myanmar-Soul-DPO-120 datasets."""

from __future__ import annotations

import json
import unicodedata
from collections import Counter
from pathlib import Path

from burmese_tokopt.normalize import detect_zawgyi_probability

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_blimp_myanmar_spoken_120_integrity() -> None:
    path = REPO_ROOT / "data" / "blimp_myanmar_spoken_120.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 120
    cats = Counter(r["category"] for r in rows)
    assert len(cats) == 6
    assert all(cnt == 20 for cnt in cats.values()), f"Expected 20 per category, got {cats}"
    ids = {r["id"] for r in rows}
    assert len(ids) == 120
    for r in rows:
        g, b = r["sentence_good"], r["sentence_bad"]
        assert g != b
        assert unicodedata.normalize("NFC", g) == g
        assert unicodedata.normalize("NFC", b) == b
        # Guard against Zawgyi visual-order / Zawgyi-only codepoints (short spoken 'အဲ့' triggers ~0.69 myanmartools prior)
        assert detect_zawgyi_probability(g) < 0.90, f"Zawgyi detected in {r['id']} good"
        assert detect_zawgyi_probability(b) < 0.90, f"Zawgyi detected in {r['id']} bad"
        assert not any(0x1060 <= ord(c) <= 0x1097 for c in g + b), f"Zawgyi codepoint in {r['id']}"


def test_myanmar_soul_dpo_120_integrity() -> None:
    path = REPO_ROOT / "data" / "myanmar_soul_dpo_120.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 120
    ids = {r["id"] for r in rows}
    assert len(ids) == 120
    regs = Counter(r["register"] for r in rows)
    assert set(regs.keys()) == {"casual_ngar_nin", "casual_ngar_min", "polite_kinship", "pro_drop"}
    total_chosen_chars = 0
    total_rejected_chars = 0
    for r in rows:
        for field in ("user", "chosen", "rejected"):
            txt = r[field]
            assert txt.strip()
            assert unicodedata.normalize("NFC", txt) == txt
            assert detect_zawgyi_probability(txt) < 0.5, f"Zawgyi detected in {r['id']}.{field}"
        assert r["chosen"] != r["rejected"]
        # Soulful spoken replies should not contain stiff literary full stop ။
        assert "။" not in r["chosen"], f"Stiff full stop in chosen {r['id']}"
        total_chosen_chars += len(r["chosen"])
        total_rejected_chars += len(r["rejected"])
    # Natural spoken replies should be dramatically shorter than literary AI slop!
    assert total_chosen_chars < 0.55 * total_rejected_chars


def test_myanmar_soul_dpo_200_integrity_and_zero_live_leak() -> None:
    path = REPO_ROOT / "data" / "myanmar_soul_dpo_200.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 200
    ids = {r["id"] for r in rows}
    assert len(ids) == 200
    # Last 20 must remain exact soul_101..soul_120 apples-to-apples held-out eval split!
    assert [r["id"] for r in rows[180:]] == [f"soul_{i:03d}" for i in range(101, 121)]
    regs = Counter(r["register"] for r in rows[:180])
    assert regs["practical_spoken_qa"] == 35
    assert regs["hard_semantic_neg"] == 25

    # Exact zero overlap against the 16 live unseen eval prompts
    live_prompts = {
        "မိုးရွာနေတုန်း လမ်းလျှောက်ရင်း ဖုန်းရေစိုသွားပြီဟာ",
        "နှိုးစက်ငါးခါလောက်ပိတ်ပြီး ပြန်အိပ်ပျော်သွားတာ အခုနောက်ကျနေပြီ",
        "ညသန်းခေါင်ကြီး ခေါက်ဆွဲပြုတ်စားချင်နေတာ နင်သာဆိုစားမလား",
        "ငါ့ထီးငှားသွားပြီး တစ်ပတ်ရှိပြီ ပြန်မပေးသေးဘူးနော်",
        "ဟယ် ငါသူငယ်ချင်းမွေးနေ့ လုံးဝမေ့သွားပြီ ဘယ်လိုလုပ်ရမလဲ",
        "ranked ပွဲအနိုင်ရခါနီးကျမှ မီးပျက်ပြီး Wi-Fi ပြုတ်သွားပြီကွာ",
        "မိုးနည်းနည်းရွာတာနဲ့ Grab ဈေးက နှစ်ဆတက်သွားပြီကွာ",
        "client ကို demo ပြခါနီးကျမှ app က crash သွားတယ်ကွ",
        "မင်းဆံပင်အသစ်ညှပ်ထားတာ ကြည့်ကောင်းရဲ့လား မှန်မှန်ပြော",
        "အစ်ကို ရန်ကုန်မှာ ရှမ်းခေါက်ဆွဲကောင်းတဲ့ဆိုင်လေး ညွှန်းပေးပါဦး",
        "အစ်မ မနေ့က slide တွေကူပြင်ပေးတာ တကယ်ကျေးဇူးတင်ပါတယ်နော်",
        "ဆရာ အင်္ဂလိပ်စာ speaking တိုးတက်အောင် ဘယ်လိုလေ့ကျင့်ရင်ကောင်းမလဲ",
        "အိပ်ချင်နေပြီလား",
        "ဒီနေ့ အပြင်ဘယ်သွားဖြစ်လဲ",
        "ပုဂံမြို့က မြန်မာနိုင်ငံရဲ့ ဘယ်တိုင်းဒေသကြီးထဲမှာရှိတာလဲ တိုတိုပြောပြပါ",
        "ကော်ဖီတစ်ခွက် ၃၅၀၀ ကျပ်ဆို ၄ ခွက်ဝယ်ရင် စုစုပေါင်း ဘယ်လောက်ကျမလဲ",
    }
    for r in rows:
        assert r["user"] not in live_prompts, f"Live eval prompt leaked into {r['id']}"
        assert "။" not in r["chosen"], f"Stiff full stop in chosen {r['id']}"
        for field in ("user", "chosen", "rejected"):
            txt = r[field]
            assert unicodedata.normalize("NFC", txt) == txt
            assert detect_zawgyi_probability(txt) < 0.90, f"Zawgyi detected in {r['id']}.{field}"
            assert not any(0x1060 <= ord(c) <= 0x1097 for c in txt)


def test_myanmar_soul_dpo_260_integrity_and_zero_live_leak() -> None:
    path = REPO_ROOT / "data" / "myanmar_soul_dpo_260.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 260
    assert len({r["id"] for r in rows}) == 260
    assert [r["id"] for r in rows[240:]] == [f"soul_{i:03d}" for i in range(101, 121)]
    tags = Counter(r.get("source_tag", "") for r in rows[:240])
    assert tags["kinship_role_sym"] == 30
    assert tags["colloquial_idiom_qa"] == 30
    for r in rows:
        assert "။" not in r["chosen"], f"Stiff full stop in chosen {r['id']}"
        for field in ("user", "chosen", "rejected"):
            txt = r[field]
            assert unicodedata.normalize("NFC", txt) == txt
            assert detect_zawgyi_probability(txt) < 0.90, f"Zawgyi detected in {r['id']}.{field}"
            assert not any(0x1060 <= ord(c) <= 0x1097 for c in txt)


def test_myanmar_soul_multiturn_v12_integrity() -> None:
    path = REPO_ROOT / "data" / "myanmar_soul_multiturn_v12.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) >= 75
    assert len({r["id"] for r in rows}) == len(rows)
    total_asst = 0
    for r in rows:
        msgs = r["messages"]
        assert len(msgs) >= 4 and len(msgs) % 2 == 0
        for idx, m in enumerate(msgs):
            expected_role = "user" if idx % 2 == 0 else "assistant"
            assert m["role"] == expected_role
            txt = m["content"]
            assert txt.strip()
            assert unicodedata.normalize("NFC", txt) == txt
            assert not any(0x1060 <= ord(c) <= 0x1097 for c in txt)
            if expected_role == "assistant":
                total_asst += 1
                assert "။" not in txt, f"Stiff full stop in {r['id']} turn {idx}"
                assert "**" not in txt and "ညီ/မ" not in txt and "လူကြီးမင်း" not in txt
    assert total_asst >= 210

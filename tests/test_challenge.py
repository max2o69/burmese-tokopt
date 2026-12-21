"""Tests for the 40-item Burmese Minimal-Pair Challenge Set and evaluator."""

from __future__ import annotations

import re

from typer.testing import CliRunner

from burmese_tokopt.cli import app
from burmese_tokopt.eval_challenge import (
    evaluate_challenge_set,
    expand_alias_header,
    load_challenge_set,
    render_markdown_report,
)
from burmese_tokopt.selective import selective_translate


class _FakePolarityAwareTranslator:
    """Stub translator that preserves ZXQ placeholders and basic Burmese negation markers."""

    @property
    def name(self) -> str:
        return "fake-polarity-mt"

    @property
    def license_id(self) -> str:
        return "MIT"

    def translate_batch(
        self,
        texts: list[str],
        src_lang: str = "my",
        tgt_lang: str = "en",
    ) -> list[str]:
        out: list[str] = []
        for t in texts:
            phs = " ".join(re.findall(r"ZXQ\d+X", t))
            if "မစားမီ" in t or "မလုပ်ခင်" in t:
                out.append(f"Do this before action {phs}.")
            elif "စားပြီးမှ" in t:
                out.append(f"Do this after meal {phs}.")
            elif "မထိုးခဲ့ပါ" in t or "မအောင်မြင်" in t or "မတက်ဖြစ်ဘူး" in t:
                out.append(f"Did not succeed {phs}.")
            else:
                out.append(f"Translated text {phs}.")
        return out


def test_challenge_dataset_integrity() -> None:
    items = load_challenge_set()
    assert len(items) == 40
    ids = [it.id for it in items]
    assert len(set(ids)) == 40
    categories = {it.category for it in items}
    assert {
        "negation",
        "entity_honorific",
        "digits_currency",
        "diglossia_register",
        "quotes_ids",
        "pali_stacked",
        "kinship",
        "code_switched",
        "zawgyi_noise",
        "cousin_script_guard",
        "repeated_entity",
    }.issubset(categories)


def test_cousin_script_guard_skips_burmese_mt_on_shan_and_mon() -> None:
    shan = "မႂ်ႇသုင်ၶႃႈ ၵိၼ်ၶဝ်ႈယဝ်ႉႁႃႉ ယူႇလီယူႇႁႃႉ"
    res = selective_translate(shan, _FakePolarityAwareTranslator(), tokenizer="o200k_base")
    assert res.text == shan
    assert res.translated_sentences == 0


def test_expand_alias_header_roundtrips() -> None:
    aliased = "[Map: @1=မြန်မာနိုင်ငံတော်ဗဟိုဘဏ်; @2=တိုင်းဒေသကြီး]\n@1 in ရန်ကုန်@2."
    assert expand_alias_header(aliased) == "မြန်မာနိုင်ငံတော်ဗဟိုဘဏ် in ရန်ကုန်တိုင်းဒေသကြီး."


def test_challenge_evaluator_with_stub_mt_achieves_high_survival_and_markdown() -> None:
    items = load_challenge_set()
    report = evaluate_challenge_set(
        items,
        tokenizer="o200k_base",
        translator=_FakePolarityAwareTranslator(),
    )
    by_name = {s.strategy: s for s in report.strategies}
    assert by_name["selective_hybrid"].non_expansion_violations == 0
    assert by_name["selective_hybrid"].cousin_script_intact == 2
    assert by_name["selective_hybrid"].entity_survival_pct == 100.0
    assert by_name["selective_alias"].entity_survival_pct == 100.0
    assert by_name["selective_hybrid"].polarity_passed == by_name["selective_hybrid"].polarity_total

    md = render_markdown_report(report)
    assert "| `selective_hybrid` |" in md
    assert "| `selective_alias` |" in md


def test_span_regression_health_ministry_and_ko_kyaw_zin() -> None:
    from burmese_tokopt.spans import detect_protected_spans

    s1 = "ကျန်းမာရေးဝန်ကြီးဌာနသည် ရှမ်းပြည်နယ် နှင့် မွန်ပြည်နယ် ရှိ ဆေးရုံများသို့ ဆေးဝါးများ ပေးပို့ခဲ့သည်။"
    s2 = "ကိုကျော်ဇင်က ဒီလအတွက် ကျပ် 50,000 ပေးချေခဲ့တယ်။"
    assert "ကျန်းမာရေးဝန်ကြီးဌာန" in [s.text for s in detect_protected_spans(s1)]
    assert "ကိုကျော်ဇင်" in [s.text for s in detect_protected_spans(s2)]


def test_cli_eval_challenge_offline() -> None:
    runner = CliRunner()
    r = runner.invoke(app, ["eval-challenge"])
    assert r.exit_code == 0, r.output
    assert "40 items" in r.output
    assert "canonical_alias" in r.output

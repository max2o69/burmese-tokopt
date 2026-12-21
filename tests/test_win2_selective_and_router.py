"""Tests for Win 2: protected spans, Burglish baseline, selective translation, and router."""

from __future__ import annotations

import re

from typer.testing import CliRunner

from burmese_tokopt.cli import app
from burmese_tokopt.normalize import LosslessMode
from burmese_tokopt.romanize import romanize_burmese
from burmese_tokopt.router import route_compression
from burmese_tokopt.samples import PARALLEL_EN, PARALLEL_MY, REPEATED_ENTITY_REPORT
from burmese_tokopt.selective import selective_translate
from burmese_tokopt.spans import SpanProtectConfig, detect_protected_spans
from burmese_tokopt.tokenizers import get_tokenizer


class _FakeCompactTranslator:
    """Deterministic stub translator preserving ZXQ placeholders in compact English."""

    @property
    def name(self) -> str:
        return "fake-compact-mt"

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
            # Extract placeholders (simulate lowercase drift on one to test case-insensitive restore)
            phs = re.findall(r"ZXQ\d+X", t)
            if phs:
                rendered = [p.lower() if i == 0 else p for i, p in enumerate(phs)]
                out.append("Travel info: " + " to ".join(rendered) + ".")
            else:
                out.append("Short English translation.")
        return out


class _FakeDroppingTranslator:
    """Adversarial stub translator that drops placeholders to verify fallback safety."""

    @property
    def name(self) -> str:
        return "fake-dropping-mt"

    @property
    def license_id(self) -> str:
        return "MIT"

    def translate_batch(
        self,
        texts: list[str],
        src_lang: str = "my",
        tgt_lang: str = "en",
    ) -> list[str]:
        return ["Oops dropped all entity placeholders." for _ in texts]


class _FakeBloatedTranslator:
    """Adversarial stub translator that returns verbose output to test non-expansion routing."""

    @property
    def name(self) -> str:
        return "fake-bloated-mt"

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
            out.append(("very long verbose expanded English filler words " * 20) + phs)
        return out


def test_protected_spans_entities_dates_quotes_and_no_overlaps() -> None:
    sentence = (
        'မောင်အောင်သည် ရန်ကုန်မြို့မှ မန္တလေးမြို့သို့ ဒီဇင်ဘာလ ၁၅ ရက်နေ့တွင် '
        '"မြန်မာ AI" နှင့် INV-2026-042 အတွက် ကျပ် ၅၀,၀၀၀ ဖြင့် သွားခဲ့သည်။'
    )
    spans = detect_protected_spans(sentence)
    texts = [s.text for s in spans]

    assert "မောင်အောင်" in texts
    assert "ရန်ကုန်မြို့" in texts
    assert "မန္တလေးမြို့" in texts
    assert "ဒီဇင်ဘာလ ၁၅ ရက်နေ့" in texts
    assert '"မြန်မာ AI"' in texts
    assert "INV-2026-042" in texts
    assert "ကျပ် ၅၀,၀၀၀" in texts

    # Verify exact offsets and strictly non-overlapping sorted order
    last_end = 0
    for sp in spans:
        assert sp.start >= last_end
        assert sentence[sp.start : sp.end] == sp.text
        last_end = sp.end


def test_protected_spans_on_financial_report_trims_particles() -> None:
    spans = detect_protected_spans(REPEATED_ENTITY_REPORT)
    texts = {s.text for s in spans}
    assert "မြန်မာနိုင်ငံတော်ဗဟိုဘဏ်" in texts
    assert "ရန်ကုန်တိုင်းဒေသကြီး" in texts
    assert "မန္တလေးတိုင်းဒေသကြီး" in texts


def test_romanize_burmese_ascii_and_reduces_tokens() -> None:
    assert romanize_burmese("မြန်မာနိုင်ငံ") == "myan mar naing ngan"
    assert romanize_burmese("မင်္ဂလာပါ") == "minga la par"

    rom = romanize_burmese(PARALLEL_MY)
    assert rom.isascii()
    enc = get_tokenizer("o200k_base")
    assert enc.count_tokens(rom) < enc.count_tokens(PARALLEL_MY)


def test_selective_translate_restores_all_protected_spans() -> None:
    sentence = "မောင်အောင်သည် ရန်ကုန်မြို့မှ မန္တလေးမြို့သို့ ဒီဇင်ဘာလ ၁၅ ရက်နေ့တွင် သွားခဲ့သည်။"
    res = selective_translate(sentence, _FakeCompactTranslator(), tokenizer="o200k_base")

    assert res.translated_sentences == 1
    assert res.fallback_sentences == 0
    assert "မောင်အောင်" in res.text
    assert "ရန်ကုန်မြို့" in res.text
    assert "မန္တလေးမြို့" in res.text
    assert "ဒီဇင်ဘာလ ၁၅ ရက်နေ့" in res.text
    assert "ZXQ" not in res.text.upper()


def test_selective_translate_falls_back_when_placeholder_dropped() -> None:
    sentence = "မောင်အောင်သည် ရန်ကုန်မြို့မှ မန္တလေးမြို့သို့ သွားခဲ့သည်။"
    res = selective_translate(sentence, _FakeDroppingTranslator(), tokenizer="o200k_base")

    assert res.translated_sentences == 0
    assert res.fallback_sentences == 1
    assert res.text == sentence  # exact untouched Burmese preserved!


def test_router_selects_selective_hybrid_and_respects_policy_guards() -> None:
    res = route_compression(
        PARALLEL_MY,
        mode=LosslessMode.SEMANTIC,
        tokenizer="o200k_base",
        translator=_FakeCompactTranslator(),
        allow_full_mt=False,
        include_exploratory_burglish=True,
        parallel_english=PARALLEL_EN,
    )
    by_name = {c.strategy: c for c in res.candidates}
    assert by_name["burglish_ascii"].eligible is False
    assert by_name["full_mt_pivot"].eligible is False
    assert by_name["selective_hybrid"].eligible is True
    assert res.winner.strategy == "selective_hybrid"
    assert res.winner.tokens <= res.original_tokens

    # When allow_full_mt=True, full_mt_pivot becomes eligible and wins if cheapest
    res_full = route_compression(
        PARALLEL_MY,
        mode=LosslessMode.SEMANTIC,
        tokenizer="o200k_base",
        translator=_FakeCompactTranslator(),
        allow_full_mt=True,
        parallel_english=PARALLEL_EN,
    )
    assert res_full.winner.strategy == "full_mt_pivot"
    assert res_full.winner.tokens <= res_full.original_tokens


def test_router_non_expansion_fallback_when_mt_bloats() -> None:
    res = route_compression(
        PARALLEL_MY,
        mode=LosslessMode.SEMANTIC,
        tokenizer="o200k_base",
        translator=_FakeBloatedTranslator(),
        allow_full_mt=True,
    )
    assert res.winner.tokens <= res.original_tokens
    assert res.winner.strategy in ("original", "canonical_hygiene", "exact_alias", "canonical_alias")


def test_router_selective_alias_compresses_repeated_protected_entities() -> None:
    res = route_compression(
        REPEATED_ENTITY_REPORT,
        mode=LosslessMode.SEMANTIC,
        tokenizer="o200k_base",
        translator=_FakeCompactTranslator(),
        allow_full_mt=False,
    )
    by_name = {c.strategy: c for c in res.candidates}
    assert "selective_alias" in by_name
    assert by_name["selective_alias"].tokens < by_name["selective_hybrid"].tokens
    assert res.winner.strategy == "selective_alias"
    assert res.winner.tokens < res.original_tokens


def test_custom_protected_terms() -> None:
    text = "ကွန်ပျူတာစနစ်အသစ်ကို စမ်းသပ်နေပါသည်။"
    spans = detect_protected_spans(text, SpanProtectConfig(custom_terms=("ကွန်ပျူတာစနစ်",)))
    assert any(s.text == "ကွန်ပျူတာစနစ်" and s.category == "custom" for s in spans)


def test_cli_win2_spans_compare_and_demo() -> None:
    runner = CliRunner()

    r_spans = runner.invoke(app, ["spans", PARALLEL_MY])
    assert r_spans.exit_code == 0, r_spans.output
    assert "မောင်အောင်" in r_spans.output

    r_cmp = runner.invoke(
        app,
        ["compare", PARALLEL_MY, "--english", PARALLEL_EN, "--show-outputs"],
    )
    assert r_cmp.exit_code == 0, r_cmp.output
    assert "burglish_ascii" in r_cmp.output
    assert "WINNER" in r_cmp.output

    r_demo = runner.invoke(app, ["demo"])
    assert r_demo.exit_code == 0, r_demo.output
    assert "Strategy Ladder & Protected Spans" in r_demo.output

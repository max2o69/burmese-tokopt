"""Tests for Win 4: structured output compression and deterministic QA accuracy scoring."""

from __future__ import annotations

from typer.testing import CliRunner

from burmese_tokopt.cli import app
from burmese_tokopt.eval_accuracy import qa_eligible_items, score_prediction
from burmese_tokopt.eval_challenge import load_challenge_set
from burmese_tokopt.samples import REPEATED_ENTITY_REPORT
from burmese_tokopt.structured import (
    build_indexed_prompt,
    measure_output_savings,
    reconstruct_structured_output,
)


def test_structured_output_reconstruction_and_major_savings() -> None:
    sp = build_indexed_prompt(
        REPEATED_ENTITY_REPORT,
        fields=["issuer", "regions", "date"],
    )
    assert "မြန်မာနိုင်ငံတော်ဗဟိုဘဏ်" in sp.text_to_id
    assert "ရန်ကုန်တိုင်းဒေသကြီး" in sp.text_to_id
    assert "မန္တလေးတိုင်းဒေသကြီး" in sp.text_to_id

    compact_raw = (
        "```json\n"
        f'{{"issuer": "{sp.text_to_id["မြန်မာနိုင်ငံတော်ဗဟိုဘဏ်"]}", '
        f'"regions": ["{sp.text_to_id["ရန်ကုန်တိုင်းဒေသကြီး"]}", '
        f'"{sp.text_to_id["မန္တလေးတိုင်းဒေသကြီး"]}"], '
        f'"date": "{sp.text_to_id["၂၀၂၆ ခုနှစ် ဒီဇင်ဘာလ ၁၅ ရက်နေ့"]}"}}\n'
        "```"
    )
    rebuilt, resolved = reconstruct_structured_output(compact_raw, sp.id_to_text)
    assert resolved == 4
    assert rebuilt["issuer"] == "မြန်မာနိုင်ငံတော်ဗဟိုဘဏ်"
    assert rebuilt["regions"] == ["ရန်ကုန်တိုင်းဒေသကြီး", "မန္တလေးတိုင်းဒေသကြီး"]
    assert rebuilt["date"] == "၂၀၂၆ ခုနှစ် ဒီဇင်ဘာလ ၁၅ ရက်နေ့"

    rep_o200k = measure_output_savings(compact_raw, sp.id_to_text, tokenizer="o200k_base")
    rep_cl100k = measure_output_savings(compact_raw, sp.id_to_text, tokenizer="cl100k_base")
    assert rep_o200k.savings_pct >= 50.0
    assert rep_cl100k.savings_pct >= 75.0


def test_qa_accuracy_scorer_catches_hallucinations_and_polarity_flips() -> None:
    items = {it.id: it for it in qa_eligible_items(load_challenge_set())}
    assert len(items) == 38

    # Hallucinated entities must FAIL
    assert score_prediction(items["ent_01a"], "Mnangagwa")[0] is False
    assert score_prediction(items["ent_01a"], "မောင်အောင်")[0] is True
    assert score_prediction(items["ent_03a"], "The National Bank of Lithuania")[0] is False
    assert score_prediction(items["ent_03a"], "မြန်မာနိုင်ငံတော်ဗဟိုဘဏ်")[0] is True

    # Alias resolution in prediction works seamlessly
    ctx = "[Map: @1=မြန်မာနိုင်ငံတော်ဗဟိုဘဏ်]\n@1 inspected branches."
    ok, resolved = score_prediction(items["ent_03a"], "@1", prompt_context=ctx)
    assert ok is True
    assert resolved == "မြန်မာနိုင်ငံတော်ဗဟိုဘဏ်"

    # Negation polarity flips & numeric magnitude errors must FAIL
    assert score_prediction(items["neg_01a"], "Yes, he signed it.")[0] is True
    assert score_prediction(items["neg_01a"], "No, he did not sign.")[0] is False
    assert score_prediction(items["neg_01b"], "No, U Thein Zaw did not sign.")[0] is True
    assert score_prediction(items["neg_01b"], "Yes")[0] is False
    assert score_prediction(items["num_01a"], "50,000 MMK")[0] is True
    assert score_prediction(items["num_01a"], "500,000 MMK")[0] is False
    assert score_prediction(items["zg_01a"], "It has come to an end.")[0] is False
    assert score_prediction(items["zg_01a"], "Technology has progressed rapidly.")[0] is True

    # Thinking tags stripped cleanly
    assert score_prediction(items["neg_02a"], "<think>checking</think>Before eating.")[0] is True


def test_cli_output_demo() -> None:
    runner = CliRunner()
    res = runner.invoke(app, ["output-demo"])
    assert res.exit_code == 0, res.output
    assert "Indexed Span-ID JSON" in res.output
    assert "မြန်မာနိုင်ငံတော်ဗဟိုဘဏ်" in res.output

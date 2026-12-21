"""Tests for exact-reversible repeated-span aliasing and CLI commands."""

import pytest
from typer.testing import CliRunner

from burmese_tokopt.alias import compress_aliases, decode_aliases
from burmese_tokopt.cli import app
from burmese_tokopt.samples import PARALLEL_MY, REPEATED_ENTITY_REPORT


@pytest.mark.parametrize("tokenizer", ["o200k_base", "cl100k_base"])
def test_alias_saves_tokens_and_roundtrips_exactly(tokenizer: str) -> None:
    res = compress_aliases(REPEATED_ENTITY_REPORT, tokenizer=tokenizer)
    assert res.applied is True
    assert res.compressed_tokens < res.original_tokens
    assert res.tokens_saved > 0
    assert decode_aliases(res.body, res.mapping) == REPEATED_ENTITY_REPORT


@pytest.mark.parametrize(
    "text",
    [
        "",
        "မင်္ဂလာပါ",
        PARALLEL_MY,
        "Short unique sentence with zero repetition.",
    ],
)
def test_alias_strict_non_expansion_on_non_repetitive_text(text: str) -> None:
    res = compress_aliases(text, tokenizer="o200k_base")
    assert res.compressed_tokens <= res.original_tokens
    assert decode_aliases(res.body, res.mapping) == text


def test_alias_collision_safety_when_symbols_exist_in_source() -> None:
    # Adversarial input already containing @, §, #, ~ and digits right next to repeated spans
    entity = "မြန်မာနိုင်ငံတော်ဗဟိုဘဏ်"
    adversarial = (
        f"Check @1 §1 #1 ~1: {entity}0 နှင့် {entity}10 သည် {entity} ၏ "
        f"မူဝါဒအတိုင်း {entity} တွင် ဆောင်ရွက်သည်။"
    )
    res = compress_aliases(adversarial, tokenizer="o200k_base")
    assert res.compressed_tokens <= res.original_tokens
    assert decode_aliases(res.body, res.mapping) == adversarial


def test_cli_smoke_demo_inspect_compress() -> None:
    runner = CliRunner()

    r_demo = runner.invoke(app, ["demo"])
    assert r_demo.exit_code == 0, r_demo.output
    assert "BYTE-EXACT PASS" in r_demo.output

    r_inspect = runner.invoke(app, ["inspect", "မြန်မာနိုင်ငံ", "--show-syllables"])
    assert r_inspect.exit_code == 0, r_inspect.output
    assert "o200k_base" in r_inspect.output

    r_comp = runner.invoke(app, ["compress", REPEATED_ENTITY_REPORT, "--mode", "exact"])
    assert r_comp.exit_code == 0, r_comp.output
    assert "PASS" in r_comp.output

"""Tests for the 3-line top-level drop-in API and MyanSyl CLI commands."""

from __future__ import annotations

import unicodedata
from pathlib import Path

import pytest
from typer.testing import CliRunner

import burmese_tokopt as btok
from burmese_tokopt.cli import app


def test_top_level_myansyl_and_tokenizer_dropin(tmp_path: Path) -> None:
    sample = "မြန်မာနိုင်ငံတော်ဗဟိုဘဏ်သည် ၂၀၂၇ ခုနှစ်တွင် ညွှန်ကြားချက်အသစ် ထုတ်ပြန်ခဲ့သည်။"
    nfc = unicodedata.normalize("NFC", sample)
    assert btok.myansyl_decode(btok.myansyl_encode(nfc)) == nfc

    pytest.importorskip("tokenizers")
    corpus = [
        sample,
        "ငါ့ဖုန်း ဘယ်နားမှာ ထားမိမှန်း မသိတော့ဘူး",
        "The Central Bank of Myanmar issued a new directive in 2027.",
    ] * 10
    tok = btok.train_myansyl_tokenizer(corpus, vocab_size=640, mode="bilingual_freespace", min_frequency=1)
    assert tok.decode(tok.encode(sample)) == nfc
    assert tok.decode(tok.encode("Hello 2027 world!")) == "Hello 2027 world!"

    save_dir = tmp_path / "myansyl_tok"
    tok.save(save_dir)
    loaded = btok.load_myansyl_tokenizer(save_dir)
    assert loaded.encode(sample) == tok.encode(sample)
    assert loaded.decode(loaded.encode(sample)) == nfc


def test_train_myansyl_invalid_mode() -> None:
    with pytest.raises(ValueError, match="Unknown mode"):
        btok.train_myansyl_tokenizer(["hello"], vocab_size=512, mode="nope")  # type: ignore[arg-type]


def test_cli_myansyl_demo_and_train_myansyl_tok(tmp_path: Path) -> None:
    runner = CliRunner()
    res = runner.invoke(app, ["myansyl-demo", "ရန်ကုန်မြို့တွင် မိုးရွာနေသည်။"])
    assert res.exit_code == 0, res.output
    assert "EXACT PASS" in res.output

    pytest.importorskip("tokenizers")
    corpus_file = tmp_path / "mini.txt"
    corpus_file.write_text(
        "မြန်မာနိုင်ငံတော်ဗဟိုဘဏ်သည် ညွှန်ကြားချက်အသစ် ထုတ်ပြန်ခဲ့သည်။\n"
        "The Central Bank of Myanmar issued a new directive.\n" * 6,
        encoding="utf-8",
    )
    out_dir = tmp_path / "out_tok"
    res2 = runner.invoke(
        app,
        ["train-myansyl-tok", str(corpus_file), "--out", str(out_dir), "--vocab-size", "640", "--min-freq", "1"],
    )
    assert res2.exit_code == 0, res2.output
    assert (out_dir / "tokenizer.json").exists()
    assert (out_dir / "arm_meta.json").exists()

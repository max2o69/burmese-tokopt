"""Offline unit tests for v2 Burmese tokenizer surgery and corpus cleaner."""

from __future__ import annotations

import json
import unicodedata
from pathlib import Path

import pytest

from burmese_tokopt.corpus_cleaner import clean_burmese_corpus

tokenizers = pytest.importorskip("tokenizers")


def _build_synthetic_qwen_base_tokenizer(tmp_path: Path) -> Path:
    """Create a realistic mini Qwen3-style ByteLevel BPE tokenizer.json with added_tokens gap."""
    from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers

    qwen_regex = (
        r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}"
        r"| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
    )
    tok = Tokenizer(models.BPE())
    tok.normalizer = normalizers.NFC()
    tok.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(tokenizers.Regex(qwen_regex), behavior="isolated"),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    tok.decoder = decoders.ByteLevel()

    # Train base tokenizer on English/code/Chinese ONLY (starving Burmese just like Qwen3!)
    seed_docs = [
        "Hello, world! It's 2026-12-22. Explain BPE tokenization in 2 sentences.",
        "def fib(n: int) -> int:\n    return n if n < 2 else fib(n - 1) + fib(n - 2)\n",
        '{"issuer": "E1", "regions": ["E2", "E3"], "amount": 50000}',
        "缅甸中央银行于2026年12月15日发布新指令以稳定外汇汇率。",
        "Mix 🚀 emojis, tabs\tand    spaces\n\nnewlines!",
    ] * 25

    trainer = trainers.BpeTrainer(
        vocab_size=500,
        min_frequency=2,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        special_tokens=[],
    )
    tok.train_from_iterator(seed_docs, trainer=trainer)
    tok.add_special_tokens(["<|endoftext|>", "<|im_start|>", "<|im_end|>"])

    raw = json.loads(tok.to_str())
    # Replicate Qwen3's exact storage layout: added_tokens live ONLY in added_tokens, not model.vocab
    for t in raw["added_tokens"]:
        raw["model"]["vocab"].pop(t["content"], None)

    out_file = tmp_path / "synthetic_qwen3_tokenizer.json"
    out_file.write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")
    return out_file


@pytest.mark.parametrize("mode", ["unconstrained", "syllable_only", "two_stage_superbpe"])
def test_extend_qwen_tokenizer_preserves_invariants_and_compresses_burmese(
    tmp_path: Path,
    mode: str,
) -> None:
    from burmese_tokopt.samples import PARALLEL_EN, PARALLEL_MY, REPEATED_ENTITY_REPORT
    from burmese_tokopt.tokenizer_surgery import audit_extended_tokenizer, extend_qwen_tokenizer

    base_path = _build_synthetic_qwen_base_tokenizer(tmp_path)
    orig_tok = tokenizers.Tokenizer.from_file(str(base_path))

    burmese_train = [
        REPEATED_ENTITY_REPORT,
        PARALLEL_MY,
        "မင်္ဂလာပါ မြန်မာနိုင်ငံ။ ရန်ကုန်မြို့မှ မန္တလေးမြို့သို့ သွားခဲ့သည်။",
        "ကျေးဇူးတင်ပါတယ် မန္တလေးတက္ကသိုလ် ပြဿနာ ၎င်း ဗုဒ္ဓဘာသာ။",
    ] * 15

    res = extend_qwen_tokenizer(
        base_path,
        burmese_train,
        mode=mode,  # type: ignore[arg-type]
        target_added_tokens=200,
        min_frequency=2,
    )
    assert res.actual_added_tokens > 40
    assert res.extended_vocab_size == res.first_new_token_id + res.actual_added_tokens

    eval_my = [PARALLEL_MY, REPEATED_ENTITY_REPORT, "မင်္ဂလာပါ မန္တလေးတက္ကသိုလ် ၎င်း ပြဿနာ။"]
    eval_en = [PARALLEL_EN]
    audit = audit_extended_tokenizer(
        base_path,
        res.tokenizer_json,
        mode=mode,
        first_new_token_id=res.first_new_token_id,
        eval_myanmar=eval_my,
        eval_english=eval_en,
    )

    assert audit.special_tokens_intact is True
    assert audit.non_myanmar_zero_regression is True
    assert audit.roundtrip_exact_rate == 100.0
    # UTF-8-atomic modes (syllable_only & two_stage_superbpe) produce ~0% broken UTF-8
    # (at most 2-3 lead-byte prefixes like 0xE1 0x80).
    if mode == "two_stage_superbpe":
        assert audit.invalid_utf8_tokens <= 3
        assert audit.unreachable_rate < 5.0
    elif mode == "syllable_only":
        assert audit.invalid_utf8_tokens <= 3
        assert audit.unreachable_rate < 15.0
    else:
        assert audit.unreachable_rate < 10.0

    # Verify dramatic Burmese token reduction vs base tokenizer
    base_my_tokens = sum(
        len(orig_tok.encode(unicodedata.normalize("NFC", s), add_special_tokens=False).ids)
        for s in eval_my
    )
    assert audit.myanmar_tokens < base_my_tokens * 0.45


def test_corpus_cleaner_dedup_cousin_spam_and_decontamination() -> None:
    eval_passages = [
        "မောင်အောင်သည် ၂၀၂၆ ခုနှစ် ဒီဇင်ဘာလ ၁၅ ရက်နေ့တွင် မန္တလေးတက္ကသိုလ်သို့ သွားခဲ့သည်။"
    ]
    raw_docs = [
        # Valid clean Burmese doc
        "မြန်မာနိုင်ငံတော်ဗဟိုဘဏ်သည် ၂၀၂၆ ခုနှစ်တွင် နိုင်ငံခြားငွေလဲလှယ်နှုန်း မူဝါဒအသစ် ထုတ်ပြန်ခဲ့သည်။",
        # Exact duplicate of doc 1
        "မြန်မာနိုင်ငံတော်ဗဟိုဘဏ်သည် ၂၀၂၆ ခုနှစ်တွင် နိုင်ငံခြားငွေလဲလှယ်နှုန်း မူဝါဒအသစ် ထုတ်ပြန်ခဲ့သည်။",
        # High-confidence Zawgyi doc -> should convert and keep!
        "မဂၤလာပါ\u200b ျမန္မာႏိုင္ငံတြင္\u200b ၂၀၂၆ ခုႏွစ္ အတြင္း နည္းပညာ ဖြံ့ျဖိဳးတိုးတက္မႈသည္ အရွိန္အဟုန္ျဖင့္ တိုးတက္လာခဲ့သည္။",
        # Shan cousin-script doc -> must drop!
        "မႂ်ႇသုင်ၶႃႈ ၵိၼ်ၶဝ်ႈယဝ်ႉႁႃႉ ယူႇလီယူႇႁႃႉ ၶဝ်ႈမႃးလႄႈ တၢင်းႁၵ်ႉမႂ်ႇသုင်ၶႃႈ",
        # Gambling spam -> must drop!
        "မြန်မာနိုင်ငံ၏ အကောင်းဆုံး ရှမ်းကိုးမီး အွန်လိုင်းကာစီနို ဂိမ်းများကို ယနေ့ပင် ကစားလိုက်ပါ။",
        # Contaminated doc containing held-out eval sentence -> must drop!
        "သတင်းအကျဉ်း။ မောင်အောင်သည် ၂၀၂၆ ခုနှစ် ဒီဇင်ဘာလ ၁၅ ရက်နေ့တွင် မန္တလေးတက္ကသိုလ်သို့ သွားခဲ့သည်။",
        # Too short -> must drop!
        "မင်္ဂလာပါ",
    ]
    kept, stats = clean_burmese_corpus(raw_docs, eval_texts_to_exclude=eval_passages, min_chars=30)
    assert stats.kept_docs == 2
    assert stats.dropped_duplicate == 1
    assert stats.dropped_cousin_script == 1
    assert stats.dropped_spam == 1
    assert stats.dropped_contaminated == 1
    assert stats.dropped_short == 1
    assert any("မြန်မာနိုင်ငံတွင်" in d for d in kept)


def test_corpus_cleaner_preserves_burmese_pali_wikipedia_while_dropping_shan() -> None:
    # Legitimate Burmese Wikipedia article containing Pali/Sanskrit codepoints (U+1050..1055)
    # and a tiny parenthetical Shan gloss (<5% cousin chars) must be KEPT!
    pali_wiki = (
        "မြန်မာနိုင်ငံ၏ သမိုင်းနှင့် ပါဠိစာပေဆိုင်ရာ အသုံးအနှုန်းများတွင် ၐ ၑ ၒ ကဲ့သို့သော "
        "အက္ခရာများ ပါဝင်ပြီး ရန်ကုန်မြို့နှင့် မန္တလေးမြို့တို့တွင် သင်ကြားလေ့လာကြသည်။"
    )
    true_shan = "မႂ်ႇသုင်ၶႃႈ ၵိၼ်ၶဝ်ႈယဝ်ႉႁႃႉ ယူႇလီယူႇႁႃႉ ၶဝ်ႈမႃးလႄႈ တၢင်းႁၵ်ႉမႂ်ႇသုင်ၶႃႈ"
    kept, stats = clean_burmese_corpus([pali_wiki, true_shan], min_chars=30)
    assert stats.kept_docs == 1
    assert stats.dropped_cousin_script == 1
    assert "ပါဠိစာပေ" in kept[0]


def test_export_hf_tokenizer_writes_valid_reusable_package(tmp_path: Path) -> None:
    from burmese_tokopt.samples import PARALLEL_MY, REPEATED_ENTITY_REPORT
    from burmese_tokopt.tokenizer_surgery import export_hf_tokenizer, extend_qwen_tokenizer

    base_path = _build_synthetic_qwen_base_tokenizer(tmp_path)
    # Simulate Qwen3-4B-Base config having extra <think>/</think> tokens right after tokenizer.json
    base_raw = json.loads(base_path.read_text(encoding="utf-8"))
    next_special = max(int(t["id"]) for t in base_raw["added_tokens"]) + 1
    cfg_path = tmp_path / "base_tokenizer_config.json"
    cfg_path.write_text(
        json.dumps(
            {
                "tokenizer_class": "Qwen2Tokenizer",
                "eos_token": "<|endoftext|>",
                "pad_token": "<|endoftext|>",
                "added_tokens_decoder": {
                    str(next_special): {"content": "<think>", "special": True},
                    str(next_special + 1): {"content": "</think>", "special": True},
                },
            }
        ),
        encoding="utf-8",
    )

    sres = extend_qwen_tokenizer(
        base_path,
        [REPEATED_ENTITY_REPORT, PARALLEL_MY] * 10,
        base_tokenizer_config_path=cfg_path,
        mode="two_stage_superbpe",
        target_added_tokens=160,
        min_frequency=2,
    )
    assert sres.first_new_token_id == next_special + 2
    out_dir = export_hf_tokenizer(
        sres,
        tmp_path / "exported_tok",
        base_model_id="Qwen/Qwen3-4B-Base",
        base_tokenizer_config_path=cfg_path,
        metadata={"corpus_docs": 20},
    )
    assert (out_dir / "tokenizer.json").exists()
    assert (out_dir / "tokenizer_config.json").exists()
    assert (out_dir / "surgery_metadata.json").exists()

    out_cfg = json.loads((out_dir / "tokenizer_config.json").read_text(encoding="utf-8"))
    assert out_cfg["tokenizer_class"] == "PreTrainedTokenizerFast"

    meta = json.loads((out_dir / "surgery_metadata.json").read_text(encoding="utf-8"))
    assert meta["first_new_token_id"] == next_special + 2
    assert meta["corpus_docs"] == 20

    reloaded = tokenizers.Tokenizer.from_file(str(out_dir / "tokenizer.json"))
    assert reloaded.token_to_id("<think>") == next_special
    assert reloaded.token_to_id("</think>") == next_special + 1
    enc = reloaded.encode(unicodedata.normalize("NFC", PARALLEL_MY), add_special_tokens=False)
    assert reloaded.decode(enc.ids) == unicodedata.normalize("NFC", PARALLEL_MY)

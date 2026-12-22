"""v2 Win 1: Controlled Burmese Tokenizer Surgery Sweep on Colab CPU (0 GPU units).

Streams a clean, deduplicated, decontaminated multi-domain Burmese corpus from:
  - ``HuggingFaceFW/fineweb-2`` (``mya_Mymr`` — modern web, news, spoken, code-switched)
  - ``wikimedia/wikipedia`` (``20231101.my`` — formal literary & encyclopedic)

Evaluates strictly on held-out parallel FLORES-200 passages from ``facebook/belebele``
(488 unique parallel ``mya_Mymr`` vs. ``eng_Latn`` passages) across 3 architectures:
  1. ``unconstrained`` (fixed Myanmar ``\\p{L}\\p{M}`` pre-tokenizer + ByteLevel BPE)
  2. ``syllable_only`` (Rust Myanmar orthographic syllable pre-tokenizer + BPE)
  3. ``two_stage_superbpe`` (Stage-1 clean syllables -> Stage-2 multi-syllable concept BPE)

Sweeps vocab additions: ``+1024``, ``+2048``, ``+4096``, ``+8192``, ``+16384``.
Prints Markdown comparison tables + JSON payload for plotting.
"""

from __future__ import annotations

import importlib
import json
import subprocess
import sys
import time
import unicodedata
from pathlib import Path
from typing import Any


def _ensure_installed() -> Path:
    repo_dir = Path("/content/burmese-tokopt")
    if not repo_dir.exists():
        print("Cloning max2o69/burmese-tokopt...", flush=True)
        subprocess.run(
            ["git", "clone", "-q", "https://github.com/max2o69/burmese-tokopt.git", str(repo_dir)],
            check=True,
        )
    else:
        subprocess.run(["git", "-C", str(repo_dir), "pull", "-q"], check=True)

    print("Installing burmese-tokopt[hf] + datasets...", flush=True)
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", f"{repo_dir}[hf]", "datasets"],
        check=True,
    )
    src_path = str(repo_dir / "src")
    if src_path not in sys.path:
        sys.path.insert(0, src_path)
    importlib.invalidate_caches()
    return repo_dir


def _load_parallel_belebele_flores() -> tuple[list[str], list[str]]:
    """Load 488 unique held-out parallel FLORES-200 passages (mya_Mymr vs eng_Latn)."""
    from datasets import load_dataset

    ds_my = load_dataset("facebook/belebele", "mya_Mymr", split="test")
    ds_en = load_dataset("facebook/belebele", "eng_Latn", split="test")

    my_by_link: dict[str, str] = {}
    en_by_link: dict[str, str] = {}
    for row in ds_my:
        key = f"{row['link']}::{row['question_number']}"
        my_by_link.setdefault(row["link"], row["flores_passage"])
        _ = key
    for row in ds_en:
        en_by_link.setdefault(row["link"], row["flores_passage"])

    common_links = sorted(set(my_by_link) & set(en_by_link))
    my_passages = [my_by_link[k] for k in common_links]
    en_passages = [en_by_link[k] for k in common_links]
    return my_passages, en_passages


def _stream_burmese_training_docs(
    *,
    fineweb_limit: int = 8000,
    wiki_limit: int = 4000,
) -> list[str]:
    """Stream raw Burmese documents from FineWeb-2 (web/spoken/news) + Wikipedia (formal)."""
    from datasets import load_dataset

    raw_docs: list[str] = []

    print(f"Streaming up to {fineweb_limit} docs from HuggingFaceFW/fineweb-2 (mya_Mymr)...", flush=True)
    fw = load_dataset("HuggingFaceFW/fineweb-2", name="mya_Mymr", split="train", streaming=True)
    for i, row in enumerate(fw):
        if i >= fineweb_limit:
            break
        txt = row.get("text") or ""
        if txt:
            raw_docs.append(txt[:8000])  # cap extreme outlier pages for balanced vocab

    print(f"Streaming up to {wiki_limit} docs from wikimedia/wikipedia (20231101.my)...", flush=True)
    try:
        wk = load_dataset("wikimedia/wikipedia", "20231101.my", split="train", streaming=True)
        for i, row in enumerate(wk):
            if i >= wiki_limit:
                break
            txt = row.get("text") or ""
            if txt:
                raw_docs.append(txt[:8000])
    except Exception as exc:  # noqa: BLE001
        print(f"Warning: Wikipedia stream skipped ({exc}); continuing with FineWeb-2.", flush=True)

    return raw_docs


def main() -> None:
    base_model = sys.argv[1] if len(sys.argv) > 1 else "Qwen/Qwen3-0.6B-Base"
    _ensure_installed()

    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer

    from burmese_tokopt.corpus_cleaner import clean_burmese_corpus
    from burmese_tokopt.sylbreak import count_burmese_syllables
    from burmese_tokopt.tokenizer_surgery import (
        SurgeryMode,
        audit_extended_tokenizer,
        extend_qwen_tokenizer,
    )

    t0 = time.perf_counter()
    base_tok_path = Path(hf_hub_download(base_model, "tokenizer.json"))
    orig_tok = Tokenizer.from_file(str(base_tok_path))
    print(f"Loaded base tokenizer {base_model} ({orig_tok.get_vocab_size(True)} tokens)", flush=True)

    # 1. Held-out parallel FLORES-200 eval (488 unique passages from Belebele)
    eval_my, eval_en = _load_parallel_belebele_flores()
    print(f"Loaded {len(eval_my)} held-out parallel FLORES-200 passages (mya_Mymr vs eng_Latn).", flush=True)

    # Compute exact baseline Qwen3 metrics on held-out FLORES-200
    base_my_toks = sum(len(orig_tok.encode(unicodedata.normalize("NFC", s), add_special_tokens=False).ids) for s in eval_my)
    base_en_toks = sum(len(orig_tok.encode(s, add_special_tokens=False).ids) for s in eval_en)
    base_my_syls = sum(count_burmese_syllables(unicodedata.normalize("NFC", s)) for s in eval_my)
    base_my_bytes = sum(len(unicodedata.normalize("NFC", s).encode("utf-8")) for s in eval_my)
    base_ratio = base_my_toks / base_en_toks
    base_tps = base_my_toks / base_my_syls
    base_bpt = base_my_bytes / base_my_toks
    print(
        f"Baseline {base_model}: MY={base_my_toks} tok | EN={base_en_toks} tok | "
        f"MY/EN={base_ratio:.2f}x | Tok/Syl={base_tps:.2f} | Bytes/Tok={base_bpt:.2f}\n",
        flush=True,
    )

    # 2. Stream, clean, deduplicate & decontaminate training corpus
    raw_docs = _stream_burmese_training_docs(fineweb_limit=8000, wiki_limit=4000)
    clean_docs, cstats = clean_burmese_corpus(
        raw_docs,
        eval_texts_to_exclude=eval_my,
        min_chars=50,
        min_burmese_ratio=0.40,
    )
    print(
        f"Cleaned corpus: kept {cstats.kept_docs}/{cstats.seen_docs} docs "
        f"({cstats.total_chars / 1e6:.2f}M chars | dup={cstats.dropped_duplicate}, "
        f"cousin={cstats.dropped_cousin_script}, spam={cstats.dropped_spam}, "
        f"contam={cstats.dropped_contaminated}) in {time.perf_counter() - t0:.1f}s\n",
        flush=True,
    )

    # 3. Run controlled sweep across architectures and added-vocab budgets
    sweep_plan: list[tuple[SurgeryMode, int]] = [
        ("syllable_only", 2048),
        ("syllable_only", 4096),
        ("syllable_only", 8192),
        ("unconstrained", 2048),
        ("unconstrained", 4096),
        ("unconstrained", 8192),
        ("unconstrained", 16384),
        ("two_stage_superbpe", 1024),
        ("two_stage_superbpe", 2048),
        ("two_stage_superbpe", 4096),
        ("two_stage_superbpe", 8192),
        ("two_stage_superbpe", 16384),
    ]

    results: list[dict[str, Any]] = []
    showcase_sample = "မြန်မာနိုင်ငံတော်ဗဟိုဘဏ်သည် ၂၀၂၆ ခုနှစ် ဒီဇင်ဘာလ ၁၅ ရက်နေ့တွင် ညွှန်ကြားချက်အသစ် ထုတ်ပြန်ခဲ့သည်။"
    orig_showcase_n = len(orig_tok.encode(unicodedata.normalize("NFC", showcase_sample), add_special_tokens=False).ids)

    print(
        "| Mode | +Tokens | MY Tok | MY/EN | vs Base | Tok/Syl | B/Tok | ValidUTF8% | Reach% | Util% | Safety |",
        flush=True,
    )
    print("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |", flush=True)
    print(
        f"| `base_qwen3` | 0 | {base_my_toks} | **{base_ratio:.2f}x** | 0.0% | {base_tps:.2f} | {base_bpt:.2f} | - | - | - | BASE |",
        flush=True,
    )

    best_super_8k_json: str | None = None
    best_super_16k_json: str | None = None

    for mode, budget in sweep_plan:
        ts = time.perf_counter()
        s1_ratio = 0.5 if budget <= 8192 else 0.35
        sres = extend_qwen_tokenizer(
            base_tok_path,
            clean_docs,
            mode=mode,
            target_added_tokens=budget,
            stage1_ratio=s1_ratio,
            min_frequency=3,
        )
        audit = audit_extended_tokenizer(
            base_tok_path,
            sres.tokenizer_json,
            mode=mode,
            first_new_token_id=sres.first_new_token_id,
            eval_myanmar=eval_my,
            eval_english=eval_en,
            reachability_sample_limit=2000,
        )
        dt = time.perf_counter() - ts
        reduction_pct = 100.0 * (base_my_toks - audit.myanmar_tokens) / base_my_toks
        safe_ok = (
            audit.special_tokens_intact
            and audit.non_myanmar_zero_regression
            and audit.roundtrip_exact_rate == 100.0
        )

        ext_tok = Tokenizer.from_str(sres.tokenizer_json)
        show_enc = ext_tok.encode(unicodedata.normalize("NFC", showcase_sample), add_special_tokens=False)
        show_pieces = [ext_tok.decoder.decode([t]) for t in show_enc.tokens]

        row = {
            "mode": mode,
            "target_added": budget,
            "actual_added": sres.actual_added_tokens,
            "stage1_added": sres.stage1_added_tokens,
            "stage2_added": sres.stage2_added_tokens,
            "extended_vocab_size": audit.extended_vocab_size,
            "myanmar_tokens": audit.myanmar_tokens,
            "english_tokens": audit.english_tokens,
            "my_to_en_ratio": round(audit.my_to_en_ratio, 3),
            "reduction_vs_base_pct": round(reduction_pct, 2),
            "tokens_per_syllable": round(audit.tokens_per_syllable, 3),
            "bytes_per_token": round(audit.bytes_per_token, 3),
            "invalid_utf8_pct": round(audit.invalid_utf8_pct, 2),
            "unreachable_rate_pct": round(audit.unreachable_rate, 2),
            "eval_utilization_pct": round(audit.new_token_utilization_pct, 2),
            "special_tokens_intact": audit.special_tokens_intact,
            "non_myanmar_zero_regression": audit.non_myanmar_zero_regression,
            "roundtrip_exact_rate": round(audit.roundtrip_exact_rate, 2),
            "elapsed_sec": round(dt, 1),
            "showcase_tokens": len(show_enc.ids),
            "showcase_pieces": show_pieces,
        }
        results.append(row)

        if mode == "two_stage_superbpe" and budget == 8192:
            best_super_8k_json = sres.tokenizer_json
        if mode == "two_stage_superbpe" and budget == 16384:
            best_super_16k_json = sres.tokenizer_json

        print(
            f"| `{mode}` | +{sres.actual_added_tokens} | {audit.myanmar_tokens} | "
            f"**{audit.my_to_en_ratio:.2f}x** | -{reduction_pct:.1f}% | "
            f"{audit.tokens_per_syllable:.2f} | {audit.bytes_per_token:.2f} | "
            f"{100.0 - audit.invalid_utf8_pct:.1f}% | {100.0 - audit.unreachable_rate:.1f}% | "
            f"{audit.new_token_utilization_pct:.1f}% | "
            f"{'PASS' if safe_ok else 'FAIL'} |",
            flush=True,
        )

    print(f"\n### Showcase Sentence Tokenization (Base Qwen3 = {orig_showcase_n} tokens):", flush=True)
    for label, tok_str in [
        ("two_stage_superbpe +8k", best_super_8k_json),
        ("two_stage_superbpe +16k", best_super_16k_json),
    ]:
        if tok_str:
            t_obj = Tokenizer.from_str(tok_str)
            enc = t_obj.encode(unicodedata.normalize("NFC", showcase_sample), add_special_tokens=False)
            pieces = [t_obj.decoder.decode([x]) for x in enc.tokens]
            print(f"- **{label} ({len(enc.ids)} tokens):** {' | '.join(pieces)}", flush=True)

    payload = {
        "base_model": base_model,
        "eval_passages": len(eval_my),
        "corpus_stats": {
            "seen_docs": cstats.seen_docs,
            "kept_docs": cstats.kept_docs,
            "total_chars": cstats.total_chars,
            "dropped_duplicate": cstats.dropped_duplicate,
            "dropped_cousin_script": cstats.dropped_cousin_script,
            "dropped_spam": cstats.dropped_spam,
            "dropped_contaminated": cstats.dropped_contaminated,
        },
        "baseline": {
            "myanmar_tokens": base_my_toks,
            "english_tokens": base_en_toks,
            "my_to_en_ratio": round(base_ratio, 3),
            "tokens_per_syllable": round(base_tps, 3),
            "bytes_per_token": round(base_bpt, 3),
            "showcase_tokens": orig_showcase_n,
        },
        "sweep": results,
    }
    print("\n===V2_SWEEP_JSON_START===", flush=True)
    print(json.dumps(payload, ensure_ascii=False), flush=True)
    print("===V2_SWEEP_JSON_END===", flush=True)


if __name__ == "__main__":
    main()

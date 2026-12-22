"""Build, verify (via transformers AutoTokenizer), and multi-domain audit polished v2 release tokenizers.

Runs cleanly on Google Colab CPU (0 GPU units, ~3 min):
  colab run -s burmese-v2-release --timeout 0 scripts/export_v2_release_tokenizers.py Qwen/Qwen3-4B-Base

Improvements over initial v2 Win 1 sweep:
  1. Uses the fixed ratio-based Pali-safe ``corpus_cleaner`` (recovers Burmese Wikipedia/Pali docs).
  2. Scales training corpus to 20,000 FineWeb-2 + 6,000 Burmese Wikipedia docs (~50M-65M chars).
  3. Builds on ``Qwen/Qwen3-4B-Base`` (full Qwen3 chat/thinking special-token set up to ID 151,668).
  4. Exports standard Hugging Face packages (``+4096`` and ``+8192``) and verifies end-to-end
     ``transformers.AutoTokenizer.from_pretrained(...)`` loading + ``apply_chat_template``.
  5. Evaluates across 3 distinct registers: Held-Out FLORES-200 (formal/encyclopedic),
     Spoken Burmese (myanma zaga), and Mixed/Pali/Literary challenge items.
"""

from __future__ import annotations

import importlib
import json
import shutil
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


def _load_parallel_flores() -> tuple[list[str], list[str]]:
    from datasets import load_dataset

    ds_my = load_dataset("facebook/belebele", "mya_Mymr", split="test")
    ds_en = load_dataset("facebook/belebele", "eng_Latn", split="test")
    my_map: dict[str, str] = {}
    en_map: dict[str, str] = {}
    for row in ds_my:
        my_map.setdefault(row["link"], unicodedata.normalize("NFC", row["flores_passage"]))
    for row in ds_en:
        en_map.setdefault(row["link"], row["flores_passage"])
    keys = sorted(set(my_map) & set(en_map))
    return [my_map[k] for k in keys], [en_map[k] for k in keys]


def _stream_large_burmese_corpus(
    eval_my: list[str],
    *,
    fineweb_limit: int = 20000,
    wiki_limit: int = 6000,
) -> tuple[list[str], Any]:
    from datasets import load_dataset

    from burmese_tokopt.corpus_cleaner import clean_burmese_corpus

    raw_docs: list[str] = []
    print(f"Streaming {fineweb_limit} FineWeb-2 (mya_Mymr) docs...", flush=True)
    fw = load_dataset("HuggingFaceFW/fineweb-2", name="mya_Mymr", split="train", streaming=True)
    for i, row in enumerate(fw):
        if i >= fineweb_limit:
            break
        if row.get("text"):
            raw_docs.append(row["text"][:8000])

    print(f"Streaming {wiki_limit} Burmese Wikipedia (20231101.my) docs...", flush=True)
    try:
        wk = load_dataset("wikimedia/wikipedia", "20231101.my", split="train", streaming=True)
        for i, row in enumerate(wk):
            if i >= wiki_limit:
                break
            if row.get("text"):
                raw_docs.append(row["text"][:8000])
    except Exception as exc:  # noqa: BLE001
        print(f"Note: Wikipedia stream skipped ({exc})", flush=True)

    return clean_burmese_corpus(
        raw_docs,
        eval_texts_to_exclude=eval_my,
        min_chars=50,
        min_burmese_ratio=0.40,
        max_cousin_script_ratio=0.05,
    )


def _measure_domain(tok: Any, texts: list[str]) -> dict[str, Any]:
    from burmese_tokopt.sylbreak import count_burmese_syllables

    tot_tok = 0
    tot_bytes = 0
    tot_syl = 0
    rt_ok = 0
    for s in texts:
        nfc = unicodedata.normalize("NFC", s)
        ids = tok.encode(nfc, add_special_tokens=False).ids
        if tok.decode(ids, skip_special_tokens=False) == nfc:
            rt_ok += 1
        tot_tok += len(ids)
        tot_bytes += len(nfc.encode("utf-8"))
        tot_syl += count_burmese_syllables(nfc)
    return {
        "tokens": tot_tok,
        "tok_per_syl": round(tot_tok / tot_syl, 3) if tot_syl else 0.0,
        "bytes_per_tok": round(tot_bytes / tot_tok, 2) if tot_tok else 0.0,
        "roundtrip_pct": round(100.0 * rt_ok / len(texts), 2) if texts else 100.0,
    }


def main() -> None:
    cli_arg = sys.argv[1] if (len(sys.argv) > 1 and not sys.argv[1].startswith("-")) else ""
    base_model = cli_arg or "Qwen/Qwen3-4B-Base"
    repo_dir = _ensure_installed()

    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer

    from burmese_tokopt.eval_challenge import load_challenge_set
    from burmese_tokopt.tokenizer_surgery import (
        audit_extended_tokenizer,
        export_hf_tokenizer,
        extend_qwen_tokenizer,
        verify_hf_autotokenizer_load,
    )

    t0 = time.perf_counter()
    base_tok_path = Path(hf_hub_download(base_model, "tokenizer.json"))
    base_cfg_path = Path(hf_hub_download(base_model, "tokenizer_config.json"))
    orig_tok = Tokenizer.from_file(str(base_tok_path))
    print(f"Base model: {base_model} | base vocab={orig_tok.get_vocab_size(True)}", flush=True)

    eval_my, eval_en = _load_parallel_flores()
    challenge_items = load_challenge_set(repo_dir / "data" / "burmese_minimal_pairs.jsonl")
    spoken_texts = [it.text for it in challenge_items if it.register == "spoken"]
    literary_texts = [it.text for it in challenge_items if it.register == "literary"]
    mixed_texts = [it.text for it in challenge_items if it.register == "mixed"]

    clean_docs, cstats = _stream_large_burmese_corpus(eval_my)
    print(
        f"Pali-safe cleaned corpus: kept {cstats.kept_docs}/{cstats.seen_docs} docs "
        f"({cstats.total_chars / 1e6:.2f}M chars | dup={cstats.dropped_duplicate}, "
        f"cousin={cstats.dropped_cousin_script}, spam={cstats.dropped_spam}, "
        f"contam={cstats.dropped_contaminated}) in {time.perf_counter() - t0:.1f}s\n",
        flush=True,
    )

    base_domains = {
        "flores_488": _measure_domain(orig_tok, eval_my),
        "spoken": _measure_domain(orig_tok, spoken_texts),
        "literary": _measure_domain(orig_tok, literary_texts),
        "code_switched": _measure_domain(orig_tok, mixed_texts),
    }
    base_en_tok = sum(len(orig_tok.encode(s, add_special_tokens=False).ids) for s in eval_en)
    print(
        f"Baseline {base_model}: FLORES MY/EN={base_domains['flores_488']['tokens'] / base_en_tok:.2f}x | "
        f"Spoken tok/syl={base_domains['spoken']['tok_per_syl']} | "
        f"Literary tok/syl={base_domains['literary']['tok_per_syl']} | "
        f"Code-switched tok/syl={base_domains['code_switched']['tok_per_syl']}\n",
        flush=True,
    )

    release_reports: list[dict[str, Any]] = []
    for budget, slug in [(4096, "qwen3-myanmar-superbpe-4k"), (8192, "qwen3-myanmar-superbpe-8k")]:
        ts = time.perf_counter()
        sres = extend_qwen_tokenizer(
            base_tok_path,
            clean_docs,
            base_tokenizer_config_path=base_cfg_path,
            mode="two_stage_superbpe",
            target_added_tokens=budget,
            stage1_ratio=0.5,
            min_frequency=3,
        )
        audit = audit_extended_tokenizer(
            base_tok_path,
            sres.tokenizer_json,
            mode="two_stage_superbpe",
            first_new_token_id=sres.first_new_token_id,
            eval_myanmar=eval_my,
            eval_english=eval_en,
            reachability_sample_limit=4000,
        )
        out_dir = Path("/content") / slug
        export_hf_tokenizer(
            sres,
            out_dir,
            base_model_id=base_model,
            base_tokenizer_config_path=base_cfg_path,
            metadata={
                "corpus_docs": cstats.kept_docs,
                "corpus_chars": cstats.total_chars,
                "flores_my_to_en_ratio": round(audit.my_to_en_ratio, 3),
                "valid_utf8_pct": round(100.0 - audit.invalid_utf8_pct, 2),
                "reachable_pct": round(100.0 - audit.unreachable_rate, 2),
            },
        )
        hf_check = verify_hf_autotokenizer_load(out_dir, base_model)
        shutil.make_archive(str(out_dir), "zip", root_dir=str(out_dir))

        ext_tok = Tokenizer.from_str(sres.tokenizer_json)
        domains = {
            "flores_488": _measure_domain(ext_tok, eval_my),
            "spoken": _measure_domain(ext_tok, spoken_texts),
            "literary": _measure_domain(ext_tok, literary_texts),
            "code_switched": _measure_domain(ext_tok, mixed_texts),
        }
        red_flores = 100.0 * (base_domains["flores_488"]["tokens"] - domains["flores_488"]["tokens"]) / base_domains["flores_488"]["tokens"]
        red_spoken = 100.0 * (base_domains["spoken"]["tokens"] - domains["spoken"]["tokens"]) / base_domains["spoken"]["tokens"]
        red_lit = 100.0 * (base_domains["literary"]["tokens"] - domains["literary"]["tokens"]) / base_domains["literary"]["tokens"]
        red_mix = 100.0 * (base_domains["code_switched"]["tokens"] - domains["code_switched"]["tokens"]) / base_domains["code_switched"]["tokens"]

        rep = {
            "slug": slug,
            "base_model": base_model,
            "added_tokens": sres.actual_added_tokens,
            "first_new_token_id": sres.first_new_token_id,
            "extended_vocab_size": sres.extended_vocab_size,
            "flores_my_to_en": round(audit.my_to_en_ratio, 3),
            "flores_reduction_pct": round(red_flores, 2),
            "spoken_reduction_pct": round(red_spoken, 2),
            "literary_reduction_pct": round(red_lit, 2),
            "code_switched_reduction_pct": round(red_mix, 2),
            "valid_utf8_pct": round(100.0 - audit.invalid_utf8_pct, 2),
            "reachable_pct": round(100.0 - audit.unreachable_rate, 2),
            "eval_util_pct": round(audit.new_token_utilization_pct, 2),
            "special_tokens_intact": audit.special_tokens_intact,
            "non_myanmar_zero_regression": audit.non_myanmar_zero_regression,
            "roundtrip_exact_rate": round(audit.roundtrip_exact_rate, 2),
            "hf_autotokenizer_verify": hf_check,
            "domains": domains,
            "elapsed_sec": round(time.perf_counter() - ts, 1),
        }
        release_reports.append(rep)
        print(
            f"[{slug}] MY/EN={rep['flores_my_to_en']:.2f}x | FLORES -{red_flores:.1f}% | "
            f"Spoken -{red_spoken:.1f}% | Literary -{red_lit:.1f}% | CodeSwitch -{red_mix:.1f}% | "
            f"ValidUTF8={rep['valid_utf8_pct']}% | Reach={rep['reachable_pct']}% | "
            f"AutoTokenizer={hf_check['autotokenizer_class']} (chat_ok={hf_check['chat_template_roundtrip_ok']})",
            flush=True,
        )

    payload = {
        "base_model": base_model,
        "corpus_stats": {
            "seen_docs": cstats.seen_docs,
            "kept_docs": cstats.kept_docs,
            "total_chars": cstats.total_chars,
            "dropped_cousin_script": cstats.dropped_cousin_script,
            "dropped_duplicate": cstats.dropped_duplicate,
            "dropped_spam": cstats.dropped_spam,
            "dropped_contaminated": cstats.dropped_contaminated,
        },
        "baseline_domains": base_domains,
        "baseline_flores_en_tokens": base_en_tok,
        "releases": release_reports,
    }
    print("\n===V2_RELEASE_JSON_START===", flush=True)
    print(json.dumps(payload, ensure_ascii=False), flush=True)
    print("===V2_RELEASE_JSON_END===", flush=True)


if __name__ == "__main__":
    main()

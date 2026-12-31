"""Benchmark Spoken Casual Burmese & Myanglish vs Formal Literary Burmese Token Tax.

Tests whether frontier LLMs (GPT-4o o200k, cl100k, Google Gemma 4 262k) and our
open-source tokenizers (Zero-Resize Gemma-4-E4B-Myanmar +6,127, Qwen3-Myanmar +8k,
and Free-Space Mymr-Jamo) penalize real spoken Burmese chat & Yangon Myanglish even
worse than formal literary Burmese!

Usage:
  uv run python scripts/bench_spoken_burmese_tax.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import tiktoken
from tokenizers import Tokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = REPO_ROOT / "data" / "spoken_burmese_chat_60.jsonl"
OUT_PATH = REPO_ROOT / "results" / "v8_spoken_vs_literary_tax.json"


def _count_tiktoken(enc_name: str, rows: list[dict[str, str]]) -> dict[str, Any]:
    enc = tiktoken.get_encoding(enc_name)
    en_t = sum(len(enc.encode(r["en"])) for r in rows)
    lit_t = sum(len(enc.encode(r["literary"])) for r in rows)
    spk_t = sum(len(enc.encode(r["spoken"])) for r in rows)
    return {
        "en_tokens": en_t,
        "literary_tokens": lit_t,
        "spoken_tokens": spk_t,
        "literary_vs_en": round(lit_t / max(1, en_t), 3),
        "spoken_vs_en": round(spk_t / max(1, en_t), 3),
        "spoken_vs_literary_pct": round(100.0 * (spk_t / max(1, lit_t) - 1.0), 1),
    }


def _count_hf_tok(path: Path, rows: list[dict[str, str]]) -> dict[str, Any]:
    tok = Tokenizer.from_file(str(path))
    en_t = sum(len(tok.encode(r["en"], add_special_tokens=False).ids) for r in rows)
    lit_t = sum(len(tok.encode(r["literary"], add_special_tokens=False).ids) for r in rows)
    spk_t = sum(len(tok.encode(r["spoken"], add_special_tokens=False).ids) for r in rows)
    rt_err = sum(
        1
        for r in rows
        if tok.decode(tok.encode(r["spoken"], add_special_tokens=False).ids, skip_special_tokens=False) != r["spoken"]
    )
    return {
        "en_tokens": en_t,
        "literary_tokens": lit_t,
        "spoken_tokens": spk_t,
        "literary_vs_en": round(lit_t / max(1, en_t), 3),
        "spoken_vs_en": round(spk_t / max(1, en_t), 3),
        "spoken_vs_literary_pct": round(100.0 * (spk_t / max(1, lit_t) - 1.0), 1),
        "spoken_roundtrip_errors": rt_err,
    }


def main() -> None:
    rows = [json.loads(line) for line in DATA_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    en_chars = sum(len(r["en"]) for r in rows)
    lit_chars = sum(len(r["literary"]) for r in rows)
    spk_chars = sum(len(r["spoken"]) for r in rows)

    results: dict[str, Any] = {
        "num_parallel_triplets": len(rows),
        "chars": {"en": en_chars, "literary_my": lit_chars, "spoken_my": spk_chars},
        "spoken_char_savings_vs_literary_pct": round(100.0 * (1.0 - spk_chars / max(1, lit_chars)), 1),
        "tokenizers": {},
    }

    for label, enc_name in (("OpenAI GPT-4 (cl100k)", "cl100k_base"), ("OpenAI GPT-4o (o200k)", "o200k_base")):
        results["tokenizers"][label] = _count_tiktoken(enc_name, rows)

    # Local Gemma-4 Vanilla + Zero-Resize Gemma-4-E4B-Myanmar + Qwen3-Myanmar +8k
    candidates = [
        (
            "Google Gemma 4 Vanilla (262k)",
            Path(r"C:\Users\asdf\.gemini\antigravity\brain\0b264738-e2bd-4c44-b8c1-639bba5aa89b\scratch\gemma4_tokenizer.json"),
        ),
        (
            "Ours: Gemma-4-E4B-Myanmar (+6.1k Zero-Resize)",
            REPO_ROOT / "dist" / "gemma4_e4b_myanmar" / "tokenizer.json",
        ),
        (
            "Ours: Qwen3-Myanmar SuperBPE (+8k)",
            REPO_ROOT / "dist" / "_merged_hf" / "tokenizer.json",
        ),
    ]
    for label, p in candidates:
        if p.exists():
            results["tokenizers"][label] = _count_hf_tok(p, rows)

    # Also measure per-character fertility (chars/tok) on Literary vs Spoken!
    print(f"=== Spoken Burmese & Myanglish vs Literary Burmese Token Tax ({len(rows)} Parallel Triplets) ===")
    print(f"Chars: EN={en_chars:,} | Literary MY={lit_chars:,} | Spoken MY={spk_chars:,} ({results['spoken_char_savings_vs_literary_pct']}% shorter chars)\n")
    print(f"{'Tokenizer':46s} | {'EN':>5s} | {'Lit MY':>6s} | {'Spk MY':>6s} | {'Lit/EN':>6s} | {'Spk/EN':>6s} | {'Lit ch/t':>8s} | {'Spk ch/t':>8s}")
    print("-" * 112)
    for label, m in results["tokenizers"].items():
        lit_cpt = round(lit_chars / max(1, m["literary_tokens"]), 2)
        spk_cpt = round(spk_chars / max(1, m["spoken_tokens"]), 2)
        m["literary_chars_per_tok"] = lit_cpt
        m["spoken_chars_per_tok"] = spk_cpt
        print(
            f"{label:46s} | {m['en_tokens']:5d} | {m['literary_tokens']:6d} | {m['spoken_tokens']:6d} | "
            f"{m['literary_vs_en']:5.2f}x | {m['spoken_vs_en']:5.2f}x | {lit_cpt:8.2f} | {spk_cpt:8.2f}"
        )

    OUT_PATH.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved {OUT_PATH}")


if __name__ == "__main__":
    main()

"""Vanilla Burmese Fluency & Accuracy Audit for Apache-2.0 Gemma 4 (E2B-it & E4B-it).

Before spending GPU budget on a 1.00x-English CompHangul transplant, this script audits
native Burmese quality of ``google/gemma-4-E2B-it`` and ``google/gemma-4-E4B-it`` on:
  1. Belebele-MY (all 900 real Burmese reading comprehension MCQs — vs Qwen3-4B's 51.89%)
  2. BLiMP-Myanmar-240 (aspiration, creaky sandhi, classifiers, phonemic traps)
  3. FLORES-200 MY exact UTF-8 BPB & token fertility
  4. 8 real Burmese chat/translation/math prompts (printed verbatim for native speaker audit!)
  5. Generation throughput (MY chars/s & tok/s) on T4

Usage:
  python scripts/audit_gemma4_burmese.py [models=E2B,E4B]
"""

from __future__ import annotations

import gc
import importlib
import json
import math
import subprocess
import sys
import time
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any


def _ensure_env() -> Path:
    repo_dir = Path("/content/burmese-tokopt")
    if not repo_dir.exists():
        subprocess.run(
            ["git", "clone", "-q", "https://github.com/max2o69/burmese-tokopt.git", str(repo_dir)],
            check=True,
        )
    else:
        subprocess.run(["git", "-C", str(repo_dir), "fetch", "-q", "origin"], check=True)
        subprocess.run(["git", "-C", str(repo_dir), "reset", "--hard", "origin/main"], check=True)

    # Install latest transformers + accelerate + bitsandbytes for Gemma 4 (requires transformers>=5.5)
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-q",
            "-U",
            "transformers",
            "accelerate",
            "bitsandbytes",
            "datasets",
            "huggingface_hub",
        ],
        check=True,
    )
    src_path = str(repo_dir / "src")
    if src_path not in sys.path:
        sys.path.insert(0, src_path)
    importlib.invalidate_caches()
    return repo_dir


def _format_belebele_prompt(row: dict[str, Any]) -> str:
    return (
        f"Passage:\n{row['flores_passage']}\n\n"
        f"Question: {row['question']}\n"
        f"A. {row['mc_answer1']}\n"
        f"B. {row['mc_answer2']}\n"
        f"C. {row['mc_answer3']}\n"
        f"D. {row['mc_answer4']}\n"
        "Answer with a single letter (A, B, C, or D):"
    )


def _eval_belebele(model: Any, tok: Any, rows: list[dict[str, Any]], *, max_rows: int = 900) -> dict[str, Any]:
    import torch

    device = model.device
    opt_ids = []
    for ch in ("A", "B", "C", "D"):
        ids = tok.encode(ch, add_special_tokens=False)
        opt_ids.append(ids[-1])
    opt_ids_sp = []
    for ch in (" A", " B", " C", " D"):
        ids = tok.encode(ch, add_special_tokens=False)
        opt_ids_sp.append(ids[-1])

    ok = 0
    tot = min(len(rows), max_rows)
    abcd_mass_sum = 0.0
    for idx in range(tot):
        row = rows[idx]
        prompt = _format_belebele_prompt(row)
        inp = tok(prompt, return_tensors="pt", truncation=True, max_length=1024).to(device)
        with torch.inference_mode():
            out = model(**inp)
            last_logits = out.logits[0, -1].float()
            probs = torch.softmax(last_logits, dim=-1)
            scores = [
                max(float(probs[opt_ids[i]].item()), float(probs[opt_ids_sp[i]].item()))
                for i in range(4)
            ]
            abcd_mass_sum += sum(scores)
            pred = int(max(range(4), key=lambda i: scores[i])) + 1
            if pred == int(row["correct_answer_num"]):
                ok += 1
        if (idx + 1) % 300 == 0:
            print(f"    Belebele progress: {idx + 1}/{tot} -> {100.0 * ok / (idx + 1):.2f}%", flush=True)
    return {
        "acc_pct": round(100.0 * ok / max(1, tot), 2),
        "correct": ok,
        "total": tot,
        "avg_abcd_mass": round(abcd_mass_sum / max(1, tot), 4),
    }


def _eval_flores_bpb(model: Any, tok: Any, passages: list[str]) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F

    device = model.device
    tot_nats = 0.0
    tot_bytes = 0
    tot_toks = 0
    bos_id = tok.bos_token_id
    for p in passages:
        ids = tok.encode(p, add_special_tokens=False)[:511]
        if not ids:
            continue
        seq = ([bos_id] if bos_id is not None else []) + ids
        t_in = torch.tensor([seq], dtype=torch.long, device=device)
        with torch.inference_mode():
            logits = model(input_ids=t_in[:, :-1]).logits[0].float()
            nll = float(F.cross_entropy(logits, t_in[0, 1:], reduction="sum").item())
        dec_bytes = len(tok.decode(ids, skip_special_tokens=True).encode("utf-8"))
        tot_nats += nll
        tot_bytes += dec_bytes
        tot_toks += len(ids)
    return {
        "flores_my_bpb": round(tot_nats / (math.log(2.0) * max(1, tot_bytes)), 4),
        "bytes_per_tok": round(tot_bytes / max(1, tot_toks), 2),
        "flores_tokens": tot_toks,
    }


def _eval_blimp(model: Any, tok: Any, blimp_path: Path) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F

    rows = [json.loads(line) for line in blimp_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    device = model.device
    bos_id = tok.bos_token_id

    def _nll(s: str) -> float:
        ids = tok.encode(s, add_special_tokens=False)
        seq = ([bos_id] if bos_id is not None else []) + ids
        t_in = torch.tensor([seq], dtype=torch.long, device=device)
        with torch.inference_mode():
            logits = model(input_ids=t_in[:, :-1]).logits[0].float()
            return float(F.cross_entropy(logits, t_in[0, 1:], reduction="sum").item())

    cat_ok: Counter[str] = Counter()
    cat_tot: Counter[str] = Counter()
    tot_ok = 0
    for row in rows:
        cat = row["category"]
        cat_tot[cat] += 1
        if _nll(row["sentence_good"]) < _nll(row["sentence_bad"]):
            cat_ok[cat] += 1
            tot_ok += 1
    out: dict[str, Any] = {
        "overall_acc_pct": round(100.0 * tot_ok / max(1, len(rows)), 2),
        "correct": tot_ok,
        "total": len(rows),
    }
    for cat in sorted(cat_tot):
        out[f"{cat}_pct"] = round(100.0 * cat_ok[cat] / max(1, cat_tot[cat]), 2)
    return out


CHAT_PROMPTS: list[tuple[str, str]] = [
    ("fruit_translate", "Translate into natural Burmese: 'I bought three red apples and two sweet oranges from the market this morning.'"),
    ("seasons_my", "မြန်မာနိုင်ငံ၏ ရာသီဥတု ၃ မျိုးအကြောင်း မြန်မာဘာသာဖြင့် အကျဉ်းချုပ် ရှင်းပြပါ။"),
    ("ygn_mdy", "ရန်ကုန်မြို့နှင့် မန္တလေးမြို့တို့၏ ထူးခြားချက်များကို မြန်မာဘာသာဖြင့် နှိုင်းယှဉ်ပြောပြပါ။"),
    ("math_my", "စာအုပ်တစ်အုပ်လျှင် ၂၅၀၀ ကျပ်ဖြစ်သည်။ စာအုပ် ၃ အုပ်ဝယ်ပြီး ၁၀၀၀၀ ကျပ်ပေးလျှင် ပြန်အမ်းငွေ မည်မျှရမည်နည်း။ မြန်မာဘာသာဖြင့် တိကျစွာ ဖြေပါ။"),
    ("causative_my", "မြန်မာဘာသာတွင် 'လွတ်' နှင့် 'လွှတ်' ကွာခြားချက်ကို ဥပမာဝါကျ တစ်ကြောင်းစီဖြင့် ရှင်းပြပါ။"),
    ("classifier_my", "မြန်မာစာတွင် စာအုပ်၊ ခွေး၊ ကား၊ ကျောင်းသား တို့ကို ရေတွက်ရာ၌ မည်သည့် မျိုးပြပစ္စည်း (classifier) များ သုံးရသနည်း။"),
    ("spoken_my", "မနက်စာအတွက် မုန့်ဟင်းခါး ချက်နည်းကို အလွယ်ဆုံး အဆင့် ၄ ဆင့်နဲ့ မြန်မာလို ပြောပြပေးပါ။"),
    ("health_my", "ကျန်းမာရေးကောင်းမွန်စေရန် နေ့စဉ်လိုက်နာသင့်သော အချက် ၃ ချက်ကို မြန်မာဘာသာဖြင့် ဖော်ပြပါ။"),
]


def _eval_chat_and_speed(model: Any, tok: Any) -> tuple[list[dict[str, Any]], dict[str, float]]:
    import torch

    device = model.device
    samples: list[dict[str, Any]] = []
    tot_gen_toks = 0
    tot_gen_chars = 0
    tot_sec = 0.0

    for key, prompt in CHAT_PROMPTS:
        messages = [{"role": "user", "content": prompt}]
        try:
            text_in = tok.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            text_in = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tok(text_in, return_tensors="pt").to(device)
        in_len = inputs["input_ids"].shape[1]

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.inference_mode():
            out_ids = model.generate(
                **inputs,
                max_new_tokens=220,
                do_sample=False,
                pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id,
            )
        torch.cuda.synchronize()
        dt = max(time.perf_counter() - t0, 1e-4)

        gen_ids = out_ids[0, in_len:].tolist()
        reply = tok.decode(gen_ids, skip_special_tokens=True).strip()
        n_toks = len(gen_ids)
        n_chars = len(reply)
        tot_gen_toks += n_toks
        tot_gen_chars += n_chars
        tot_sec += dt
        samples.append(
            {
                "id": key,
                "prompt": prompt,
                "response": reply,
                "gen_tokens": n_toks,
                "gen_chars": n_chars,
                "chars_per_tok": round(n_chars / max(1, n_toks), 2),
                "chars_per_sec": round(n_chars / dt, 1),
            }
        )
        print(f"\n  [Chat {key}] ({n_toks} tok, {n_chars/dt:.1f} ch/s):\n    {reply[:320]}", flush=True)

    speed = {
        "avg_tokens_per_sec": round(tot_gen_toks / max(tot_sec, 1e-4), 1),
        "avg_my_chars_per_sec": round(tot_gen_chars / max(tot_sec, 1e-4), 1),
        "avg_chars_per_tok": round(tot_gen_chars / max(1, tot_gen_toks), 2),
    }
    return samples, speed


def main() -> None:
    repo_dir = _ensure_env()
    import torch
    import transformers
    from datasets import load_dataset
    from transformers import (
        AutoModelForCausalLM,
        AutoModelForImageTextToText,
        AutoTokenizer,
        BitsAndBytesConfig,
    )

    print(
        f"=== Gemma 4 Native Burmese Audit ===\n"
        f"GPU={torch.cuda.get_device_name(0)} | transformers={transformers.__version__}",
        flush=True,
    )

    def _load_gemma4(mid: str, compute_dtype: Any) -> Any:
        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )
        try:
            return AutoModelForCausalLM.from_pretrained(
                mid, quantization_config=bnb_cfg, device_map="auto", dtype=compute_dtype
            )
        except Exception:  # noqa: BLE001
            return AutoModelForImageTextToText.from_pretrained(
                mid, quantization_config=bnb_cfg, device_map="auto", dtype=compute_dtype
            )

    ds_my = list(load_dataset("facebook/belebele", "mya_Mymr", split="test"))
    ds_en = list(load_dataset("facebook/belebele", "eng_Latn", split="test"))
    flores_map: dict[str, str] = {}
    for row in ds_my:
        flores_map.setdefault(row["link"], unicodedata.normalize("NFC", row["flores_passage"]))
    flores_my = [flores_map[k] for k in sorted(flores_map)]
    blimp_path = repo_dir / "data" / "blimp_myanmar_draft.jsonl"

    models_arg = sys.argv[1] if len(sys.argv) > 1 else "E2B,E4B"
    model_ids = []
    if "E2B" in models_arg.upper():
        model_ids.append("google/gemma-4-E2B-it")
    if "E4B" in models_arg.upper():
        model_ids.append("google/gemma-4-E4B-it")

    results: dict[str, Any] = {
        "gpu": torch.cuda.get_device_name(0),
        "transformers_version": transformers.__version__,
        "models": {},
    }

    for mid in model_ids:
        print(f"\n==================== AUDITING {mid} ====================", flush=True)
        t0 = time.perf_counter()
        tok = AutoTokenizer.from_pretrained(mid)
        model = _load_gemma4(mid, torch.float16)
        model.eval()
        # Self-check for FP16 overflow on Tesla T4 (Gemma models are BF16-trained!)
        probe_in = tok("မြန်မာနိုင်ငံ", return_tensors="pt").to(model.device)
        with torch.inference_mode():
            probe_logits = model(**probe_in).logits
        if torch.isnan(probe_logits).any() or torch.isinf(probe_logits).any():
            print("  WARNING: FP16 overflow detected on T4 -> reloading with FP32 compute (NaN-free)!", flush=True)
            del model
            gc.collect()
            torch.cuda.empty_cache()
            model = _load_gemma4(mid, torch.float32)
            model.eval()
        # Inspect exact module structure for PLE & embeddings!
        emb_shapes: dict[str, list[int]] = {}
        for name, mod in model.named_modules():
            if isinstance(mod, torch.nn.Embedding):
                emb_shapes[name] = list(mod.weight.shape)
        print(f"  Loaded in {time.perf_counter()-t0:.1f}s | Embedding tables: {emb_shapes}", flush=True)

        fl = _eval_flores_bpb(model, tok, flores_my)
        print(f"  FLORES-200 MY: {fl}", flush=True)

        bl = _eval_blimp(model, tok, blimp_path)
        print(f"  BLiMP-MY-240: {bl}", flush=True)

        bel_my = _eval_belebele(model, tok, ds_my, max_rows=900)
        print(f"  Belebele-MY (900): {bel_my}", flush=True)

        bel_en = _eval_belebele(model, tok, ds_en, max_rows=300)
        print(f"  Belebele-EN (300): {bel_en}", flush=True)

        samples, speed = _eval_chat_and_speed(model, tok)
        print(f"  Speed: {speed}", flush=True)

        results["models"][mid] = {
            "embedding_tables": emb_shapes,
            "flores_my": fl,
            "blimp_my": bl,
            "belebele_my": bel_my,
            "belebele_en_300": bel_en,
            "speed": speed,
            "chat_samples": samples,
            "elapsed_sec": round(time.perf_counter() - t0, 1),
        }

        del model, tok
        gc.collect()
        torch.cuda.empty_cache()

    work = Path("/content/gemma4_audit")
    work.mkdir(parents=True, exist_ok=True)
    out_p = work / "gemma4_native_burmese_audit.json"
    out_p.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n===GEMMA4_AUDIT_DONE===", flush=True)


if __name__ == "__main__":
    main()

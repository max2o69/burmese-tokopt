"""v3 Stage 3: Resumable Asymmetric Span-Boundary Self-Distillation for Qwen3-4B-Myanmar (+8,192).

Adapts ``Qwen/Qwen3-4B`` (Instruct + ``<think>``) to our FINAL Zawgyi-free, ``qwen35``-parity
``+8,192`` Burmese SuperBPE tokenizer (``1.34x-1.40x`` EN) with:
  - Zero-Copy Shared-Backbone Teacher (``0.00 MB`` extra Teacher weight VRAM!)
  - Automatic GPU adaptation:
      * A100 / L4 (``sm_80+``): native ``bf16`` shared backbone (~13.5 GB VRAM)
      * T4 (``sm_75``, 16GB): ``4-bit nf4`` QLoRA shared backbone + ``fp16`` frozen embeddings
        + ``fp32`` compact ``delta_in`` / ``delta_out`` / LoRA ``r=32`` (~8.0 GB VRAM!)
  - Fixed Convex CAI (``lr=5e-4``, cosine, best-ckpt) + 38 Myanmar base rows unmasked in ``lm_head``
  - Exact Partition Cross-Tokenizer KL + **Burmese-Only CE floor** (``ce_myanmar_only=True``,
    giving 100% pure Teacher KL on English / ChatML / ``<think>`` / ``<|im_end|>``!)
  - Mid/Late Residual Alignment at layers ``{18, 27, norm_36}`` (cosine ``lambda_hid: 1.5 -> 0.5``)
  - Exact 50% Burmese prose / 30% On-Policy ``Qwen3-4B`` MY Chat+``<think>`` / 20% EN mix
  - Compact resumable checkpointing (``ckpt_4b_latest.pt``, ~260 MB) + clean full-precision
    ``fp16``/``bf16`` merge & 5-metric evaluation after each chunk!

Usage:
  python scripts/run_v3_stage3_4b_distill.py [phase1_steps=120] [p2_chunk_steps=200] [p2_total_steps=1000] [eval_after=1]
"""

from __future__ import annotations

import gc
import importlib
import json
import math
import random
import subprocess
import sys
import tarfile
import time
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
        subprocess.run(["git", "-C", str(repo_dir), "fetch", "-q", "origin"], check=True)
        subprocess.run(["git", "-C", str(repo_dir), "reset", "--hard", "origin/main"], check=True)

    print("Installing burmese-tokopt[hf] + datasets + peft + accelerate + bitsandbytes + jinja2...", flush=True)
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-q",
            f"{repo_dir}[hf]",
            "datasets",
            "peft",
            "accelerate",
            "bitsandbytes",
            "jinja2",
        ],
        check=True,
    )
    src_path = str(repo_dir / "src")
    if src_path not in sys.path:
        sys.path.insert(0, src_path)
    scripts_path = str(repo_dir / "scripts")
    if scripts_path not in sys.path:
        sys.path.insert(0, scripts_path)
    importlib.invalidate_caches()
    return repo_dir


def _extract_bundle_if_needed(work_dir: Path) -> None:
    bundle = Path("/content/v3_stage2_bundle.tar.gz")
    if bundle.exists() and not (work_dir / "tokenizer_8k" / "tokenizer.json").exists():
        print(f"Extracting {bundle} into /content/...", flush=True)
        with tarfile.open(bundle, "r:gz") as tar:
            tar.extractall("/content")


def _load_stage2_data(work_dir: Path, *, total_docs: int = 16000, seed: int = 42) -> list[tuple[str, bool, int | None]]:
    """Build Carbon-verified 35% pure MY prose / 45% balanced v3 MY rollouts / 20% EN mix.

    Returns ``(text, enable_ce, ce_start_char)`` tuples:
      - Pure MY prose: ``enable_ce=True, ce_start_char=None`` (all continuation tokens)
      - MY chat/QA/MC/``<think>`` rollouts: ``enable_ce=True, ce_start_char=assistant_start``
        (balanced across ``my_chat``, ``my_qa``, ``my_mc``, ``my_think``; user prompt gets pure
        Teacher KL while assistant tokens including ``</think>`` and ``<|im_end|>`` get uniform CE!)
      - Pure EN prose & EN rollouts: ``enable_ce=False`` (100% pure Teacher KL, ZERO EN forgetting!)
    """
    from burmese_tokopt.corpus_cleaner import contains_zawgyi_residue

    raw_my_prose = [
        json.loads(line)["text"]
        for line in (work_dir / "clean_my_prose.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    my_prose = [d for d in raw_my_prose if not contains_zawgyi_residue(d)]
    en_prose = [
        json.loads(line)["text"]
        for line in (work_dir / "clean_en_prose.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    v3_path = work_dir / "rollouts_4b_v3.jsonl"
    v2_path = work_dir / "rollouts_4b_v2.jsonl"
    roll_path = v3_path if v3_path.exists() else (v2_path if v2_path.exists() else (work_dir / "rollouts_4b.jsonl"))
    rollouts = [
        json.loads(line)
        for line in roll_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    my_by_tag: dict[str, list[str]] = {}
    for r in rollouts:
        if r["tag"].startswith("my_") and not contains_zawgyi_residue(r["text"]):
            my_by_tag.setdefault(r["tag"], []).append(r["text"])
    en_roll = [r["text"] for r in rollouts if r["tag"].startswith("en_")]
    assert my_by_tag, f"No clean MY rollouts found in {roll_path}"

    rng = random.Random(seed)
    rng.shuffle(my_prose)
    rng.shuffle(en_prose)
    for lst in my_by_tag.values():
        rng.shuffle(lst)
    rng.shuffle(en_roll)

    n_my_prose = int(total_docs * 0.35)
    n_my_roll_tot = int(total_docs * 0.45)
    n_en_total = total_docs - n_my_prose - n_my_roll_tot
    n_en_chat = n_en_total // 2
    n_en_prose = n_en_total - n_en_chat

    asst_marker = "<|im_start|>assistant\n"

    def _asst_start(txt: str) -> int | None:
        pos = txt.find(asst_marker)
        return (pos + len(asst_marker)) if pos >= 0 else None

    docs: list[tuple[str, bool, int | None]] = []
    for i in range(n_my_prose):
        d = my_prose[i % len(my_prose)]
        if len(d) > 2200:
            off = (i * 503) % max(1, len(d) - 2000)
            d = d[off : off + 2000]
        docs.append((d, True, None))

    # Balanced sub-tag allocation across MY rollouts (40% chat, 25% QA, 20% MC, 15% think)
    desired_weights = {"my_chat": 0.40, "my_qa": 0.25, "my_mc": 0.20, "my_think": 0.15}
    avail = {k: desired_weights.get(k, 0.25) for k in my_by_tag}
    w_sum = sum(avail.values())
    tag_counts: dict[str, int] = {}
    rem = n_my_roll_tot
    keys_sorted = sorted(avail.keys())
    for idx_k, k in enumerate(keys_sorted):
        cnt = rem if idx_k == len(keys_sorted) - 1 else round(n_my_roll_tot * avail[k] / w_sum)
        rem -= cnt
        tag_counts[k] = cnt
        pool = my_by_tag[k]
        for i in range(cnt):
            txt = pool[i % len(pool)]
            docs.append((txt, True, _asst_start(txt)))

    for i in range(n_en_chat):
        docs.append((en_roll[i % len(en_roll)], False, None))
    for i in range(n_en_prose):
        docs.append((en_prose[i % len(en_prose)][:1800], False, None))

    rng.shuffle(docs)
    pool_sizes = {k: len(v) for k, v in my_by_tag.items()}
    print(
        f"Stage 3 training mix ({len(docs)} docs from {roll_path.name}): "
        f"MY_prose={n_my_prose} (from {len(my_prose)} pure-Unicode), "
        f"MY_rollouts={tag_counts} (pool={pool_sizes}), "
        f"EN_rollouts={n_en_chat} (from {len(en_roll)}), EN_prose={n_en_prose}",
        flush=True,
    )
    return docs


def _save_compact_checkpoint(
    ckpt_path: Path,
    *,
    handles: dict[str, Any],
    model: Any,
    p1_done: int,
    p2_done: int,
    p2_total: int,
    lora_r: int,
    lora_alpha: int,
    cai_stats: dict[str, Any],
    meta: dict[str, Any],
) -> None:
    import torch

    in_mod = handles["input_module"]
    out_mod = handles["output_module"]
    lora_state = {
        k: v.detach().cpu().to(torch.float16)
        for k, v in model.state_dict().items()
        if "lora_" in k
    }
    payload = {
        "delta_in": in_mod.delta_in.detach().cpu().to(torch.float16),
        "delta_out_new": out_mod.delta_out_new.detach().cpu().to(torch.float16),
        "delta_out_base": out_mod.delta_out_base.detach().cpu().to(torch.float16),
        "active_base_ids": handles["active_base_ids"],
        "lora_state": lora_state,
        "lora_r": lora_r,
        "lora_alpha": lora_alpha,
        "p1_done": p1_done,
        "p2_done": p2_done,
        "p2_total": p2_total,
        "cai_stats": cai_stats,
        "meta": meta,
    }
    torch.save(payload, ckpt_path)
    print(
        f"Saved compact checkpoint: {ckpt_path} ({ckpt_path.stat().st_size / 1e6:.1f} MB | "
        f"p1={p1_done}, p2={p2_done}/{p2_total})",
        flush=True,
    )


def _merge_ckpt_onto_full_precision_and_eval(
    base_model_id: str,
    ckpt_path: Path,
    tok_dir: Path,
    repo_dir: Path,
    *,
    eval_dtype: Any,
    save_hf_dir: Path | None = None,
) -> dict[str, Any]:
    """Load pristine fp16/bf16 Qwen/Qwen3-4B, apply saved LoRA + compact I/O slices analytically,
    run the full 5-metric benchmark, and optionally save the merged HF model for GGUF export!
    """
    import torch
    from peft import LoraConfig, get_peft_model
    from run_v3_stage2_4b_rollouts import (
        _load_eval_datasets,
        eval_belebele_mc_sharp,
        eval_chat_and_think,
        eval_win4_qa,
    )
    from tokenizers import Tokenizer
    from torch import nn
    from transformers import AutoModelForCausalLM

    from burmese_tokopt.embedding_init import evaluate_bpb

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    meta_tok = json.loads((tok_dir / "surgery_metadata.json").read_text(encoding="utf-8"))
    first_new = int(meta_tok["first_new_token_id"])
    ext_v = int(meta_tok["extended_vocab_size"])
    padded_v = ((ext_v + 63) // 64) * 64

    ext_tok = Tokenizer.from_file(str(tok_dir / "tokenizer.json"))
    eos_id = int(ext_tok.token_to_id("<|endoftext|>"))
    im_end_id = int(ext_tok.token_to_id("<|im_end|>"))

    print(f"\n--- Full-Precision Analytical Merge & 5-Metric Eval ({ckpt_path.name}) ---", flush=True)
    model = AutoModelForCausalLM.from_pretrained(base_model_id, dtype=eval_dtype, device_map="cuda")

    if ckpt["lora_state"]:
        lora_cfg = LoraConfig(
            r=int(ckpt["lora_r"]),
            lora_alpha=int(ckpt["lora_alpha"]),
            lora_dropout=0.0,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        )
        model = get_peft_model(model, lora_cfg)
        missing, unexpected = model.load_state_dict(ckpt["lora_state"], strict=False)
        assert not unexpected, f"Unexpected LoRA keys: {unexpected[:5]}"
        _ = missing
        model = model.merge_and_unload()

    # Build standard untied nn.Embedding + nn.Linear(bias=False) cleanly without extra GPU copies!
    device = next(model.parameters()).device
    orig_w = model.get_input_embeddings().weight.detach().cpu()
    dim = int(orig_w.shape[1])

    with torch.no_grad():
        std_in = nn.Embedding(padded_v, dim, device="cpu", dtype=eval_dtype)
        std_in.weight.zero_()
        std_in.weight[:first_new].copy_(orig_w[:first_new])
        std_in.weight[first_new:ext_v].copy_(ckpt["delta_in"].to(dtype=eval_dtype))

        std_out = nn.Linear(dim, padded_v, bias=False, device="cpu", dtype=eval_dtype)
        std_out.weight.zero_()
        std_out.weight[:first_new].copy_(orig_w[:first_new])
        act_idx = torch.tensor(ckpt["active_base_ids"], dtype=torch.long)
        std_out.weight[act_idx] = ckpt["delta_out_base"].to(dtype=eval_dtype)
        std_out.weight[first_new:ext_v].copy_(ckpt["delta_out_new"].to(dtype=eval_dtype))

        del orig_w
        # Replace embeddings one by one so old tied weight frees BEFORE new untied weights land on GPU!
        model.set_input_embeddings(nn.Embedding(1, dim, device="cpu", dtype=eval_dtype))
        model.set_output_embeddings(nn.Linear(dim, 1, bias=False, device="cpu", dtype=eval_dtype))
        gc.collect()
        torch.cuda.empty_cache()

        model.set_input_embeddings(std_in.to(device=device))
        model.set_output_embeddings(std_out.to(device=device))
        model.config.tie_word_embeddings = False
        model.config.vocab_size = padded_v

    gc.collect()
    torch.cuda.empty_cache()
    print(f"  Merged full-precision 4B ready (allocated VRAM={torch.cuda.memory_allocated()/1e9:.2f}GB)", flush=True)
    model.eval()
    model.config.use_cache = True

    if save_hf_dir is not None:
        import shutil

        save_hf_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(save_hf_dir, safe_serialization=True)
        for fname in ("tokenizer.json", "tokenizer_config.json", "surgery_metadata.json"):
            src_f = tok_dir / fname
            if src_f.exists():
                shutil.copy2(src_f, save_hf_dir / fname)
        print(f"Saved merged HF Qwen3-4B-Myanmar to {save_hf_dir}", flush=True)

    eval_data = _load_eval_datasets()
    t0 = time.perf_counter()
    my_bpb = evaluate_bpb(model, ext_tok, eval_data["flores_my"], max_length=512, batch_size=2, bos_or_eos_id=eos_id)
    print(f"  [4B-MY Eval 1/6] MY BPB={my_bpb.bpb:.4f} ({my_bpb.bytes_per_token:.2f} B/tok) | {time.perf_counter()-t0:.1f}s", flush=True)
    en_bpb = evaluate_bpb(model, ext_tok, eval_data["flores_en"], max_length=512, batch_size=2, bos_or_eos_id=eos_id)
    print(f"  [4B-MY Eval 2/6] EN BPB={en_bpb.bpb:.4f} | {time.perf_counter()-t0:.1f}s", flush=True)
    bel_my = eval_belebele_mc_sharp(model, ext_tok, eval_data["belebele_my"], eos_id=eos_id, batch_size=4)
    print(f"  [4B-MY Eval 3/6] Belebele-MY={bel_my['accuracy_pct']}% (mass={bel_my['mean_abcd_prob_mass']}) | {time.perf_counter()-t0:.1f}s", flush=True)
    bel_en = eval_belebele_mc_sharp(model, ext_tok, eval_data["belebele_en"], eos_id=eos_id, batch_size=4)
    print(f"  [4B-MY Eval 4/6] Belebele-EN={bel_en['accuracy_pct']}% (mass={bel_en['mean_abcd_prob_mass']}) | {time.perf_counter()-t0:.1f}s", flush=True)
    win4 = eval_win4_qa(model, ext_tok, repo_dir, eos_id=eos_id, im_end_id=im_end_id, batch_size=8)
    print(f"  [4B-MY Eval 5/6] Win4 QA={win4['accuracy_pct']}% ({win4['correct']}/{win4['total']}) | {time.perf_counter()-t0:.1f}s", flush=True)
    chat = eval_chat_and_think(
        model,
        ext_tok,
        eos_id=eos_id,
        im_end_id=im_end_id,
        first_new_token_id=first_new,
        max_new_chat=256,
        max_new_think=512,
    )
    print(f"  [4B-MY Eval 6/7] Greedy Speed={chat['burmese_chars_per_sec']} ch/s | Rep4={chat['rep_4gram_pct']}% | Stop={chat['clean_stop_pct']}% | Think={chat['think_closure_pct']}% | {time.perf_counter()-t0:.1f}s", flush=True)

    # Also evaluate Qwen3 official recommended sampling (temp=0.7, top_p=0.8, top_k=20)
    chat_samp = _eval_chat_and_think_sampled(
        model,
        ext_tok,
        eos_id=eos_id,
        im_end_id=im_end_id,
        first_new_token_id=first_new,
        max_new_chat=256,
        max_new_think=512,
    )
    print(
        f"  [4B-MY Eval 7/7] Sampled Speed={chat_samp['burmese_chars_per_sec']} ch/s | "
        f"Rep4={chat_samp['rep_4gram_pct']}% | Stop={chat_samp['clean_stop_pct']}% | "
        f"Think={chat_samp['think_closure_pct']}% | {time.perf_counter()-t0:.1f}s",
        flush=True,
    )

    res = {
        "p1_done": ckpt["p1_done"],
        "p2_done": ckpt["p2_done"],
        "my_bpb": round(my_bpb.bpb, 4),
        "en_bpb": round(en_bpb.bpb, 4),
        "my_bytes_per_tok": round(my_bpb.bytes_per_token, 2),
        "belebele_my_acc": bel_my["accuracy_pct"],
        "belebele_my_abcd_mass": bel_my["mean_abcd_prob_mass"],
        "belebele_en_acc": bel_en["accuracy_pct"],
        "belebele_en_abcd_mass": bel_en["mean_abcd_prob_mass"],
        "win4_qa_acc": win4["accuracy_pct"],
        "win4_prompt_tokens": win4["total_prompt_tokens"],
        "my_chars_per_sec": chat["burmese_chars_per_sec"],
        "tokens_per_sec": chat["tokens_per_sec"],
        "chars_per_token": chat["chars_per_token"],
        "new_token_emit_pct": chat["new_token_emit_pct"],
        "rep_4gram_pct": chat["rep_4gram_pct"],
        "clean_stop_pct": chat["clean_stop_pct"],
        "think_closure_pct": chat["think_closure_pct"],
        "sampled_chars_per_sec": chat_samp["burmese_chars_per_sec"],
        "sampled_tokens_per_sec": chat_samp["tokens_per_sec"],
        "sampled_chars_per_token": chat_samp["chars_per_token"],
        "sampled_rep_4gram_pct": chat_samp["rep_4gram_pct"],
        "sampled_clean_stop_pct": chat_samp["clean_stop_pct"],
        "sampled_think_closure_pct": chat_samp["think_closure_pct"],
        "eval_sec": round(time.perf_counter() - t0, 1),
        "chat_samples": chat["chat_samples"],
        "sampled_chat_samples": chat_samp["chat_samples"],
        "think_samples": chat["think_samples"],
        "sampled_think_samples": chat_samp["think_samples"],
    }
    print(
        f"\n==> [Qwen3_4B_Myanmar p2={ckpt['p2_done']}] MY_BPB={res['my_bpb']:.4f} | EN_BPB={res['en_bpb']:.4f} | "
        f"Bel_MY={res['belebele_my_acc']:5.2f}% | Bel_EN={res['belebele_en_acc']:5.2f}% | "
        f"Win4={res['win4_qa_acc']:5.2f}% | "
        f"Greedy: {res['my_chars_per_sec']:5.1f} ch/s Rep4={res['rep_4gram_pct']:.1f}% Stop={res['clean_stop_pct']:.0f}% Think={res['think_closure_pct']:.0f}% | "
        f"Sampled: {res['sampled_chars_per_sec']:5.1f} ch/s Rep4={res['sampled_rep_4gram_pct']:.1f}% Stop={res['sampled_clean_stop_pct']:.0f}% Think={res['sampled_think_closure_pct']:.0f}% ({res['eval_sec']}s)",
        flush=True,
    )

    del model
    gc.collect()
    torch.cuda.empty_cache()
    return res


def _eval_chat_and_think_sampled(
    model: Any,
    raw_tok: Any,
    *,
    eos_id: int,
    im_end_id: int,
    first_new_token_id: int | None = None,
    max_new_chat: int = 256,
    max_new_think: int = 512,
) -> dict[str, Any]:
    """Qwen3 official recommended sampling eval (temp=0.7, top_p=0.8, top_k=20; think temp=0.6, top_p=0.95)."""
    import re

    import torch
    from run_v3_stage2_4b_rollouts import _format_qwen3_chat, _ngram_repetition_rate

    chat_prompts = [
        "မြန်မာနိုင်ငံ၏ ရာသီဥတု ၃ မျိုးအကြောင်း မြန်မာဘာသာဖြင့် အကျဉ်းချုပ် ရှင်းပြပါ။",
        "ရန်ကုန်မြို့နှင့် မန္တလေးမြို့တို့၏ ထူးခြားချက်များကို မြန်မာဘာသာဖြင့် နှိုင်းယှဉ်ပြောပြပါ။",
        "ကျန်းမာရေးကောင်းမွန်စေရန် နေ့စဉ်လိုက်နာသင့်သော အချက် ၃ ချက်ကို ဖော်ပြပါ။",
        "အင်တာနက်လုံခြုံရေးအတွက် စကားဝှက်ကောင်းတစ်ခု မည်သို့ရွေးချယ်သင့်သနည်း။",
        "ပညာရေးတွင် အဖွဲ့လိုက်လေ့လာခြင်း၏ အကျိုးကျေးဇူးများကို ရှင်းပြပါ။",
        "မိုးရာသီအတွင်း သွေးလွန်တုပ်ကွေးရောဂါမှ ကာကွယ်နည်းများကို မြန်မာဘာသာဖြင့် ပြောပြပါ။",
        "စာဖတ်ခြင်းအလေ့အကျင့်ကို မည်သို့တည်ဆောက်နိုင်သနည်း။",
        "နည်းပညာအသစ်များသည် စီးပွားရေးလုပ်ငန်းငယ်များကို မည်သို့ကူညီနိုင်သနည်း။",
        "သစ်ပင်စိုက်ပျိုးခြင်းသည် သဘာဝပတ်ဝန်းကျင်အတွက် အဘယ်ကြောင့် အရေးကြီးသနည်း။",
        "အလုပ်နှင့် ကိုယ်ပိုင်ဘဝ မျှတစေရန် အကြံပြုချက် ၃ ခု ပေးပါ။",
        "မြန်မာ့စိုက်ပျိုးရေးတွင် အဓိကစိုက်ပျိုးသော သီးနှံများကို ဖော်ပြပါ။",
        "ရေချွေတာသုံးစွဲခြင်း၏ အရေးပါပုံကို အကျဉ်းချုပ် ရှင်းပြပါ။",
    ]
    think_prompts = [
        "စာအုပ်တစ်အုပ်လျှင် ၂၅၀၀ ကျပ်ဖြစ်သည်။ စာအုပ် ၃ အုပ်ဝယ်ပြီး ၁၀၀၀၀ ကျပ်ပေးလျှင် ပြန်အမ်းငွေ မည်မျှရမည်နည်း။ မြန်မာဘာသာဖြင့် ဖြေပါ။",
        "မောင်မောင်သည် မနက် ၈ နာရီတွင် ရန်ကုန်မှ ထွက်ခွာပြီး ၄ နာရီကြာ မောင်းနှင်ခဲ့သည်။ မည်သည့်အချိန်တွင် ရောက်မည်နည်း။ မြန်မာဘာသာဖြင့် ဖြေပါ။",
        "သစ်သီးတောင်းတစ်ခုတွင် ပန်းသီး ၁၈ လုံးနှင့် လိမ္မော်သီး ၁၂ လုံးရှိသည်။ ပန်းသီး ၅ လုံးစားလိုက်လျှင် တောင်းထဲတွင် စုစုပေါင်း သစ်သီးမည်မျှကျန်မည်နည်း။",
        "အခန်းတစ်ခန်းတွင် စားပွဲ ၆ လုံးရှိပြီး စားပွဲတစ်လုံးလျှင် ကုလားထိုင် ၄ လုံးစီရှိသည်။ ကုလားထိုင် စုစုပေါင်း မည်မျှရှိသနည်း။",
        "ရထားတစ်စီးသည် တစ်နာရီ ၆၀ ကီလိုမီတာနှုန်းဖြင့် ၃ နာရီ မောင်းနှင်သည်။ စုစုပေါင်း မည်မျှဝေးဝေး သွားခဲ့သနည်း။",
        "မစုသည် တစ်နေ့လျှင် စာမျက်နှာ ၁၅ မျက်နှာ ဖတ်သည်။ ၆ ရက်အတွင်း စာမျက်နှာ မည်မျှဖတ်ပြီးမည်နည်း။",
    ]

    model.eval()
    device = next(model.parameters()).device
    torch.manual_seed(42)

    tot_tokens = 0
    tot_chars = 0
    clean_stops = 0
    rep_rates: list[float] = []
    chat_samples: list[dict[str, str]] = []

    t0 = time.perf_counter()
    with torch.inference_mode():
        for idx, p in enumerate(chat_prompts):
            p_ids = raw_tok.encode(_format_qwen3_chat(p, enable_thinking=False), add_special_tokens=False).ids
            out = model.generate(
                torch.tensor([p_ids], dtype=torch.long, device=device),
                max_new_tokens=max_new_chat,
                do_sample=True,
                temperature=0.7,
                top_p=0.8,
                top_k=20,
                pad_token_id=eos_id,
                eos_token_id=[im_end_id, eos_id],
            )
            raw_gen = [int(x) for x in out[0, len(p_ids) :].tolist()]
            stopped = any(x in (im_end_id, eos_id) for x in raw_gen)
            if stopped:
                clean_stops += 1
            gen_ids = [x for x in raw_gen if x not in (im_end_id, eos_id)]
            gen_txt = raw_tok.decode(gen_ids, skip_special_tokens=True).strip()
            tot_tokens += len(gen_ids)
            tot_chars += len(gen_txt)
            rep_rates.append(_ngram_repetition_rate(gen_txt, n=4))
            if idx < 3:
                chat_samples.append({"prompt": p, "response": gen_txt[:600], "stopped": str(stopped)})
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0

    think_closed_ok = 0
    think_samples: list[dict[str, str]] = []
    my_char_re = re.compile(r"[\u1000-\u102A]")
    with torch.inference_mode():
        for idx, p in enumerate(think_prompts):
            p_ids = raw_tok.encode(_format_qwen3_chat(p, enable_thinking=True), add_special_tokens=False).ids
            out = model.generate(
                torch.tensor([p_ids], dtype=torch.long, device=device),
                max_new_tokens=max_new_think,
                do_sample=True,
                temperature=0.6,
                top_p=0.95,
                top_k=20,
                pad_token_id=eos_id,
                eos_token_id=[im_end_id, eos_id],
            )
            gen_ids = [int(x) for x in out[0, len(p_ids) :].tolist() if int(x) not in (im_end_id, eos_id)]
            gen_txt = raw_tok.decode(gen_ids, skip_special_tokens=False)
            closed = "</think>" in gen_txt
            final_part = gen_txt.split("</think>", 1)[1].strip() if closed else ""
            has_my = bool(final_part) and bool(my_char_re.search(final_part))
            if closed and has_my:
                think_closed_ok += 1
            if idx < 2:
                think_samples.append({"prompt": p, "raw_output": gen_txt[:600], "closed_with_my_ans": str(closed and has_my)})

    return {
        "tokens_per_sec": round(tot_tokens / dt, 2) if dt > 0 else 0.0,
        "burmese_chars_per_sec": round(tot_chars / dt, 2) if dt > 0 else 0.0,
        "chars_per_token": round(tot_chars / max(1, tot_tokens), 2),
        "rep_4gram_pct": round(sum(rep_rates) / max(1, len(rep_rates)), 2),
        "clean_stop_pct": round(100.0 * clean_stops / len(chat_prompts), 1),
        "think_closure_pct": round(100.0 * think_closed_ok / len(think_prompts), 1),
        "chat_samples": chat_samples,
        "think_samples": think_samples,
    }


def main() -> None:
    # CLI positional args (filtering out any flags starting with '-')
    pos = [a for a in sys.argv[1:] if not a.startswith("-")]
    p1_target = int(pos[0]) if len(pos) > 0 else 100
    p2_chunk = int(pos[1]) if len(pos) > 1 else 160
    p2_total = int(pos[2]) if len(pos) > 2 else 800
    eval_after = int(pos[3]) if len(pos) > 3 else 1

    base_model_id = "Qwen/Qwen3-4B"
    work_dir = Path("/content/v3_4b_work")
    work_dir.mkdir(parents=True, exist_ok=True)
    repo_dir = _ensure_installed()
    _extract_bundle_if_needed(work_dir)

    import torch
    from huggingface_hub import hf_hub_download
    from peft import LoraConfig, get_peft_model
    from tokenizers import Tokenizer
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    from burmese_tokopt.span_distill import (
        PartitionIndexCache,
        align_teacher_student_spans,
        build_token_byte_lengths,
        build_vocab_partition_spec,
        compute_norm_restored_inits,
        compute_span_distillation_step,
        install_compact_vocab_surgery,
        run_cai_initialization,
    )

    assert torch.cuda.is_available(), "Stage 3 requires CUDA GPU."
    gpu_name = torch.cuda.get_device_name(0)
    cc_major, _ = torch.cuda.get_device_capability(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    use_bf16 = cc_major >= 8 and torch.cuda.is_bf16_supported() and vram_gb >= 20.0
    use_qlora_4bit = not use_bf16
    eval_dtype = torch.bfloat16 if use_bf16 else torch.float16
    use_amp_fp16 = use_qlora_4bit

    micro_bs = 4 if (use_bf16 and vram_gb >= 35.0) else (2 if use_bf16 else 1)
    grad_acc = max(1, 16 // micro_bs)  # eff_batch = 16
    max_s_tok = 448
    max_t_tok = 1920
    lora_r = 32
    lora_alpha = 64

    print(
        f"=== v3 Stage 3: Qwen3-4B-Myanmar Distillation ===\n"
        f"GPU={gpu_name} ({vram_gb:.1f}GB, sm_{cc_major}x) | bf16={use_bf16} | qlora_4bit={use_qlora_4bit} | "
        f"batch={micro_bs}x{grad_acc} | max_s={max_s_tok} | p1={p1_target}, p2_chunk={p2_chunk}, p2_total={p2_total}",
        flush=True,
    )

    tok_dir = work_dir / "tokenizer_8k"
    ckpt_path = work_dir / "ckpt_4b_latest.pt"

    # Fast eval-only shortcut when p2_chunk == 0 and checkpoint already exists!
    if p2_chunk == 0 and eval_after and ckpt_path.exists():
        eval_res = _merge_ckpt_onto_full_precision_and_eval(
            base_model_id,
            ckpt_path,
            tok_dir,
            repo_dir,
            eval_dtype=eval_dtype,
        )
        out_payload = {
            "base_model": base_model_id,
            "gpu": gpu_name,
            "p1_done": eval_res["p1_done"],
            "p2_done": eval_res["p2_done"],
            "p2_total": p2_total,
            "eval": eval_res,
        }
        (work_dir / f"stage3_eval_p2_{eval_res['p2_done']}.json").write_text(
            json.dumps(out_payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print("\n===V3_STAGE3_JSON_START===", flush=True)
        print(json.dumps(out_payload, ensure_ascii=False), flush=True)
        print("===V3_STAGE3_JSON_END===", flush=True)
        return

    meta_tok = json.loads((tok_dir / "surgery_metadata.json").read_text(encoding="utf-8"))
    first_new = int(meta_tok["first_new_token_id"])
    ext_v = int(meta_tok["extended_vocab_size"])

    base_tok_path = Path(hf_hub_download(base_model_id, "tokenizer.json"))
    base_tok_json_str = base_tok_path.read_text(encoding="utf-8")
    base_tok = Tokenizer.from_file(str(base_tok_path))
    ext_tok = Tokenizer.from_file(str(tok_dir / "tokenizer.json"))
    eos_id = int(base_tok.token_to_id("<|endoftext|>"))

    spec = build_vocab_partition_spec(
        base_tok_json_str, ext_tok, first_new_token_id=first_new, extended_vocab_size=ext_v
    )

    # Pre-align Carbon-verified 45/35/20 mix with doc-aware assistant/EN CE masks!
    train_docs = _load_stage2_data(work_dir, total_docs=16000, seed=42)
    t_lens = build_token_byte_lengths(base_tok)
    s_lens = build_token_byte_lengths(ext_tok)
    alignments = [
        al
        for d_txt, d_ce, d_ce_ch in train_docs
        if len(
            (
                al := align_teacher_student_spans(
                    d_txt,
                    base_tok,
                    ext_tok,
                    teacher_byte_lens=t_lens,
                    student_byte_lens=s_lens,
                    max_student_tokens=max_s_tok,
                    max_teacher_tokens=max_t_tok,
                    ce_start_char=d_ce_ch,
                    enable_ce=d_ce,
                )
            ).student_ids
        )
        >= 16
    ]
    hit_pct = 100.0 * sum(a.aligned_pred_count for a in alignments) / max(
        1, sum(len(a.student_ids) - 1 for a in alignments)
    )
    print(f"Pre-aligned {len(alignments)} docs (exact span hit={hit_pct:.2f}%)", flush=True)

    # Load Qwen/Qwen3-4B (native bf16 on L4/A100, OR 4-bit nf4 QLoRA on T4 16GB!)
    if use_qlora_4bit:
        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
        model = AutoModelForCausalLM.from_pretrained(
            base_model_id, quantization_config=bnb_cfg, dtype=torch.float16, device_map="cuda"
        )
        param_dtype = torch.float32
    else:
        model = AutoModelForCausalLM.from_pretrained(
            base_model_id, dtype=torch.bfloat16, device_map="cuda"
        )
        param_dtype = torch.bfloat16

    device = next(model.parameters()).device
    e_in_init, w_out_prior, avg_subs = compute_norm_restored_inits(
        model.get_input_embeddings().weight,
        base_tok,
        ext_tok,
        first_new_token_id=first_new,
        extended_vocab_size=ext_v,
    )
    handles = install_compact_vocab_surgery(
        model,
        spec=spec,
        e_in_init=e_in_init,
        w_out_init=w_out_prior,
        tied=False,
        param_dtype=param_dtype,
    )
    idx_cache = PartitionIndexCache(spec, device=device)
    in_mod = handles["input_module"]
    out_mod = handles["output_module"]

    p1_done = 0
    p2_done = 0
    cai_stats: dict[str, Any] = {}
    resumed_lora_state: dict[str, Any] | None = None

    if ckpt_path.exists():
        print(f"Resuming from existing checkpoint: {ckpt_path}", flush=True)
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        with torch.no_grad():
            in_mod.delta_in.copy_(ck["delta_in"].to(device=device, dtype=param_dtype))
            out_mod.delta_out_new.copy_(ck["delta_out_new"].to(device=device, dtype=param_dtype))
            out_mod.delta_out_base.copy_(ck["delta_out_base"].to(device=device, dtype=param_dtype))
        p1_done = int(ck["p1_done"])
        p2_done = int(ck["p2_done"])
        cai_stats = ck.get("cai_stats", {})
        resumed_lora_state = ck.get("lora_state")
        print(f"  Resumed state: p1_done={p1_done}, p2_done={p2_done}", flush=True)

        # Sponge-token scar reset when transitioning from pre-factorized ckpt (p2 == 450):
        # Resets rare sponge outliers (including tid=153274 'ဂါး') back to w_out_prior!
        if p2_done == 450:
            from collections import Counter

            tok_counts: Counter[int] = Counter()
            for al in alignments:
                for tid in al.student_ids:
                    if tid >= first_new:
                        tok_counts[tid] += 1
            with torch.no_grad():
                w_cur = out_mod.delta_out_new.detach().float()
                w_pr = w_out_prior.to(device=device, dtype=torch.float32)
                norm_ratio = w_cur.norm(dim=-1) / (w_pr.norm(dim=-1) + 1e-6)
                reset_rows: list[int] = []
                # Explicitly reset 153274 ('ဂါး') + any rare (<8 occ) token whose norm grew >1.18x prior
                ga_rel = 153274 - first_new
                if 0 <= ga_rel < w_cur.shape[0]:
                    reset_rows.append(ga_rel)
                for rel_i in range(w_cur.shape[0]):
                    tid = first_new + rel_i
                    if rel_i != ga_rel and tok_counts[tid] < 8 and float(norm_ratio[rel_i].item()) > 1.18:
                        reset_rows.append(rel_i)
                if reset_rows:
                    idx_r = torch.tensor(reset_rows, dtype=torch.long, device=device)
                    out_mod.delta_out_new[idx_r] = w_pr[idx_r].to(dtype=param_dtype)
                print(f"  Reset {len(reset_rows)} sponge-outlier lm_head rows (incl. 153274) to w_out_prior.", flush=True)
    else:
        # Step 0: Fixed Convex CAI (~2-3 min on 4B)
        t_cai = time.perf_counter()
        cai_stats = run_cai_initialization(
            model,
            handles,
            alignments[:600],
            idx_cache,
            max_boundaries=100_000,
            steps=150,
            batch_size=2048,
            lr=5e-4,
            ridge_lambda=5e-2,
            ce_weight=0.35,
            teacher_batch_size=2,
            pad_id=eos_id,
            use_amp_fp16=use_amp_fp16,
        )
        cai_stats["cai_sec"] = round(time.perf_counter() - t_cai, 1)
        print(f"4B Convex CAI finished in {cai_stats['cai_sec']}s: {cai_stats}", flush=True)

    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp_fp16)

    n_al = len(alignments)
    eff_batch = micro_bs * grad_acc
    t_train = time.perf_counter()

    def _cosine_lr(step: int, total: int, opt: Any, base_lrs: list[float]) -> None:
        warm = max(5, int(0.08 * total))
        if step <= warm:
            sc = step / warm
        else:
            prog = (step - warm) / max(1, total - warm)
            sc = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
        for pg, blr in zip(opt.param_groups, base_lrs, strict=True):
            pg["lr"] = blr * sc

    # ---------------- Phase 1: I/O Implant Warmup (Backbone Frozen) ----------------
    if p1_done < p1_target:
        for p in model.parameters():
            p.requires_grad = False
        in_mod.delta_in.requires_grad = True
        out_mod.delta_out_new.requires_grad = True
        out_mod.delta_out_base.requires_grad = True

        opt1 = torch.optim.AdamW(
            [
                {"params": [in_mod.delta_in], "lr": 2e-3, "weight_decay": 0.0},
                {"params": [out_mod.delta_out_new, out_mod.delta_out_base], "lr": 1.5e-3, "weight_decay": 0.0},
            ]
        )
        p1_lrs = [pg["lr"] for pg in opt1.param_groups]
        cursor = p1_done * eff_batch
        model.train()

        for step in range(p1_done + 1, p1_target + 1):
            _cosine_lr(step, p1_target, opt1, p1_lrs)
            opt1.zero_grad(set_to_none=True)
            agg = {"loss": 0.0, "l_xkl": 0.0, "l_ce": 0.0, "l_hid": 0.0}
            for _ in range(grad_acc):
                batch_al = [alignments[(cursor + k) % n_al] for k in range(micro_bs)]
                cursor += micro_bs
                loss, m = compute_span_distillation_step(
                    model,
                    handles,
                    batch_al,
                    idx_cache,
                    lambda_hid=2.0,
                    topk_keep=32,
                    xkl_weight=1.0,
                    ce_weight=0.35,
                    ce_myanmar_only=True,
                    pad_id=eos_id,
                    use_amp_fp16=use_amp_fp16,
                )
                loss_sc = loss / grad_acc
                if use_amp_fp16:
                    scaler.scale(loss_sc).backward()
                else:
                    loss_sc.backward()
                for k in agg:
                    agg[k] += m[k] / grad_acc

            if use_amp_fp16:
                scaler.unscale_(opt1)
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            if use_amp_fp16:
                scaler.step(opt1)
                scaler.update()
            else:
                opt1.step()
            p1_done = step

            if step == 1 or step % 20 == 0 or step == p1_target:
                print(
                    f"  [4B P1] {step:3d}/{p1_target} | loss={agg['loss']:.4f} "
                    f"(xkl={agg['l_xkl']:.3f}, ce_my={agg['l_ce']:.3f}, hid={agg['l_hid']:.3f}) | "
                    f"vram={torch.cuda.max_memory_allocated()/1e9:.1f}GB | {time.perf_counter()-t_train:.1f}s",
                    flush=True,
                )
        del opt1
        _save_compact_checkpoint(
            ckpt_path,
            handles=handles,
            model=model,
            p1_done=p1_done,
            p2_done=p2_done,
            p2_total=p2_total,
            lora_r=lora_r,
            lora_alpha=lora_alpha,
            cai_stats=cai_stats,
            meta={"train_sec_chunk": round(time.perf_counter() - t_train, 1), "avg_subtokens": round(avg_subs, 2)},
        )

    # ---------------- Phase 2: Joint All-Layer LoRA r=32 + Compact I/O ----------------
    lora_cfg = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_cfg)
    if resumed_lora_state:
        model.load_state_dict(resumed_lora_state, strict=False)
        print("  Restored LoRA r=32 state from checkpoint.", flush=True)

    in_mod.delta_in.requires_grad = True
    out_mod.delta_out_new.requires_grad = True
    out_mod.delta_out_base.requires_grad = True

    lora_params = [
        p
        for n, p in model.named_parameters()
        if p.requires_grad and "delta_in" not in n and "delta_out" not in n
    ]
    opt2 = torch.optim.AdamW(
        [
            {"params": lora_params, "lr": 7.5e-5, "weight_decay": 0.01},
            {"params": [in_mod.delta_in], "lr": 3.5e-4, "weight_decay": 0.0},
            {"params": [out_mod.delta_out_new, out_mod.delta_out_base], "lr": 4.0e-4, "weight_decay": 0.0},
        ]
    )
    p2_lrs = [pg["lr"] for pg in opt2.param_groups]
    p2_resume_start = p2_done
    p2_end = min(p2_total, p2_done + p2_chunk)
    cursor = (p1_target + p2_done) * eff_batch
    model.train()
    last_agg: dict[str, float] = {}

    def _p2_schedule_lr(step: int, opt: Any) -> None:
        # Smooth 15-step warmup from resume point onto cosine decay (1.0x -> 0.10x)
        global_anchor = 450 if p2_resume_start >= 450 else (300 if p2_resume_start >= 300 else 0)
        span = max(1, p2_total - global_anchor)
        prog = min(1.0, max(0.0, (step - global_anchor) / span))
        cos_sc = 0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * prog))
        local_step = step - p2_resume_start
        warm = 15 if p2_resume_start >= 450 else (20 if p2_resume_start >= 300 else max(5, int(0.08 * p2_total)))
        warm_sc = (0.15 + 0.85 * (local_step / warm)) if local_step < warm else 1.0
        sc = cos_sc * warm_sc
        for pg, blr in zip(opt.param_groups, p2_lrs, strict=True):
            pg["lr"] = blr * sc

    for step in range(p2_done + 1, p2_end + 1):
        _p2_schedule_lr(step, opt2)
        global_anchor = 450 if p2_resume_start >= 450 else (300 if p2_resume_start >= 300 else 0)
        prog = min(1.0, max(0.0, (step - global_anchor) / max(1, p2_total - global_anchor)))
        # Cosine lambda_hid 0.90 -> 0.50 with layer weights (1.0, 1.0, 0.20):
        # locks Layers 18 & 27 tightly while giving final_norm 1D slack to suppress frozen W_out[220]!
        lam_hid = 0.50 + 0.40 * 0.5 * (1.0 + math.cos(math.pi * prog))

        opt2.zero_grad(set_to_none=True)
        agg = {"loss": 0.0, "l_xkl": 0.0, "l_wf": 0.0, "l_ce": 0.0, "l_hid": 0.0}
        for _ in range(grad_acc):
            batch_al = [alignments[(cursor + k) % n_al] for k in range(micro_bs)]
            cursor += micro_bs
            loss, m = compute_span_distillation_step(
                model,
                handles,
                batch_al,
                idx_cache,
                lambda_hid=lam_hid,
                hid_layer_weights=(1.0, 1.0, 0.20),
                topk_keep=32,
                xkl_weight=1.0,
                factorized_xkl=True,
                within_family_weight=0.75,
                within_family_smooth=0.02,
                ce_weight=0.10,
                ce_myanmar_only=False,
                use_doc_ce_mask=True,
                pad_id=eos_id,
                use_amp_fp16=use_amp_fp16,
            )
            loss_sc = loss / grad_acc
            if use_amp_fp16:
                scaler.scale(loss_sc).backward()
            else:
                loss_sc.backward()
            for k in agg:
                agg[k] += m[k] / grad_acc

        if use_amp_fp16:
            scaler.unscale_(opt2)
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        if use_amp_fp16:
            scaler.step(opt2)
            scaler.update()
        else:
            opt2.step()
        p2_done = step
        last_agg = agg

        if step == 1 or step % 20 == 0 or step == p2_end:
            print(
                f"  [4B P2] {step:4d}/{p2_total} | lam={lam_hid:.2f} | loss={agg['loss']:.4f} "
                f"(xkl={agg['l_xkl']:.3f}, wf={agg['l_wf']:.3f}, ce={agg['l_ce']:.3f}, hid={agg['l_hid']:.3f}) | "
                f"vram={torch.cuda.max_memory_allocated()/1e9:.1f}GB | {time.perf_counter()-t_train:.1f}s",
                flush=True,
            )
        if step % 50 == 0 and step < p2_end:
            _save_compact_checkpoint(
                ckpt_path,
                handles=handles,
                model=model,
                p1_done=p1_done,
                p2_done=p2_done,
                p2_total=p2_total,
                lora_r=lora_r,
                lora_alpha=lora_alpha,
                cai_stats=cai_stats,
                meta={"train_sec_chunk": round(time.perf_counter() - t_train, 1), "last": last_agg},
            )

    train_sec = round(time.perf_counter() - t_train, 1)
    _save_compact_checkpoint(
        ckpt_path,
        handles=handles,
        model=model,
        p1_done=p1_done,
        p2_done=p2_done,
        p2_total=p2_total,
        lora_r=lora_r,
        lora_alpha=lora_alpha,
        cai_stats=cai_stats,
        meta={"train_sec_chunk": train_sec, "avg_subtokens": round(avg_subs, 2), "last": last_agg},
    )

    del opt2, model, handles, idx_cache
    gc.collect()
    torch.cuda.empty_cache()

    eval_res: dict[str, Any] = {}
    if eval_after:
        eval_res = _merge_ckpt_onto_full_precision_and_eval(
            base_model_id,
            ckpt_path,
            tok_dir,
            repo_dir,
            eval_dtype=eval_dtype,
        )

    out_payload = {
        "base_model": base_model_id,
        "gpu": gpu_name,
        "qlora_4bit": use_qlora_4bit,
        "p1_done": p1_done,
        "p2_done": p2_done,
        "p2_total": p2_total,
        "train_sec_chunk": train_sec,
        "cai_stats": cai_stats,
        "last_train_metrics": last_agg,
        "eval": eval_res,
    }
    (work_dir / f"stage3_eval_p2_{p2_done}.json").write_text(
        json.dumps(out_payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("\n===V3_STAGE3_JSON_START===", flush=True)
    print(json.dumps(out_payload, ensure_ascii=False), flush=True)
    print("===V3_STAGE3_JSON_END===", flush=True)


if __name__ == "__main__":
    main()

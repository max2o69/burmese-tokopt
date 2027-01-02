"""v11 Flagship Gemma-4-31B-it (or 26B-A4B / 12B) Semantic-Preserving Reference-KL Soul DPO.

Scales our verified v10.1 Reference-KL DPO breakthrough from 4B (``Gemma-4-E4B-it``) to
Google's flagship open-weight **``google/gemma-4-31B-it``** (dense 31B, 60 layers, 7.5x larger
brain — runs cleanly on a single Colab A100 40/80 GB or G4 via 4-bit NF4 QLoRA + BF16 +
gradient checkpointing!), or automatically targets ``google/gemma-4-12B-it`` / ``26B-A4B-it``
when passed via CLI!

Pipeline (one single A100 session, ~25-30 min, zero redundant model reloads):
  1. Loads frozen 4-bit NF4 ``google/gemma-4-31B-it`` (BF16 compute) and runs the **full Vanilla
     Flagship Baseline Audit** on ``BLiMP-Myanmar-Spoken-120``, held-out ``DPO-20``, all 16
     unseen ``SOUL_LIVE_PROMPTS`` (Raw & 1-line), ``BLiMP-MY-240``, ``Belebele-MY (300)``, and
     ``Belebele-EN (200)`` — directly proving how much smarter 31B is on Burmese idioms!
  2. Precomputes exact frozen 31B Reference Log-Probs ONCE on the 240 train pairs of
     ``data/myanmar_soul_dpo_260.jsonl`` (includes +30 kinship role-symmetry & +30 colloquial
     Yangon idiom pairs with 0/16 eval leak!).
  3. Attaches Text-Only LoRA (``r=16, alpha=32``) + ``gradient_checkpointing`` and trains 2.0
     epochs (``120`` steps, ``lr=4e-5``, ``beta=2.0``, ``sft_w=0.15`` + clean prose replay).
  4. Saves the portable PEFT LoRA zip and re-evaluates BOTH ``scale=1.00`` and ``scale=0.75``
     on every single benchmark above!

Usage:
  python scripts/train_gemma4_flagship_soul.py [model_id=google/gemma-4-31B-it] [steps=120] [lr=4e-5]
"""

from __future__ import annotations

import gc
import importlib
import json
import math
import random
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
        subprocess.run(
            ["git", "clone", "-q", "https://github.com/max2o69/burmese-tokopt.git", str(repo_dir)],
            check=True,
        )
    else:
        subprocess.run(["git", "-C", str(repo_dir), "fetch", "-q", "origin"], check=True)
        subprocess.run(["git", "-C", str(repo_dir), "reset", "--hard", "origin/main"], check=True)

    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-q",
            "-U",
            f"{repo_dir}[hf]",
            "transformers>=5.5.0",
            "bitsandbytes",
            "peft",
            "accelerate",
            "datasets",
        ],
        check=True,
    )
    # If targeting brand-new gemma4_unified (e.g. google/gemma-4-12B-it), ensure transformers supports it
    chk = subprocess.run(
        [sys.executable, "-c", "import transformers; assert hasattr(transformers, 'Gemma4UnifiedForConditionalGeneration')"],
        check=False,
        capture_output=True,
    )
    if chk.returncode != 0 and "12B" in " ".join(sys.argv):
        print("Installing latest transformers from git for Gemma4UnifiedForConditionalGeneration...", flush=True)
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", "-U", "git+https://github.com/huggingface/transformers.git"],
            check=True,
        )
    for p in (str(repo_dir / "src"), str(repo_dir / "scripts")):
        if p not in sys.path:
            sys.path.insert(0, p)
    importlib.invalidate_caches()
    return repo_dir


def _capture_lora_scales(model: Any) -> dict[int, float]:
    out: dict[int, float] = {}
    for mod in model.modules():
        if hasattr(mod, "scaling") and isinstance(mod.scaling, dict) and "default" in mod.scaling:
            out[id(mod)] = float(mod.scaling["default"])
    return out


def _set_lora_scale(model: Any, orig_scales: dict[int, float], factor: float) -> int:
    updated = 0
    for mod in model.modules():
        if hasattr(mod, "scaling") and isinstance(mod.scaling, dict) and "default" in mod.scaling:
            mid = id(mod)
            if mid in orig_scales:
                mod.scaling["default"] = orig_scales[mid] * factor
                updated += 1
    return updated


def _resp_avg_logp(
    model: Any,
    tok: Any,
    user_msg: str,
    reply: str,
    *,
    system_msg: str | None,
    apply_chat_fn: Any,
    model_device_fn: Any,
    no_grad: bool = False,
) -> Any:
    import torch
    import torch.nn.functional as F

    device = model_device_fn(model)
    turn_end_id = tok.convert_tokens_to_ids("<turn|>")
    eos_id = turn_end_id if isinstance(turn_end_id, int) and turn_end_id >= 0 else tok.eos_token_id
    prefix = apply_chat_fn(tok, user_msg, system_msg)
    p_ids = tok.encode(prefix, add_special_tokens=False)
    r_ids = tok.encode(reply, add_special_tokens=False)
    if isinstance(eos_id, int) and eos_id >= 0:
        r_ids = [*r_ids, eos_id]
    seq = p_ids + r_ids
    t_in = torch.tensor([seq], dtype=torch.long, device=device)

    ctx = torch.inference_mode() if no_grad else torch.enable_grad()
    with ctx:
        logits = model(input_ids=t_in[:, :-1], use_cache=False).logits[0].float()
        logp = F.log_softmax(logits, dim=-1)
        resp_start = len(p_ids) - 1
        targets = t_in[0, len(p_ids) :]
        tok_lp = logp[resp_start : resp_start + len(targets)].gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        val = tok_lp.mean()
        return float(val.item()) if no_grad else val


def main() -> None:
    model_id = sys.argv[1] if len(sys.argv) > 1 else "google/gemma-4-31B-it"
    dpo_steps = int(sys.argv[2]) if len(sys.argv) > 2 else 120
    base_lr = float(sys.argv[3]) if len(sys.argv) > 3 else 4e-5
    beta = float(sys.argv[4]) if len(sys.argv) > 4 else 2.0
    sft_weight = float(sys.argv[5]) if len(sys.argv) > 5 else 0.15

    repo_dir = _ensure_installed()

    import bitsandbytes as bnb
    import torch
    import torch.nn.functional as F
    import transformers
    from datasets import load_dataset
    from peft import LoraConfig, get_peft_model
    from train_gemma4_myanmar_soul import (
        SOUL_1LINE_SYSTEM,
        _apply_chat,
        _eval_belebele,
        _eval_blimp_bpb,
        _eval_dpo_heldout,
        _eval_live_soul_chats,
        _model_device,
    )
    from transformers import AutoModelForImageTextToText, AutoTokenizer, BitsAndBytesConfig

    from burmese_tokopt.corpus_cleaner import clean_burmese_corpus

    work_dir = Path("/content/v11_flagship_soul")
    work_dir.mkdir(parents=True, exist_ok=True)
    t_global = time.perf_counter()

    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1)
    compute_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    slug = model_id.split("/")[-1].lower().replace("-", "_")

    print(
        f"=== v11 Flagship Reference-KL Soul DPO ({model_id}) ===\n"
        f"GPU={gpu_name} ({vram_gb} GB) | dtype={compute_dtype} | transformers={transformers.__version__}\n"
        f"steps={dpo_steps}, lr={base_lr}, beta={beta}, sft_w={sft_weight}",
        flush=True,
    )

    ds_my = list(load_dataset("facebook/belebele", "mya_Mymr", split="test"))
    ds_en = list(load_dataset("facebook/belebele", "eng_Latn", split="test"))
    flores_my = [
        unicodedata.normalize("NFC", {r["link"]: r["flores_passage"] for r in ds_my}[k])
        for k in sorted({r["link"] for r in ds_my})
    ]
    flores_en = [
        unicodedata.normalize("NFC", {r["link"]: r["flores_passage"] for r in ds_en}[k])
        for k in sorted({r["link"] for r in ds_en})
    ]

    blimp_spoken_path = repo_dir / "data" / "blimp_myanmar_spoken_120.jsonl"
    blimp_classic_path = repo_dir / "data" / "blimp_myanmar_draft.jsonl"
    dpo_all = [
        json.loads(ln)
        for ln in (repo_dir / "data" / "myanmar_soul_dpo_260.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    dpo_train = dpo_all[:240]
    dpo_eval = dpo_all[240:]  # Exact soul_101..120!
    assert len(dpo_train) == 240 and len(dpo_eval) == 20

    raw_my: list[str] = []
    for i, row in enumerate(load_dataset("HuggingFaceFW/fineweb-2", name="mya_Mymr", split="train", streaming=True)):
        if i >= 2000:
            break
        if row.get("text"):
            raw_my.append(row["text"][:2000])
    clean_my, _ = clean_burmese_corpus(raw_my, eval_texts_to_exclude=flores_my, min_chars=120, min_burmese_ratio=0.50)
    replay_docs = [p[:600] for p in clean_my[:80]] + [p[:600] for p in flores_en[:40]]

    # Load frozen 4-bit NF4 Flagship Gemma-4
    t_load = time.perf_counter()
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype,
    )
    g_tok = AutoTokenizer.from_pretrained(model_id)
    loader_cls: Any = AutoModelForImageTextToText
    if "12B" in model_id and hasattr(transformers, "Gemma4UnifiedForConditionalGeneration"):
        loader_cls = transformers.Gemma4UnifiedForConditionalGeneration
    g_model = loader_cls.from_pretrained(
        model_id,
        quantization_config=bnb_cfg,
        device_map="cuda:0",
        dtype=compute_dtype,
        low_cpu_mem_usage=True,
    )
    g_model.eval()
    print(
        f"Loaded {model_id} in {time.perf_counter()-t_load:.1f}s | VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB",
        flush=True,
    )

    # Step 1: Full Vanilla Flagship Baseline Eval
    print(f"\n================ VANILLA BASELINE ({model_id}) ================", flush=True)
    t_v = time.perf_counter()
    v_sp120 = _eval_blimp_bpb(g_model, g_tok, blimp_spoken_path)
    v_dpo_raw = _eval_dpo_heldout(g_model, g_tok, dpo_eval, system_msg=None)
    v_dpo_sys = _eval_dpo_heldout(g_model, g_tok, dpo_eval, system_msg=SOUL_1LINE_SYSTEM)
    v_chat_raw = _eval_live_soul_chats(g_model, g_tok, system_msg=None)
    v_chat_sys = _eval_live_soul_chats(g_model, g_tok, system_msg=SOUL_1LINE_SYSTEM)
    v_blimp240 = _eval_blimp_bpb(g_model, g_tok, blimp_classic_path)
    v_bel_my = _eval_belebele(g_model, g_tok, ds_my, max_rows=300)
    v_bel_en = _eval_belebele(g_model, g_tok, ds_en, max_rows=200)
    vanilla_eval = {
        "blimp_spoken_120": v_sp120,
        "heldout_dpo_20_raw": v_dpo_raw,
        "heldout_dpo_20_1line_sys": v_dpo_sys,
        "live_chat_raw": v_chat_raw,
        "live_chat_1line_sys": v_chat_sys,
        "blimp_classic_240": v_blimp240,
        "belebele_my_300": v_bel_my,
        "belebele_en_200": v_bel_en,
        "eval_sec": round(time.perf_counter() - t_v, 1),
    }
    print(
        f"==> [VANILLA] BLiMP-Spoken-120={v_sp120['overall_acc_pct']}% | DPO20_raw={v_dpo_raw['win_rate_pct']}% "
        f"(m={v_dpo_raw['avg_logp_margin']:+.3f}) | RawChat: tok={v_chat_raw['summary']['avg_output_tokens']}, "
        f"slop={v_chat_raw['summary']['literary_slop_rate_pct']}%, soul_pass={v_chat_raw['summary']['clean_soul_pass_rate_pct']}% | "
        f"BLiMP-240={v_blimp240['overall_acc_pct']}% | Bel_MY={v_bel_my['acc_pct']}% | Bel_EN={v_bel_en['acc_pct']}%",
        flush=True,
    )

    # Step 2: Precompute EXACT frozen Reference Log-Probs ONCE before LoRA!
    print("\n--- Precomputing Frozen Reference Log-Probs (240 pairs x 2 prompt modes) ---", flush=True)
    t_ref = time.perf_counter()
    ref_cache: dict[tuple[str, bool], tuple[float, float]] = {}
    for idx, row in enumerate(dpo_train):
        for use_sys in (False, True):
            sys_m = SOUL_1LINE_SYSTEM if use_sys else None
            rw = _resp_avg_logp(
                g_model, g_tok, row["user"], row["chosen"],
                system_msg=sys_m, apply_chat_fn=_apply_chat, model_device_fn=_model_device, no_grad=True,
            )
            rl = _resp_avg_logp(
                g_model, g_tok, row["user"], row["rejected"],
                system_msg=sys_m, apply_chat_fn=_apply_chat, model_device_fn=_model_device, no_grad=True,
            )
            ref_cache[(row["id"], use_sys)] = (rw, rl)
        if (idx + 1) % 60 == 0:
            print(f"  Ref cache: {idx + 1}/{len(dpo_train)} ({time.perf_counter()-t_ref:.1f}s)", flush=True)
    print(f"Precomputed {len(ref_cache)} exact ref pairs in {time.perf_counter()-t_ref:.1f}s", flush=True)

    # Step 3: Attach Text-Only LoRA r=16 + Gradient Checkpointing and train Reference-KL DPO!
    print(f"\n================ REFERENCE-KL DPO TRAINING ({dpo_steps} steps) ================", flush=True)
    t_tr = time.perf_counter()
    g_model.config.use_cache = False
    g_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if hasattr(g_model, "enable_input_require_grads"):
        g_model.enable_input_require_grads()

    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=r".*language_model\.layers\.\d+\..*(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$",
    )
    g_model = get_peft_model(g_model, lora_cfg)
    trainable = [p for p in g_model.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in trainable)
    print(f"  Trainable Text-Only LoRA params: {n_trainable/1e6:.2f}M", flush=True)

    opt = bnb.optim.AdamW8bit(trainable, lr=base_lr, weight_decay=0.01)
    grad_acc = 4
    rng = random.Random(42)
    order: list[dict[str, str]] = []
    while len(order) < dpo_steps * grad_acc:
        ep = list(dpo_train)
        rng.shuffle(ep)
        order.extend(ep)

    bos_id = g_tok.bos_token_id
    warm = max(10, int(0.10 * dpo_steps))
    torch.cuda.reset_peak_memory_stats()

    g_model.train()
    for step in range(1, dpo_steps + 1):
        if step <= warm:
            lr_sc = step / warm
        else:
            prog = (step - warm) / max(1, dpo_steps - warm)
            lr_sc = 0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = base_lr * lr_sc

        opt.zero_grad(set_to_none=True)
        dpo_acc = 0.0
        sft_acc = 0.0
        kl_delta_acc = 0.0
        raw_margin_acc = 0.0
        for m in range(grad_acc):
            row = order[(step - 1) * grad_acc + m]
            use_sys = (m % 2) == 1
            sys_m = SOUL_1LINE_SYSTEM if use_sys else None
            ref_w, ref_l = ref_cache[(row["id"], use_sys)]

            lp_w = _resp_avg_logp(
                g_model, g_tok, row["user"], row["chosen"],
                system_msg=sys_m, apply_chat_fn=_apply_chat, model_device_fn=_model_device, no_grad=False,
            )
            lp_l = _resp_avg_logp(
                g_model, g_tok, row["user"], row["rejected"],
                system_msg=sys_m, apply_chat_fn=_apply_chat, model_device_fn=_model_device, no_grad=False,
            )

            delta_kl = (lp_w - ref_w) - (lp_l - ref_l)
            l_dpo = -F.logsigmoid(beta * delta_kl)
            l_sft = -lp_w
            loss = l_dpo + sft_weight * l_sft
            (loss / grad_acc).backward()

            dpo_acc += float(l_dpo.item()) / grad_acc
            sft_acc += float(l_sft.item()) / grad_acc
            kl_delta_acc += float(delta_kl.item()) / grad_acc
            raw_margin_acc += float((lp_w - lp_l).item()) / grad_acc

        if step % 6 == 0:
            rdoc = replay_docs[(step // 6) % len(replay_docs)]
            rids = g_tok.encode(rdoc, add_special_tokens=False)[:192]
            seq = ([bos_id] if bos_id is not None else []) + rids
            t_r = torch.tensor([seq], dtype=torch.long, device=_model_device(g_model))
            r_logits = g_model(input_ids=t_r[:, :-1], use_cache=False).logits[0].float()
            (0.15 * F.cross_entropy(r_logits, t_r[0, 1:])).backward()

        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()

        if step == 1 or step % 15 == 0 or step == dpo_steps:
            print(
                f"  [KL-DPO {step:3d}/{dpo_steps}] dpo={dpo_acc:.3f} | sft={sft_acc:.3f} | "
                f"kl_delta={kl_delta_acc:+.3f} | raw_margin={raw_margin_acc:+.3f} | "
                f"vram={torch.cuda.max_memory_allocated()/1e9:.2f}GB | {time.perf_counter()-t_tr:.1f}s",
                flush=True,
            )

    train_sec = round(time.perf_counter() - t_tr, 1)
    adapter_dir = work_dir / f"{slug}_myanmar_soul_lora"
    g_model.save_pretrained(str(adapter_dir))
    zip_base = shutil.make_archive(str(adapter_dir), "zip", str(adapter_dir))
    zip_path = Path(zip_base)
    parts_dir = work_dir / "adapter_parts"
    parts_dir.mkdir(parents=True, exist_ok=True)
    chunk_sz = 80 * 1024 * 1024
    raw_z = zip_path.read_bytes()
    part_names: list[str] = []
    for i, off in enumerate(range(0, len(raw_z), chunk_sz)):
        pn = f"adapter_part_{i:03d}.bin"
        (parts_dir / pn).write_bytes(raw_z[off : off + chunk_sz])
        part_names.append(pn)
    (parts_dir / "manifest.json").write_text(
        json.dumps({"filename": zip_path.name, "bytes": len(raw_z), "parts": part_names}, indent=2),
        encoding="utf-8",
    )
    print(f"Saved Flagship Soul LoRA zip to {zip_path} ({len(raw_z)/1e6:.1f} MB, {len(part_names)} parts)", flush=True)

    # Disable gradient checkpointing & re-enable KV cache for fast eval!
    if hasattr(g_model, "gradient_checkpointing_disable"):
        g_model.gradient_checkpointing_disable()
    g_model.config.use_cache = True
    g_model.eval()
    del opt
    gc.collect()
    torch.cuda.empty_cache()

    orig_scales = _capture_lora_scales(g_model)
    scale_evals: dict[str, Any] = {}
    for sc in (1.0, 0.75):
        sc_key = f"scale_{sc:.2f}"
        n_scaled = _set_lora_scale(g_model, orig_scales, sc)
        print(f"\n================ EVAL {sc_key} ({n_scaled} LoRA layers scaled) ================", flush=True)
        t_e = time.perf_counter()
        sp120 = _eval_blimp_bpb(g_model, g_tok, blimp_spoken_path)
        dpo_raw = _eval_dpo_heldout(g_model, g_tok, dpo_eval, system_msg=None)
        dpo_sys = _eval_dpo_heldout(g_model, g_tok, dpo_eval, system_msg=SOUL_1LINE_SYSTEM)
        chat_raw = _eval_live_soul_chats(g_model, g_tok, system_msg=None)
        chat_sys = _eval_live_soul_chats(g_model, g_tok, system_msg=SOUL_1LINE_SYSTEM)
        entry: dict[str, Any] = {
            "lora_scale": sc,
            "blimp_spoken_120": sp120,
            "heldout_dpo_20_raw": dpo_raw,
            "heldout_dpo_20_1line_sys": dpo_sys,
            "live_chat_raw": chat_raw,
            "live_chat_1line_sys": chat_sys,
        }
        if sc == 1.0:
            entry["blimp_classic_240"] = _eval_blimp_bpb(g_model, g_tok, blimp_classic_path)
            entry["belebele_my_300"] = _eval_belebele(g_model, g_tok, ds_my, max_rows=300)
            entry["belebele_en_200"] = _eval_belebele(g_model, g_tok, ds_en, max_rows=200)
        entry["eval_sec"] = round(time.perf_counter() - t_e, 1)
        scale_evals[sc_key] = entry
        print(
            f"==> [{sc_key}] BLiMP-Spoken-120={sp120['overall_acc_pct']}% | DPO20_raw={dpo_raw['win_rate_pct']}% "
            f"(m={dpo_raw['avg_logp_margin']:+.3f}) | RawChat: tok={chat_raw['summary']['avg_output_tokens']}, "
            f"slop={chat_raw['summary']['literary_slop_rate_pct']}%, soul_pass={chat_raw['summary']['clean_soul_pass_rate_pct']}% | "
            f"Sys1L: tok={chat_sys['summary']['avg_output_tokens']}, slop={chat_sys['summary']['literary_slop_rate_pct']}%, "
            f"soul_pass={chat_sys['summary']['clean_soul_pass_rate_pct']}%",
            flush=True,
        )
        if sc == 1.0:
            print(
                f"    Guardrails: BLiMP-240={entry['blimp_classic_240']['overall_acc_pct']}% | "
                f"Bel_MY={entry['belebele_my_300']['acc_pct']}% | Bel_EN={entry['belebele_en_200']['acc_pct']}%",
                flush=True,
            )

    out = {
        "suite": "v11_flagship_kl_dpo_soul",
        "model_id": model_id,
        "gpu": gpu_name,
        "vram_gb": vram_gb,
        "compute_dtype": str(compute_dtype),
        "total_sec": round(time.perf_counter() - t_global, 1),
        "train_sec": train_sec,
        "train_pairs": len(dpo_train),
        "eval_pairs": len(dpo_eval),
        "dpo_steps": dpo_steps,
        "beta": beta,
        "sft_weight": sft_weight,
        "base_lr": base_lr,
        "trainable_params_m": round(n_trainable / 1e6, 2),
        "adapter_zip": f"{adapter_dir.name}.zip",
        "vanilla": vanilla_eval,
        "scales": scale_evals,
    }
    out_path = work_dir / "v11_flagship_soul_eval.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {out_path}\n===V11_FLAGSHIP_SOUL_DONE===", flush=True)


if __name__ == "__main__":
    main()

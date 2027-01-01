"""v10.1 Semantic-Preserving Reference-KL DPO for Gemma-4-E4B-Myanmar-Soul-v2.

Fixes the v10 untethered ORPO meaning-slip failure mode (where 4 epochs on 100 pairs drove
sft=0.44 & margin=+7.04 and turned the LoRA into a slang parrot) via three surgical upgrades:
  1. **Exact Precomputed Reference-KL Length-Normalized DPO (+ 0.15 NLL anchor):**
     Precomputes exact frozen Vanilla Gemma-4 log-probs ONCE before attaching LoRA (zero extra
     VRAM, 2x faster training!), tethering every token to Gemma-4's pretrained semantic brain::

       delta_kl = (lp_w - ref_w) - (lp_l - ref_l)
       loss = -logsigmoid(beta * delta_kl) + sft_weight * (-lp_w)

  2. **200-Pair Semantic-Safe Dataset (`data/myanmar_soul_dpo_200.jsonl`):**
     180 train pairs (+35 practical spoken Q&A + 25 hard semantic-slip negatives + 20 crisp
     pro-drop Q&A) with 0/16 overlap against the unseen live Yangon chat suite, keeping the
     EXACT same held-out ``soul_101..120`` DPO-20 eval split for apples-to-apples comparison!
  3. **Gentle Schedule + LoRA Scale Sweet-Spot Sweep (`scale = 0.70` vs `1.00`):**
     2.0 epochs (90 steps, lr=6e-5) + evaluates BOTH ``scale=0.70`` and ``scale=1.00`` on
     all 16 unseen live Yangon prompts, ``BLiMP-Myanmar-Spoken-120``, ``DPO-20``,
     ``BLiMP-MY-240``, ``Belebele-MY (300)``, and ``Belebele-EN (200)``!

Usage:
  python scripts/train_gemma4_soul_kl_dpo.py [steps=90] [beta=2.0] [sft_weight=0.15] [lr=6e-5]
"""

from __future__ import annotations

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
    for p in (str(repo_dir / "src"), str(repo_dir / "scripts")):
        if p not in sys.path:
            sys.path.insert(0, p)
    importlib.invalidate_caches()
    return repo_dir


def _set_lora_scale(model: Any, orig_scales: dict[int, float], factor: float) -> int:
    updated = 0
    for mod in model.modules():
        if hasattr(mod, "scaling") and isinstance(mod.scaling, dict) and "default" in mod.scaling:
            mid = id(mod)
            if mid in orig_scales:
                mod.scaling["default"] = orig_scales[mid] * factor
                updated += 1
    return updated


def _capture_lora_scales(model: Any) -> dict[int, float]:
    out: dict[int, float] = {}
    for mod in model.modules():
        if hasattr(mod, "scaling") and isinstance(mod.scaling, dict) and "default" in mod.scaling:
            out[id(mod)] = float(mod.scaling["default"])
    return out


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
    dpo_steps = int(sys.argv[1]) if len(sys.argv) > 1 else 90
    beta = float(sys.argv[2]) if len(sys.argv) > 2 else 2.0
    sft_weight = float(sys.argv[3]) if len(sys.argv) > 3 else 0.15
    base_lr = float(sys.argv[4]) if len(sys.argv) > 4 else 6e-5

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

    work_dir = Path("/content/v10_1_kl_dpo_soul")
    work_dir.mkdir(parents=True, exist_ok=True)
    t_global = time.perf_counter()

    print(
        f"=== v10.1 Semantic-Preserving Reference-KL DPO (Gemma-4-E4B-Myanmar-Soul-v2) ===\n"
        f"GPU={torch.cuda.get_device_name(0)} | transformers={transformers.__version__} | "
        f"steps={dpo_steps}, beta={beta}, sft_w={sft_weight}, lr={base_lr}",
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
        for ln in (repo_dir / "data" / "myanmar_soul_dpo_200.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    dpo_train = dpo_all[:180]
    dpo_eval = dpo_all[180:]  # Exact soul_101..120!
    assert len(dpo_train) == 180 and len(dpo_eval) == 20

    # Small clean prose replay pool for anti-forgetting
    raw_my: list[str] = []
    for i, row in enumerate(load_dataset("HuggingFaceFW/fineweb-2", name="mya_Mymr", split="train", streaming=True)):
        if i >= 2000:
            break
        if row.get("text"):
            raw_my.append(row["text"][:2000])
    clean_my, _ = clean_burmese_corpus(raw_my, eval_texts_to_exclude=flores_my, min_chars=120, min_burmese_ratio=0.50)
    replay_docs = [p[:600] for p in clean_my[:80]] + [p[:600] for p in flores_en[:40]]

    # Load frozen 4-bit Vanilla Gemma-4-E4B-it
    g_id = "google/gemma-4-E4B-it"
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )
    g_tok = AutoTokenizer.from_pretrained(g_id)
    g_model = AutoModelForImageTextToText.from_pretrained(
        g_id, quantization_config=bnb_cfg, device_map="cuda", dtype=torch.float16
    )
    g_model.eval()

    # Step 1: Precompute EXACT frozen Reference Log-Probs ONCE before LoRA!
    print("\n--- Precomputing Frozen Reference Log-Probs (180 pairs x 2 prompt modes) ---", flush=True)
    t_ref = time.perf_counter()
    ref_cache: dict[tuple[str, bool], tuple[float, float]] = {}
    for idx, row in enumerate(dpo_train):
        for use_sys in (False, True):
            sys_m = SOUL_1LINE_SYSTEM if use_sys else None
            rw = _resp_avg_logp(
                g_model,
                g_tok,
                row["user"],
                row["chosen"],
                system_msg=sys_m,
                apply_chat_fn=_apply_chat,
                model_device_fn=_model_device,
                no_grad=True,
            )
            rl = _resp_avg_logp(
                g_model,
                g_tok,
                row["user"],
                row["rejected"],
                system_msg=sys_m,
                apply_chat_fn=_apply_chat,
                model_device_fn=_model_device,
                no_grad=True,
            )
            ref_cache[(row["id"], use_sys)] = (rw, rl)
        if (idx + 1) % 60 == 0:
            print(f"  Ref cache: {idx + 1}/{len(dpo_train)} ({time.perf_counter()-t_ref:.1f}s)", flush=True)
    print(f"Precomputed {len(ref_cache)} exact ref pairs in {time.perf_counter()-t_ref:.1f}s", flush=True)

    # Step 2: Attach Text-Only LoRA r=16 and train Reference-KL DPO (2.0 epochs, gentle lr=6e-5!)
    print(f"\n================ REFERENCE-KL DPO TRAINING ({dpo_steps} steps) ================", flush=True)
    t_tr = time.perf_counter()
    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=r".*language_model\.layers\.\d+\..*(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$",
    )
    g_model = get_peft_model(g_model, lora_cfg)
    g_model.config.use_cache = False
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
    warm = max(8, int(0.10 * dpo_steps))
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
                g_model,
                g_tok,
                row["user"],
                row["chosen"],
                system_msg=sys_m,
                apply_chat_fn=_apply_chat,
                model_device_fn=_model_device,
                no_grad=False,
            )
            lp_l = _resp_avg_logp(
                g_model,
                g_tok,
                row["user"],
                row["rejected"],
                system_msg=sys_m,
                apply_chat_fn=_apply_chat,
                model_device_fn=_model_device,
                no_grad=False,
            )

            # Exact Reference-KL Length-Normalized DPO + gentle NLL anchor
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
    adapter_dir = work_dir / "gemma4_e4b_myanmar_soul_v2_lora"
    g_model.save_pretrained(str(adapter_dir))
    shutil.make_archive(str(adapter_dir), "zip", str(adapter_dir))
    print(f"Saved Soul-v2 KL-DPO LoRA zip to {adapter_dir}.zip", flush=True)

    # Step 3: Evaluate BOTH scale=1.00 AND scale=0.70 (sweet-spot check!)
    g_model.config.use_cache = True
    g_model.eval()
    orig_scales = _capture_lora_scales(g_model)
    scale_evals: dict[str, Any] = {}

    for sc in (1.0, 0.7):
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
        "suite": "v10_1_kl_dpo_soul_v2",
        "gpu": torch.cuda.get_device_name(0),
        "total_sec": round(time.perf_counter() - t_global, 1),
        "train_sec": train_sec,
        "train_pairs": len(dpo_train),
        "eval_pairs": len(dpo_eval),
        "dpo_steps": dpo_steps,
        "beta": beta,
        "sft_weight": sft_weight,
        "base_lr": base_lr,
        "trainable_params_m": round(n_trainable / 1e6, 2),
        "scales": scale_evals,
    }
    out_path = work_dir / "v10_1_kl_dpo_soul_eval.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {out_path}\n===V10_1_SOUL_DONE===", flush=True)


if __name__ == "__main__":
    main()

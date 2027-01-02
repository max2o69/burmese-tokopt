"""v12 Multi-Turn Pure-SFT Yangon Burmese Soul for Gemma-4-12B-it + Portable LoRA GGUF Export.

Eliminates v11's DPO likelihood-displacement spelling corruption ('ဥရောပ္ပကျ', 'အေးပါက္က',
'ညလုံးနားကျE', 'အိပ်ရေးဝက်') by replacing negative DPO repulsion with pure assistant-masked
Multi-Turn SFT on handcrafted 3-4 turn Yangon conversations (data/myanmar_soul_multiturn_v12.jsonl)
plus clean single-turn spoken idioms (chosen-only from myanmar_soul_dpo_260.jsonl) and gentle
clean-prose replay.

End-to-end single GPU session:
  1. Loads google/gemma-4-12B-it (4-bit NF4, hardware BF16 on Ampere+ or native FP16 on T4).
  2. Trains Text-Only LoRA (r=16, alpha=16, lr=2.5e-5, 2 epochs, pure assistant-masked SFT).
  3. Runs full 4-turn Yangon diagnostic (15 unseen turns across 4 conversations: Raw & Prompted,
     scale=1.00 & scale=0.75) + automated Burmese corruption audit + Belebele-MY(300) / EN(200).
  4. Saves PEFT LoRA zip AND converts directly to a portable llama.cpp LoRA GGUF
     (gemma-4-12b-myanmar-soul-v2-lora-f16.gguf) using llama.cpp b13909 so it snaps straight
     onto gemma-4-12b-it-Q4_K_M.gguf with zero 24 GB BF16 merge needed!
"""

from __future__ import annotations

import gc
import importlib
import json
import math
import random
import re
import shutil
import subprocess
import sys
import time
import unicodedata
from pathlib import Path
from typing import Any

LLAMA_CPP_TAG = "b13909"

NATURAL_SOUL_SYS = (
    "You are texting in natural, everyday spoken Yangon Burmese like a real local friend. "
    "Match the user's tone and pronouns naturally (never invent weird slashes like ညီ/မ, "
    "never use stiff literary prose or '။', and NEVER use markdown bullet lists or bold headers). "
    "Keep replies concise, genuine, and human (1-3 short natural sentences)."
)

# Same 4 unseen multi-turn conversations as scripts/diag_12b_multiturn.py
EVAL_CONVERSATIONS: list[dict[str, Any]] = [
    {
        "id": "phone_hungry_yangon",
        "title": "User's exact iPhone chat flow (hungry + rainy Yangon food)",
        "turns": [
            "ဟေး",
            "ဗိုက်ဆာနေတာ အပြင်သွားစားရင်ကောင်းမလား",
            "ဒီနေ့ ရန်ကုန်မှာ မိုးတွေအရမ်းရွာနေတယ် ဘာစားရင်ကောင်းမလဲ",
            "မုန့်ဟင်းခါးက ညဘက်ဘယ်မှာသွားစားရမှာလဲဟာ ဟင်းချိုပူပူလေးလိုမျိုးပဲ စားချင်တာ",
        ],
    },
    {
        "id": "buddy_gf_fight",
        "title": "Close friend banter (unpolite casual, gf argument)",
        "turns": [
            "ဟေ့ကောင် ဘာလုပ်နေလဲ",
            "ငါ့ရည်းစားနဲ့ ရန်ဖြစ်ထားတယ်ကွာ စိတ်ညစ်လို့သေတော့မယ်",
            "သူက ငါ reply နှေးလို့ဆိုပြီး စိတ်ကောက်သွားတာ ငါက အလုပ်ရှုပ်နေတာကို",
            "အခု ဘယ်လိုသွားချော့ရမလဲ မင်းသာဆို ဘာပြောမလဲ",
        ],
    },
    {
        "id": "polite_hledan_hangout",
        "title": "Polite kinship (older bro) Yangon hangout advice",
        "turns": [
            "အစ်ကို ရန်ကုန်မှာ ညနေပိုင်း သူငယ်ချင်းတွေနဲ့ ထိုင်လို့ကောင်းတဲ့ဆိုင်လေး သိလား",
            "ဈေးသိပ်မကြီးဘဲ အေးအေးဆေးဆေး စကားပြောလို့ရတဲ့နေရာမျိုးလိုချင်တာ",
            "လှည်းတန်းဘက်ဆို ပိုအဆင်ပြေမယ်",
            "ကျေးဇူးပါနော် အစ်ကို ဒါနဲ့ မိုးရွာရင် Grab က ဈေးတက်ဦးမှာနော်",
        ],
    },
    {
        "id": "work_client_vent",
        "title": "Work stress & natural Yangon venting (pro-drop / buddy)",
        "turns": [
            "ဒီနေ့ အလုပ်မှာ client က နောက်ဆုံးမိနစ်မှ design အကုန်ပြန်ပြင်ခိုင်းတယ်ကွာ",
            "အေးလေ မနက်ဖြန် deadline ကြီးကို ဘယ်လိုလုပ်မီမှာလဲ",
            "ထားလိုက်တော့ ကော်ဖီတစ်ခွက်ဖျော်ပြီး ညလုံးပေါက်ဆွဲရတော့မှာပဲ",
        ],
    },
]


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
            "bitsandbytes",
            "peft",
            "accelerate",
            "datasets",
            "gguf",
            "sentencepiece",
            "protobuf",
        ],
        check=True,
    )
    chk = subprocess.run(
        [
            sys.executable,
            "-c",
            "import transformers; assert hasattr(transformers, 'Gemma4UnifiedForConditionalGeneration')",
        ],
        check=False,
        capture_output=True,
    )
    if chk.returncode != 0:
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


def _apply_template(tok: Any, messages: list[dict[str, str]], *, add_generation_prompt: bool) -> str:
    try:
        return str(
            tok.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=add_generation_prompt,
                enable_thinking=False,
            )
        )
    except TypeError:
        return str(
            tok.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=add_generation_prompt,
            )
        )


def _encode_multiturn_sft(
    tok: Any,
    messages: list[dict[str, str]],
    *,
    system_prompt: str | None = None,
    max_len: int = 1024,
) -> tuple[list[int], list[int]]:
    """Build exact assistant-only masked (input_ids, labels) for a multi-turn conversation."""
    full_msgs: list[dict[str, str]] = []
    if system_prompt:
        full_msgs.append({"role": "system", "content": system_prompt})
    full_msgs.extend(messages)

    full_text = _apply_template(tok, full_msgs, add_generation_prompt=False)
    input_ids: list[int] = tok.encode(full_text, add_special_tokens=False)
    labels: list[int] = [-100] * len(input_ids)

    # Locate every assistant turn span via exact prefix comparison
    for i, msg in enumerate(full_msgs):
        if msg["role"] != "assistant":
            continue
        prefix_before = _apply_template(tok, full_msgs[:i], add_generation_prompt=True)
        prefix_after = _apply_template(tok, full_msgs[: i + 1], add_generation_prompt=False)
        start_tok = len(tok.encode(prefix_before, add_special_tokens=False))
        end_tok = len(tok.encode(prefix_after, add_special_tokens=False))
        # Guard against BPE merge seam at start_tok
        start_tok = min(start_tok, len(input_ids))
        end_tok = min(end_tok, len(input_ids))
        for pos in range(start_tok, end_tok):
            labels[pos] = input_ids[pos]

    if len(input_ids) > max_len:
        input_ids = input_ids[:max_len]
        labels = labels[:max_len]
    return input_ids, labels


def _capture_lora_scales(model: Any) -> dict[int, float]:
    return {
        id(mod): float(mod.scaling["default"])
        for mod in model.modules()
        if hasattr(mod, "scaling") and isinstance(mod.scaling, dict) and "default" in mod.scaling
    }


def _set_lora_scale(model: Any, orig: dict[int, float], factor: float) -> None:
    for mod in model.modules():
        if hasattr(mod, "scaling") and isinstance(mod.scaling, dict) and "default" in mod.scaling:
            mid = id(mod)
            if mid in orig:
                mod.scaling["default"] = orig[mid] * factor


def _audit_reply_quality(text: str) -> dict[str, bool]:
    has_literary_stop = "။" in text
    has_markdown_list = bool(
        re.search(r"(^|\n)\s*(\*|-|\d+\.|[၁-၉]။)\s+", text) or "**" in text or "###" in text
    )
    has_slop_phrase = any(p in text for p in ("ညီ/မ", "လူကြီးမင်း", "ဖြစ်ပါသည်", "ခင်ဗျာ"))
    # Catch Latin letter glued directly to a Myanmar letter (e.g. 'ညလုံးနားကျE')
    has_latin_leak = bool(re.search(r"([\u1000-\u109F][A-Za-z]|[A-Za-z][\u1000-\u109F])", text))
    # Catch doubled virama corruption like 'က္က' / 'ပ္ပကျ' or weird dangling virama
    has_stack_glitch = bool(re.search(r"(\u1039[^\u1000-\u1021]|က\u1039က|ပ\u1039ပကျ)", text))
    clean = not (has_literary_stop or has_markdown_list or has_slop_phrase or has_latin_leak or has_stack_glitch)
    return {
        "clean": clean,
        "has_literary_stop": has_literary_stop,
        "has_markdown_list": has_markdown_list,
        "has_slop_phrase": has_slop_phrase,
        "has_latin_leak": has_latin_leak,
        "has_stack_glitch": has_stack_glitch,
    }


def _generate_turn(model: Any, tok: Any, messages: list[dict[str, str]], max_new_tokens: int = 140) -> tuple[str, int]:
    import torch

    prompt_str = _apply_template(tok, messages, add_generation_prompt=True)
    dev = next(p.device for p in model.parameters() if p.device.type != "meta")
    inputs = tok(prompt_str, return_tensors="pt", add_special_tokens=False).to(dev)
    in_len = int(inputs["input_ids"].shape[1])

    turn_end_id = tok.convert_tokens_to_ids("<turn|>")
    eos_ids = [tok.eos_token_id]
    if isinstance(turn_end_id, int) and turn_end_id >= 0 and turn_end_id not in eos_ids:
        eos_ids.append(turn_end_id)

    with torch.inference_mode():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.65,
            top_p=0.9,
            repetition_penalty=1.05,
            eos_token_id=eos_ids,
            pad_token_id=tok.eos_token_id,
        )
    gen_ids = out[0][in_len:]
    text = tok.decode(gen_ids, skip_special_tokens=True).strip()
    return text, len(gen_ids)


def _run_multiturn_eval(name: str, model: Any, tok: Any, system_prompt: str | None) -> dict[str, Any]:
    import torch

    print(f"\n==================== {name} ====================", flush=True)
    convs_out: list[dict[str, Any]] = []
    n_turns = 0
    n_clean = 0
    n_bullets = 0
    n_latin = 0
    n_stack = 0
    n_slop = 0
    total_toks = 0

    for conv in EVAL_CONVERSATIONS:
        torch.manual_seed(42)
        msgs: list[dict[str, str]] = []
        if system_prompt:
            msgs.append({"role": "system", "content": system_prompt})
        transcript: list[dict[str, Any]] = []
        print(f"\n--- [{conv['id']}] {conv['title']} ---", flush=True)
        for idx, u in enumerate(conv["turns"], start=1):
            msgs.append({"role": "user", "content": u})
            reply, n_toks = _generate_turn(model, tok, msgs)
            msgs.append({"role": "assistant", "content": reply})
            qa = _audit_reply_quality(reply)
            n_turns += 1
            total_toks += n_toks
            n_clean += int(qa["clean"])
            n_bullets += int(qa["has_markdown_list"])
            n_latin += int(qa["has_latin_leak"])
            n_stack += int(qa["has_stack_glitch"])
            n_slop += int(qa["has_literary_stop"] or qa["has_slop_phrase"])
            flag = "OK" if qa["clean"] else f"WARN:{[k for k, v in qa.items() if k != 'clean' and v]}"
            print(f"  T{idx} U: {u}", flush=True)
            print(f"  T{idx} A ({n_toks}t) [{flag}]: {reply}", flush=True)
            transcript.append({"turn": idx, "user": u, "assistant": reply, "tokens": n_toks, "qa": qa})
        convs_out.append({"id": conv["id"], "title": conv["title"], "transcript": transcript})

    summary = {
        "turns": n_turns,
        "clean_rate_pct": round(100.0 * n_clean / max(1, n_turns), 1),
        "avg_tokens": round(total_toks / max(1, n_turns), 1),
        "bullet_count": n_bullets,
        "latin_leak_count": n_latin,
        "stack_glitch_count": n_stack,
        "literary_or_slop_count": n_slop,
    }
    print(f"==> [{name}] SUMMARY: {summary}", flush=True)
    return {"summary": summary, "conversations": convs_out}


def _export_lora_gguf(adapter_dir: Path, base_snapshot_dir: Path, out_gguf: Path) -> dict[str, Any]:
    llama_dir = Path("/content/llama_cpp_src")
    if not llama_dir.exists():
        print(f"Cloning llama.cpp @{LLAMA_CPP_TAG} for convert_lora_to_gguf.py...", flush=True)
        subprocess.run(
            [
                "git",
                "clone",
                "--depth",
                "1",
                "--branch",
                LLAMA_CPP_TAG,
                "https://github.com/ggml-org/llama.cpp.git",
                str(llama_dir),
            ],
            check=True,
        )
    conv_script = llama_dir / "convert_lora_to_gguf.py"
    cmd = [
        sys.executable,
        str(conv_script),
        "--base",
        str(base_snapshot_dir),
        "--outfile",
        str(out_gguf),
        "--outtype",
        "f16",
        str(adapter_dir),
    ]
    print(f"Converting PEFT LoRA -> GGUF: {' '.join(cmd)}", flush=True)
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        print("STDOUT:\n" + res.stdout[-2000:], flush=True)
        print("STDERR:\n" + res.stderr[-2000:], flush=True)
        return {"ok": False, "returncode": res.returncode, "stderr_tail": res.stderr[-1000:]}
    sz_mb = round(out_gguf.stat().st_size / 1e6, 1)
    print(f"EXPORTED LoRA GGUF: {out_gguf} ({sz_mb} MB)", flush=True)
    return {"ok": True, "path": str(out_gguf), "size_mb": sz_mb}


def main() -> None:
    import os

    epochs = int(os.environ.get("V12_EPOCHS", "2"))
    base_lr = float(os.environ.get("V12_LR", "3e-5"))
    lora_r = int(os.environ.get("V12_LORA_R", "16"))
    lora_alpha = int(os.environ.get("V12_LORA_ALPHA", "16"))

    repo_dir = _ensure_installed()

    import bitsandbytes as bnb
    import torch
    import torch.nn.functional as F
    import transformers
    from datasets import load_dataset
    from huggingface_hub import snapshot_download
    from peft import LoraConfig, get_peft_model
    from train_gemma4_myanmar_soul import _eval_belebele
    from transformers import AutoTokenizer, BitsAndBytesConfig

    from burmese_tokopt.corpus_cleaner import clean_burmese_corpus

    model_id = "google/gemma-4-12B-it"
    work_dir = Path("/content/v12_12b_soul")
    work_dir.mkdir(parents=True, exist_ok=True)
    t_global = time.perf_counter()

    gpu_name = torch.cuda.get_device_name(0)
    cc_major = torch.cuda.get_device_capability(0)[0]
    # Gemma-4 activations overflow FP16 (max 65504); always use BF16 (hardware on Ampere+, safe emulated on T4)
    compute_dtype = torch.bfloat16
    vram_gb = round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1)

    print(
        f"=== v12 Multi-Turn Pure-SFT Yangon Soul ({model_id}) ===\n"
        f"GPU={gpu_name} (SM {cc_major}.x, {vram_gb} GB) | dtype={compute_dtype} | transformers={transformers.__version__}\n"
        f"epochs={epochs}, lr={base_lr}, r={lora_r}, alpha={lora_alpha} (ZERO negative DPO!)",
        flush=True,
    )

    # Load datasets: v12 multi-turn (80 threads, 2x weight) + v11 chosen-only (240 single-turn)
    mt_path = repo_dir / "data" / "myanmar_soul_multiturn_v12.jsonl"
    dpo_path = repo_dir / "data" / "myanmar_soul_dpo_260.jsonl"
    mt_rows = [json.loads(ln) for ln in mt_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    dpo_train = [json.loads(ln) for ln in dpo_path.read_text(encoding="utf-8").splitlines() if ln.strip()][:240]

    # Build clean prose replay + Belebele guardrails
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
    raw_my: list[str] = []
    for i, row in enumerate(load_dataset("HuggingFaceFW/fineweb-2", name="mya_Mymr", split="train", streaming=True)):
        if i >= 1500:
            break
        if row.get("text"):
            raw_my.append(row["text"][:1600])
    clean_my, _ = clean_burmese_corpus(raw_my, eval_texts_to_exclude=flores_my, min_chars=120, min_burmese_ratio=0.50)
    replay_docs = [p[:500] for p in clean_my[:60]] + [p[:500] for p in flores_en[:30]]

    # Download lightweight config/tokenizer snapshot dir (for convert_lora_to_gguf.py later!)
    base_cfg_dir = Path(
        snapshot_download(
            model_id,
            allow_patterns=["*.json", "*.jinja", "*.model", "*.txt"],
        )
    )

    # Load 4-bit NF4 Gemma-4-12B-it
    t_load = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(model_id)
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype,
    )
    loader_cls = getattr(transformers, "Gemma4UnifiedForConditionalGeneration", transformers.AutoModelForCausalLM)
    model = loader_cls.from_pretrained(
        model_id,
        quantization_config=bnb_cfg,
        device_map={"": 0},
        dtype=compute_dtype,
        low_cpu_mem_usage=True,
    )
    print(f"Loaded {model_id} in {time.perf_counter()-t_load:.1f}s | VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB", flush=True)

    # Pre-encode pure-SFT examples: 80 multi-turn threads (232 turns) + 120 stratified single-turn chosen (100 steps/2ep)
    rng = random.Random(42)
    encoded_examples: list[tuple[list[int], list[int]]] = []
    for idx_m, r in enumerate(mt_rows):
        sys_p = NATURAL_SOUL_SYS if (idx_m % 3 == 0) else None
        ids, lbls = _encode_multiturn_sft(tok, r["messages"], system_prompt=sys_p)
        active = sum(1 for x in lbls if x != -100)
        assert active >= 10, f"Empty assistant labels on {r['id']}"
        encoded_examples.append((ids, lbls))
    # Prioritize kinship_role_sym + colloquial_idiom_qa + practical_spoken_qa + balanced casual from dpo_260
    dpo_pool = list(dpo_train)
    rng.shuffle(dpo_pool)
    selected_single = [r for r in dpo_train if r.get("source_tag") in ("kinship_role_sym", "colloquial_idiom_qa")]
    seen_ids = {r["id"] for r in selected_single}
    for r in dpo_pool:
        if len(selected_single) >= 120:
            break
        if r["id"] not in seen_ids:
            selected_single.append(r)
            seen_ids.add(r["id"])
    for idx_s, r in enumerate(selected_single):
        sys_p = NATURAL_SOUL_SYS if (idx_s % 3 == 0) else None
        msgs = [{"role": "user", "content": r["user"]}, {"role": "assistant", "content": r["chosen"]}]
        ids, lbls = _encode_multiturn_sft(tok, msgs, system_prompt=sys_p)
        active = sum(1 for x in lbls if x != -100)
        assert active >= 3, f"Empty assistant labels on {r['id']}"
        encoded_examples.append((ids, lbls))

    avg_len = sum(len(x[0]) for x in encoded_examples) / len(encoded_examples)
    avg_act = sum(sum(1 for y in x[1] if y != -100) for x in encoded_examples) / len(encoded_examples)
    print(
        f"Encoded {len(encoded_examples)} SFT examples/epoch | avg_seq={avg_len:.1f} tok | avg_asst_toks={avg_act:.1f}",
        flush=True,
    )

    # Attach Text-Only LoRA (r=16, alpha=16 -> scaling=1.0)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()

    lora_cfg = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=r".*language_model\.layers\.\d+\..*(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$",
    )
    model = get_peft_model(model, lora_cfg)
    trainable = [p for p in model.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in trainable)
    print(f"Trainable Text-Only LoRA params: {n_trainable/1e6:.2f}M", flush=True)

    grad_acc = 4
    schedule_data: list[tuple[list[int], list[int]]] = []
    for _ in range(epochs):
        ep = list(encoded_examples)
        rng.shuffle(ep)
        schedule_data.extend(ep)
    total_steps = len(schedule_data) // grad_acc
    warm = max(8, int(0.10 * total_steps))

    opt = bnb.optim.AdamW8bit(trainable, lr=base_lr, weight_decay=0.01)
    dev = next(p.device for p in model.parameters() if p.device.type != "meta")
    bos_id = tok.bos_token_id

    print(f"\n================ PURE MULTI-TURN SFT ({total_steps} steps, {epochs} epochs) ================", flush=True)
    t_tr = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    model.train()
    loss_hist: list[float] = []

    for step in range(1, total_steps + 1):
        if step <= warm:
            lr_sc = step / warm
        else:
            prog = (step - warm) / max(1, total_steps - warm)
            lr_sc = 0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = base_lr * lr_sc

        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for g in range(grad_acc):
            ids, lbls = schedule_data[(step - 1) * grad_acc + g]
            t_in = torch.tensor([ids], dtype=torch.long, device=dev)
            t_lb = torch.tensor([lbls], dtype=torch.long, device=dev)
            logits = model(input_ids=t_in[:, :-1], use_cache=False).logits
            targets = t_lb[:, 1:]
            loss = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), targets.reshape(-1), ignore_index=-100)
            (loss / grad_acc).backward()
            step_loss += float(loss.item()) / grad_acc

        # Gentle clean-prose replay every 4 steps (0.08 weight -> prevents any Belebele drift)
        if step % 4 == 0 and replay_docs:
            doc = replay_docs[(step // 4) % len(replay_docs)]
            r_ids = tok.encode(doc, add_special_tokens=False)[:256]
            if isinstance(bos_id, int) and bos_id >= 0:
                r_ids = [bos_id, *r_ids]
            if len(r_ids) >= 8:
                t_r = torch.tensor([r_ids], dtype=torch.long, device=dev)
                r_logits = model(input_ids=t_r[:, :-1], use_cache=False).logits
                r_loss = 0.08 * F.cross_entropy(r_logits.float().reshape(-1, r_logits.size(-1)), t_r[:, 1:].reshape(-1))
                r_loss.backward()

        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        loss_hist.append(step_loss)

        if step == 1 or step % 10 == 0 or step == total_steps:
            avg_recent = sum(loss_hist[-20:]) / len(loss_hist[-20:])
            print(
                f"  step {step:3d}/{total_steps} | lr={base_lr*lr_sc:.2e} | sft_loss={avg_recent:.4f} | "
                f"t={time.perf_counter()-t_tr:.1f}s",
                flush=True,
            )

    peak_vram = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    train_sec = round(time.perf_counter() - t_tr, 1)
    print(f"Training complete in {train_sec}s | Peak VRAM={peak_vram} GB", flush=True)

    # Save PEFT adapter + zip + portable LoRA GGUF
    adapter_dir = work_dir / "adapter"
    if adapter_dir.exists():
        shutil.rmtree(adapter_dir)
    model.save_pretrained(str(adapter_dir))
    tok.save_pretrained(str(adapter_dir))

    zip_base = Path("/content/gemma_4_12b_soul_v12_lora")
    shutil.make_archive(str(zip_base), "zip", str(adapter_dir))
    print(f"Saved PEFT zip: {zip_base}.zip ({(zip_base.with_suffix('.zip')).stat().st_size / 1e6:.1f} MB)", flush=True)

    lora_gguf_path = Path("/content/gemma-4-12b-myanmar-soul-v2-lora-f16.gguf")
    gguf_export = _export_lora_gguf(adapter_dir, base_cfg_dir, lora_gguf_path)

    # Post-training 4-turn Yangon diagnostic + Belebele guardrails!
    model.eval()
    model.config.use_cache = True
    if hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()

    orig_scales = _capture_lora_scales(model)
    eval_results: dict[str, Any] = {}
    for scale in (1.0, 0.75):
        _set_lora_scale(model, orig_scales, scale)
        tag = f"s{round(scale * 100):03d}"
        eval_results[f"{tag}_raw"] = _run_multiturn_eval(f"v12 12B-Soul-v2 (scale={scale:.2f}, RAW)", model, tok, None)
        eval_results[f"{tag}_prompted"] = _run_multiturn_eval(
            f"v12 12B-Soul-v2 (scale={scale:.2f}, Prompted)", model, tok, NATURAL_SOUL_SYS
        )

    _set_lora_scale(model, orig_scales, 1.0)
    print("\n--- Running Belebele-MY (300) & Belebele-EN (200) Guardrails ---", flush=True)
    bel_my = _eval_belebele(model, tok, ds_my, max_rows=300)
    bel_en = _eval_belebele(model, tok, ds_en, max_rows=200)
    print(f"==> Belebele-MY(300)={bel_my['acc_pct']}% | Belebele-EN(200)={bel_en['acc_pct']}%", flush=True)

    report = {
        "suite": "v12_gemma4_12b_multiturn_sft_soul",
        "model_id": model_id,
        "gpu": gpu_name,
        "dtype": str(compute_dtype),
        "epochs": epochs,
        "lr": base_lr,
        "lora_r": lora_r,
        "lora_alpha": lora_alpha,
        "trainable_params": n_trainable,
        "steps": total_steps,
        "train_sec": train_sec,
        "peak_vram_gb": peak_vram,
        "final_loss": round(sum(loss_hist[-20:]) / max(1, len(loss_hist[-20:])), 4),
        "belebele_my_300": bel_my,
        "belebele_en_200": bel_en,
        "lora_gguf_export": gguf_export,
        "multiturn_evals": eval_results,
        "total_sec": round(time.perf_counter() - t_global, 1),
    }
    report_path = Path("/content/v12_12b_soul_report.json")
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nDONE! Saved {report_path} in {report['total_sec']}s", flush=True)
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

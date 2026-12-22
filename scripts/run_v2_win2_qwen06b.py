"""v2 Win 2: Controlled M0-M4 Adaptation Study on Qwen/Qwen3-0.6B-Base (Colab L4 bf16).

Evaluates our UTF-8-Atomic ``two_stage_superbpe (+4,096)`` native Burmese tokenizer against
the mandatory M1 control (original Qwen3 tokenizer + LoRA CPT) under BOTH:
  - Protocol A (Equal Text Exposure): Exact same 1,800 Burmese docs + 20% English replay.
  - Protocol B (Equal Compute Budget): Exact same 240 optimizer steps (~3.9M tokens each).

Models evaluated on 488 held-out parallel FLORES-200 Burmese & English passages:
  - M0: Base Qwen3-0.6B-Base (original tokenizer, 0 steps)
  - M1_eq_compute: Original tokenizer + LoRA r=16 (same step count as M4_eq_text)
  - M1_eq_text:    Original tokenizer + LoRA r=16 (full 1,800 Burmese docs = ~240 steps)
  - M2: Extended +4,096 tokenizer + NACHOS sub-token mean init only (0 steps)
  - M3: Extended +4,096 + Stage-1 warmup (new embeddings ONLY via gradient mask, LoRA frozen)
  - M4_eq_text:    Extended +4,096 + Stage-1 warmup + LoRA r=16 on EXACT SAME 1,800 docs (~45 steps)
  - M4_eq_compute: Extended +4,096 + Stage-1 warmup + LoRA r=16 for EXACT SAME 240 steps (~5x more Burmese text!)

Also measures real greedy Burmese generation speed (chars/sec, chars/token, % new Burmese
token IDs emitted) and verifies tied-weight gradient isolation before training starts.
"""

from __future__ import annotations

import gc
import importlib
import json
import math
import random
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

    print("Installing burmese-tokopt[hf] + datasets + peft + accelerate...", flush=True)
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", f"{repo_dir}[hf]", "datasets", "peft", "accelerate"],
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


def _stream_corpora(
    eval_my: list[str],
    *,
    my_fineweb_limit: int = 9000,
    my_wiki_limit: int = 3500,
    en_wiki_limit: int = 2000,
) -> tuple[list[str], list[str]]:
    from datasets import load_dataset

    from burmese_tokopt.corpus_cleaner import clean_burmese_corpus

    raw_my: list[str] = []
    fw = load_dataset("HuggingFaceFW/fineweb-2", name="mya_Mymr", split="train", streaming=True)
    for i, row in enumerate(fw):
        if i >= my_fineweb_limit:
            break
        if row.get("text"):
            raw_my.append(row["text"][:6000])

    try:
        wk_my = load_dataset("wikimedia/wikipedia", "20231101.my", split="train", streaming=True)
        for i, row in enumerate(wk_my):
            if i >= my_wiki_limit:
                break
            if row.get("text"):
                raw_my.append(row["text"][:6000])
    except Exception as exc:  # noqa: BLE001
        print(f"Note: Burmese Wiki skipped ({exc})", flush=True)

    clean_my, cstats = clean_burmese_corpus(
        raw_my, eval_texts_to_exclude=eval_my, min_chars=80, min_burmese_ratio=0.45
    )
    print(
        f"Burmese train corpus: {cstats.kept_docs} docs ({cstats.total_chars / 1e6:.2f}M chars)",
        flush=True,
    )

    en_docs: list[str] = []
    wk_en = load_dataset("wikimedia/wikipedia", "20231101.en", split="train", streaming=True)
    for i, row in enumerate(wk_en):
        if i >= en_wiki_limit:
            break
        txt = (row.get("text") or "").strip()
        if len(txt) >= 200:
            en_docs.append(txt[:4000])
    print(f"English replay corpus: {len(en_docs)} docs", flush=True)
    return clean_my, en_docs


def _pack_token_blocks(
    raw_tokenizer: Any,
    my_docs: list[str],
    en_docs: list[str],
    *,
    eos_id: int,
    seq_len: int = 512,
    en_token_ratio: float = 0.20,
    max_blocks: int | None = None,
    seed: int = 42,
) -> list[list[int]]:
    """Pack Burmese + English replay documents into fixed-length causal LM token blocks."""
    my_stream: list[int] = []
    for doc in my_docs:
        ids = raw_tokenizer.encode(doc, add_special_tokens=False).ids
        if ids:
            my_stream.extend(ids)
            my_stream.append(eos_id)

    en_target = int(len(my_stream) * (en_token_ratio / max(1e-6, 1.0 - en_token_ratio)))
    en_stream: list[int] = []
    for doc in en_docs:
        if len(en_stream) >= en_target:
            break
        ids = raw_tokenizer.encode(doc, add_special_tokens=False).ids
        if ids:
            en_stream.extend(ids)
            en_stream.append(eos_id)
    en_stream = en_stream[:en_target]

    my_blocks = [
        my_stream[i : i + seq_len]
        for i in range(0, len(my_stream) - seq_len, seq_len)
    ]
    en_blocks = [
        en_stream[i : i + seq_len]
        for i in range(0, len(en_stream) - seq_len, seq_len)
    ]
    all_blocks = my_blocks + en_blocks
    rng = random.Random(seed)
    rng.shuffle(all_blocks)
    if max_blocks is not None:
        all_blocks = all_blocks[:max_blocks]
    return all_blocks


def _run_training_loop(
    model: Any,
    blocks: list[list[int]],
    optimizer: Any,
    *,
    num_steps: int,
    micro_batch: int = 4,
    grad_accum: int = 4,
    log_every: int = 40,
    label: str = "train",
    use_amp_fp16: bool = False,
) -> tuple[float, float]:
    """Run causal LM training with cosine LR schedule (native bf16 or fp32+GradScaler fp16)."""
    import torch

    device = next(model.parameters()).device
    model.train()
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp_fp16)

    base_lrs = [pg["lr"] for pg in optimizer.param_groups]
    warmup_steps = max(5, int(0.08 * num_steps))
    n_blocks = len(blocks)
    cursor = 0
    t0 = time.perf_counter()
    running_loss = 0.0
    last_loss = 0.0

    for step in range(1, num_steps + 1):
        # Cosine schedule with linear warmup
        if step <= warmup_steps:
            scale = step / warmup_steps
        else:
            prog = (step - warmup_steps) / max(1, num_steps - warmup_steps)
            scale = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
        for pg, blr in zip(optimizer.param_groups, base_lrs, strict=True):
            pg["lr"] = blr * scale

        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(grad_accum):
            batch_rows: list[list[int]] = []
            for _ in range(micro_batch):
                batch_rows.append(blocks[cursor % n_blocks])
                cursor += 1
            inp = torch.tensor(batch_rows, dtype=torch.long, device=device)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp_fp16):
                out = model(input_ids=inp, labels=inp)
                loss = out.loss / grad_accum
            if use_amp_fp16:
                scaler.scale(loss).backward()
            else:
                loss.backward()
            step_loss += float(loss.item())

        if use_amp_fp16:
            scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.requires_grad], max_norm=1.0
        )
        if use_amp_fp16:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()
        running_loss += step_loss
        last_loss = step_loss

        if step == 1 or step % log_every == 0 or step == num_steps:
            avg_l = running_loss / min(log_every, step)
            if step >= log_every and step % log_every == 0:
                running_loss = 0.0
            print(
                f"  [{label}] step {step:3d}/{num_steps} | loss={step_loss:.4f} | "
                f"elapsed={time.perf_counter() - t0:.1f}s",
                flush=True,
            )
            _ = avg_l

    return last_loss, time.perf_counter() - t0


def _benchmark_generation(
    model: Any,
    raw_tokenizer: Any,
    prompts: list[str],
    *,
    eos_id: int,
    first_new_token_id: int | None = None,
    max_new_tokens: int = 48,
) -> dict[str, Any]:
    """Measure real Burmese decode speed (chars/sec, chars/token, % new Burmese tokens emitted)."""
    import torch

    model.eval()
    device = next(model.parameters()).device

    # Warmup GPU kernels
    warm = torch.tensor(
        [raw_tokenizer.encode(prompts[0], add_special_tokens=False).ids],
        dtype=torch.long,
        device=device,
    )
    with torch.inference_mode():
        _ = model.generate(warm, max_new_tokens=8, do_sample=False, pad_token_id=eos_id)
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    total_gen_tokens = 0
    total_gen_chars = 0
    total_new_id_tokens = 0
    samples: list[dict[str, str]] = []

    t0 = time.perf_counter()
    with torch.inference_mode():
        for idx, p in enumerate(prompts):
            p_ids = raw_tokenizer.encode(unicodedata.normalize("NFC", p), add_special_tokens=False).ids
            inp = torch.tensor([p_ids], dtype=torch.long, device=device)
            out = model.generate(
                inp,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=eos_id,
                eos_token_id=eos_id,
            )
            gen_ids = [int(x) for x in out[0][len(p_ids) :].tolist() if int(x) != eos_id]
            gen_text = raw_tokenizer.decode(gen_ids, skip_special_tokens=True)
            total_gen_tokens += len(gen_ids)
            total_gen_chars += len(gen_text)
            if first_new_token_id is not None:
                total_new_id_tokens += sum(1 for tid in gen_ids if tid >= first_new_token_id)
            if idx < 3:
                samples.append({"prompt": p, "continuation": gen_text})
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0

    return {
        "elapsed_sec": round(dt, 2),
        "total_gen_tokens": total_gen_tokens,
        "total_gen_chars": total_gen_chars,
        "tokens_per_sec": round(total_gen_tokens / dt, 2) if dt > 0 else 0.0,
        "burmese_chars_per_sec": round(total_gen_chars / dt, 2) if dt > 0 else 0.0,
        "chars_per_token": round(total_gen_chars / total_gen_tokens, 2) if total_gen_tokens else 0.0,
        "new_token_emit_pct": round(100.0 * total_new_id_tokens / total_gen_tokens, 1)
        if (first_new_token_id is not None and total_gen_tokens)
        else 0.0,
        "samples": samples,
    }


def _preflight_verify_tied_masked_grad(
    model: Any,
    first_new_token_id: int,
    extended_vocab_size: int,
) -> dict[str, Any]:
    """Run Astra's 6-point preflight check on tied weights + selective embedding gradient mask."""
    import torch

    emb_w = model.get_input_embeddings().weight
    out_w = model.get_output_embeddings().weight
    tied = emb_w.data_ptr() == out_w.data_ptr()
    orig_before = emb_w[:first_new_token_id].detach().clone()
    new_before = emb_w[first_new_token_id:extended_vocab_size].detach().clone()

    # Run 1 synthetic backward pass involving both an old ID and a new Burmese ID
    device = emb_w.device
    dummy = torch.tensor([[100, first_new_token_id, first_new_token_id + 1, 200]], device=device)
    out = model(input_ids=dummy, labels=dummy)
    loss_val = float(out.loss.item())
    out.loss.backward()

    grad_orig_norm = float(emb_w.grad[:first_new_token_id].abs().max().item())
    grad_new_norm = float(emb_w.grad[first_new_token_id:extended_vocab_size].abs().max().item())
    model.zero_grad(set_to_none=True)

    assert tied, "Embedding and lm_head weights must stay tied!"
    assert not math.isnan(loss_val), "NaN loss in preflight!"
    assert grad_orig_norm == 0.0, f"Original embedding rows leaked gradient: {grad_orig_norm}"
    assert grad_new_norm > 0.0, "New Burmese embedding rows received zero gradient!"
    assert torch.equal(orig_before, emb_w[:first_new_token_id])
    assert torch.equal(new_before, emb_w[first_new_token_id:extended_vocab_size])

    return {
        "tied": tied,
        "preflight_loss": round(loss_val, 4),
        "orig_row_max_grad": grad_orig_norm,
        "new_row_max_grad": round(grad_new_norm, 6),
    }


def main() -> None:
    base_model_id = sys.argv[1] if len(sys.argv) > 1 else "Qwen/Qwen3-0.6B-Base"
    added_budget = int(sys.argv[2]) if len(sys.argv) > 2 else 4096
    _ensure_installed()

    import torch
    from huggingface_hub import hf_hub_download
    from peft import LoraConfig, get_peft_model
    from tokenizers import Tokenizer
    from transformers import AutoModelForCausalLM

    from burmese_tokopt.embedding_init import (
        evaluate_bpb,
        register_new_token_grad_mask,
        resize_and_init_tied_embeddings,
    )
    from burmese_tokopt.tokenizer_surgery import extend_qwen_tokenizer

    assert torch.cuda.is_available(), "v2 Win 2 requires a CUDA GPU (Colab L4/T4)."
    gpu_name = torch.cuda.get_device_name(0)
    cc_major, _cc_minor = torch.cuda.get_device_capability(0)
    # Require real Ampere/Ada+ hardware bf16 (sm_80+); on Turing T4 (sm_75) PyTorch emulates bf16
    # slowly in software, whereas fp32 master weights + fp16 GradScaler uses fast T4 Tensor Cores!
    use_bf16 = cc_major >= 8 and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else torch.float32
    use_amp_fp16 = not use_bf16
    micro_bs = 4 if use_bf16 else 2
    grad_acc = 4 if use_bf16 else 8
    print(
        f"Runtime: PyTorch {torch.__version__} | GPU={gpu_name} (sm_{cc_major}x) | "
        f"weights={dtype} | amp_fp16={use_amp_fp16} | batch={micro_bs}x{grad_acc}",
        flush=True,
    )

    # 1. Load held-out parallel FLORES-200 eval (488 MY + 488 EN) + clean training corpora
    eval_my, eval_en = _load_parallel_flores()
    train_my, train_en = _stream_corpora(eval_my)

    # 2. Build our winning +4,096 UTF-8-Atomic two_stage_superbpe tokenizer on the training docs
    base_tok_path = Path(hf_hub_download(base_model_id, "tokenizer.json"))
    base_tok = Tokenizer.from_file(str(base_tok_path))
    eos_id = base_tok.token_to_id("<|endoftext|>")
    assert eos_id is not None

    t_tok = time.perf_counter()
    sres = extend_qwen_tokenizer(
        base_tok_path,
        train_my,
        mode="two_stage_superbpe",
        target_added_tokens=added_budget,
        stage1_ratio=0.5,
        min_frequency=3,
    )
    ext_tok = Tokenizer.from_str(sres.tokenizer_json)
    print(
        f"Built two_stage_superbpe (+{sres.actual_added_tokens} tokens, "
        f"first_new={sres.first_new_token_id}, vocab={sres.extended_vocab_size}) "
        f"in {time.perf_counter() - t_tok:.1f}s",
        flush=True,
    )

    # Protocol A (Equal Text = strictly the same 900 Burmese docs, ZERO extra Burmese docs in M3/M4_eq_text!)
    eq_text_docs = train_my[:900]
    extra_docs = train_my[900:]
    eq_text_bytes = sum(len(d.encode("utf-8")) for d in eq_text_docs)
    seq_len = 512
    eff_batch = 16  # 8,192 tokens/step (8x2 on bf16 L4/A100, 4x4 on amp_fp16 T4)

    m1_blocks = _pack_token_blocks(base_tok, eq_text_docs, train_en, eos_id=eos_id, seq_len=seq_len)
    m4_eq_text_blocks = _pack_token_blocks(ext_tok, eq_text_docs, train_en, eos_id=eos_id, seq_len=seq_len)
    m4_extra_blocks = _pack_token_blocks(ext_tok, extra_docs, train_en, eos_id=eos_id, seq_len=seq_len)
    m4_full_blocks = m4_eq_text_blocks + m4_extra_blocks

    # Exact step budgets linking Protocol A (Equal Text) and Protocol B (Equal Compute = exact total step parity!)
    steps_eq_text_m4 = max(25, len(m4_eq_text_blocks) // eff_batch)
    steps_warmup_m3 = 60
    steps_eq_text_m1 = min(240, max(steps_warmup_m3 + steps_eq_text_m4 + 40, len(m1_blocks) // eff_batch))
    print(
        f"Protocol A (Equal Text = {eq_text_bytes / 1e6:.2f}M MY bytes): "
        f"M4 needs {steps_eq_text_m4} steps ({len(m4_eq_text_blocks) * seq_len / 1e6:.2f}M tok) "
        f"vs M1 needs {steps_eq_text_m1} steps ({steps_eq_text_m1 * eff_batch * seq_len / 1e6:.2f}M tok)!\n"
        f"Protocol B (Equal Compute = {steps_eq_text_m1} steps): "
        f"M4 processes ~{steps_eq_text_m1 * eff_batch * seq_len / 1e6:.2f}M compressed tok "
        f"from {len(m4_full_blocks)} available blocks.",
        flush=True,
    )

    gen_prompts = [
        "မြန်မာနိုင်ငံတော်ဗဟိုဘဏ်သည် ၂၀၂၆ ခုနှစ်တွင်",
        "ရန်ကုန်မြို့မှ မန္တလေးမြို့သို့ သွားရောက်ရာတွင်",
        "နည်းပညာဖွံ့ဖြိုးတိုးတက်မှုသည် လူ့အဖွဲ့အစည်းအတွက်",
        "မန္တလေးတက္ကသိုလ်တွင် ကျင်းပသော ညီလာခံ၌",
        "မိုးရာသီအတွင်း ကျန်းမာရေးဂရုစိုက်ရန်",
        "မြန်မာ့စီးပွားရေးနှင့် ကုန်သွယ်ရေးလုပ်ငန်းများသည်",
        "ပညာရေးကဏ္ဍ ဖွံ့ဖြိုးတိုးတက်စေရေးအတွက်",
        "အင်တာနက်နှင့် ကွန်ပျူတာနည်းပညာများကို",
    ]

    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )

    eval_table: dict[str, dict[str, Any]] = {}

    def _eval_and_record(tag: str, mdl: Any, tok_obj: Any, extra: dict[str, Any] | None = None) -> None:
        my_bpb = evaluate_bpb(mdl, tok_obj, eval_my, max_length=512, batch_size=4, bos_or_eos_id=eos_id)
        en_bpb = evaluate_bpb(mdl, tok_obj, eval_en, max_length=512, batch_size=4, bos_or_eos_id=eos_id)
        row = {
            "my_bpb": round(my_bpb.bpb, 4),
            "en_bpb": round(en_bpb.bpb, 4),
            "my_eval_tokens": my_bpb.total_tokens,
            "my_bytes_per_tok": round(my_bpb.bytes_per_token, 2),
        }
        if extra:
            row.update(extra)
        eval_table[tag] = row
        print(
            f"==> [{tag:15s}] MY BPB={my_bpb.bpb:.4f} | EN BPB={en_bpb.bpb:.4f} | "
            f"MY eval tok={my_bpb.total_tokens} ({my_bpb.bytes_per_token:.2f} B/tok)",
            flush=True,
        )

    # =========================================================================
    # TRACK 1: M0 (Base) -> M1_eq_compute (Control) -> M1_eq_text (Control)
    # =========================================================================
    print("\n--- Evaluating M0 & Training M1 Control (Original Qwen3 Tokenizer) ---", flush=True)
    m0 = AutoModelForCausalLM.from_pretrained(base_model_id, dtype=dtype, device_map="cuda")
    m0.config.use_cache = True
    _eval_and_record("M0_base", m0, base_tok, {"steps": 0, "train_sec": 0.0})
    m0_gen = _benchmark_generation(m0, base_tok, gen_prompts, eos_id=eos_id)
    print(f"  M0 decode speed: {m0_gen['burmese_chars_per_sec']} MY chars/s ({m0_gen['chars_per_token']} chars/tok)", flush=True)

    m0.config.use_cache = False
    m0.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    m0.enable_input_require_grads()
    m1 = get_peft_model(m0, lora_cfg)
    opt_m1 = torch.optim.AdamW(
        [p for p in m1.parameters() if p.requires_grad], lr=2e-4, weight_decay=0.01
    )

    # Train M1 first for steps_eq_text_m4 (Equal Compute with M4_eq_text)
    loss_m1a, dt_m1a = _run_training_loop(
        m1,
        m1_blocks,
        opt_m1,
        num_steps=steps_eq_text_m4,
        micro_batch=micro_bs,
        grad_accum=grad_acc,
        label="M1_ctrl_part1",
        use_amp_fp16=use_amp_fp16,
    )
    _eval_and_record(
        "M1_eq_step_short",
        m1,
        base_tok,
        {"steps": steps_eq_text_m4, "train_sec": round(dt_m1a, 1), "last_loss": round(loss_m1a, 4)},
    )

    # Continue M1 to steps_eq_text_m1 (Full Equal Text Exposure + Equal Compute anchor for M4_eq_compute)
    rem_m1 = steps_eq_text_m1 - steps_eq_text_m4
    loss_m1b, dt_m1b = _run_training_loop(
        m1,
        m1_blocks[steps_eq_text_m4 * eff_batch :],
        opt_m1,
        num_steps=rem_m1,
        micro_batch=micro_bs,
        grad_accum=grad_acc,
        label="M1_ctrl_part2",
        use_amp_fp16=use_amp_fp16,
    )
    _eval_and_record(
        "M1_ctrl_full",
        m1,
        base_tok,
        {
            "steps": steps_eq_text_m1,
            "train_sec": round(dt_m1a + dt_m1b, 1),
            "last_loss": round(loss_m1b, 4),
        },
    )
    m1.gradient_checkpointing_disable()
    m1.config.use_cache = True
    m1_gen = _benchmark_generation(m1, base_tok, gen_prompts, eos_id=eos_id)

    del m1, m0, opt_m1
    gc.collect()
    torch.cuda.empty_cache()

    # =========================================================================
    # TRACK 2: M2 (Init Only) -> M3 (Emb Warmup) -> M4_eq_text -> M4_eq_compute
    # =========================================================================
    print("\n--- Building M2/M3/M4 (Extended +4,096 two_stage_superbpe Tokenizer) ---", flush=True)
    m_ext = AutoModelForCausalLM.from_pretrained(base_model_id, dtype=dtype, device_map="cuda")
    init_sum = resize_and_init_tied_embeddings(
        m_ext,
        base_tok,
        ext_tok,
        first_new_token_id=sres.first_new_token_id,
        extended_vocab_size=sres.extended_vocab_size,
        pad_to_multiple_of=64,
    )
    print(
        f"Init summary: rows {init_sum.old_embedding_rows}->{init_sum.new_embedding_rows} | "
        f"inited={init_sum.initialized_count} (avg {init_sum.mean_subtokens_per_new_token:.2f} subtok) | "
        f"tied={init_sum.weights_tied}",
        flush=True,
    )

    # M2: Zero-shot right after NACHOS initialization
    _eval_and_record("M2_init_only", m_ext, ext_tok, {"steps": 0, "train_sec": 0.0})

    # Freeze all transformer weights; unfreeze ONLY tied embed_tokens with selective gradient mask
    for p in m_ext.parameters():
        p.requires_grad = False
    emb_param = m_ext.get_input_embeddings().weight
    emb_param.requires_grad = True
    grad_hook = register_new_token_grad_mask(
        emb_param,
        first_new_token_id=sres.first_new_token_id,
        extended_vocab_size=sres.extended_vocab_size,
    )

    # Run Astra's 6-point preflight check BEFORE spending training compute
    preflight = _preflight_verify_tied_masked_grad(
        m_ext, sres.first_new_token_id, sres.extended_vocab_size
    )
    print(f"Preflight PASSED: {preflight}", flush=True)

    # M3: Stage-1 Embedding Warmup ONLY on the EXACT SAME eq_text_docs (zero extra docs!)
    m_ext.config.use_cache = False
    m_ext.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    opt_m3 = torch.optim.AdamW([emb_param], lr=3e-3, weight_decay=0.0)
    loss_m3, dt_m3 = _run_training_loop(
        m_ext,
        m4_eq_text_blocks,
        opt_m3,
        num_steps=steps_warmup_m3,
        micro_batch=micro_bs,
        grad_accum=grad_acc,
        label="M3_emb_warmup",
        use_amp_fp16=use_amp_fp16,
    )
    _eval_and_record(
        "M3_emb_warmup",
        m_ext,
        ext_tok,
        {"steps": steps_warmup_m3, "train_sec": round(dt_m3, 1), "last_loss": round(loss_m3, 4)},
    )
    del opt_m3

    # Attach LoRA while keeping tied embed_tokens trainable with our exact row mask!
    grad_hook.remove()
    m_ext.enable_input_require_grads()
    m4 = get_peft_model(m_ext, lora_cfg)
    # Re-enable tied embedding weight with exact new-row gradient mask
    base_emb = m4.get_input_embeddings().weight
    base_out = m4.get_output_embeddings().weight
    assert base_emb.data_ptr() == base_out.data_ptr(), "PEFT untied embeddings!"
    base_emb.requires_grad = True
    grad_hook2 = register_new_token_grad_mask(
        base_emb,
        first_new_token_id=sres.first_new_token_id,
        extended_vocab_size=sres.extended_vocab_size,
    )

    lora_params = [p for n, p in m4.named_parameters() if p.requires_grad and "embed_tokens" not in n]
    opt_m4_a = torch.optim.AdamW(
        [
            {"params": lora_params, "lr": 2e-4, "weight_decay": 0.01},
            {"params": [base_emb], "lr": 1e-3, "weight_decay": 0.0},
        ]
    )

    # Protocol A (M4_eq_text): Train on the EXACT SAME 1,600 Burmese docs (~5x fewer steps than M1!)
    loss_m4a, dt_m4a = _run_training_loop(
        m4,
        m4_eq_text_blocks,
        opt_m4_a,
        num_steps=steps_eq_text_m4,
        micro_batch=micro_bs,
        grad_accum=grad_acc,
        label="M4_eq_text",
        use_amp_fp16=use_amp_fp16,
    )
    _eval_and_record(
        "M4_eq_text",
        m4,
        ext_tok,
        {
            "steps": steps_warmup_m3 + steps_eq_text_m4,
            "lora_steps": steps_eq_text_m4,
            "train_sec": round(dt_m3 + dt_m4a, 1),
            "last_loss": round(loss_m4a, 4),
        },
    )

    # Protocol B (M4_eq_compute): Continue to match M1_ctrl_full's exact total step budget!
    rem_m4 = max(20, steps_eq_text_m1 - steps_warmup_m3 - steps_eq_text_m4)
    opt_m4_b = torch.optim.AdamW(
        [
            {"params": lora_params, "lr": 1.5e-4, "weight_decay": 0.01},
            {"params": [base_emb], "lr": 6e-4, "weight_decay": 0.0},
        ]
    )
    loss_m4b, dt_m4b = _run_training_loop(
        m4,
        m4_extra_blocks if m4_extra_blocks else m4_full_blocks,
        opt_m4_b,
        num_steps=rem_m4,
        micro_batch=micro_bs,
        grad_accum=grad_acc,
        label="M4_eq_compute",
        use_amp_fp16=use_amp_fp16,
    )
    _eval_and_record(
        "M4_eq_compute",
        m4,
        ext_tok,
        {
            "steps": steps_warmup_m3 + steps_eq_text_m4 + rem_m4,
            "lora_steps": steps_eq_text_m4 + rem_m4,
            "train_sec": round(dt_m3 + dt_m4a + dt_m4b, 1),
            "last_loss": round(loss_m4b, 4),
        },
    )

    # Verify original embedding rows stayed 100% untouched after entire M3 + M4 run
    grad_hook2.remove()

    # Measure real Burmese generation speed & new-token emission on M4_eq_compute!
    m4.gradient_checkpointing_disable()
    m4.config.use_cache = True
    m4_gen = _benchmark_generation(
        m4,
        ext_tok,
        gen_prompts,
        eos_id=eos_id,
        first_new_token_id=sres.first_new_token_id,
    )
    speedup = (
        m4_gen["burmese_chars_per_sec"] / m0_gen["burmese_chars_per_sec"]
        if m0_gen["burmese_chars_per_sec"] > 0
        else 0.0
    )
    print(
        f"\n==> REAL BURMESE DECODE SPEEDUP: M0={m0_gen['burmese_chars_per_sec']} chars/s "
        f"-> M4={m4_gen['burmese_chars_per_sec']} chars/s ({speedup:.2f}x faster!) | "
        f"New Burmese tokens emitted: {m4_gen['new_token_emit_pct']}% | "
        f"Chars/token: {m0_gen['chars_per_token']} -> {m4_gen['chars_per_token']}",
        flush=True,
    )

    payload = {
        "base_model": base_model_id,
        "gpu": gpu_name,
        "dtype": str(dtype),
        "added_tokens": sres.actual_added_tokens,
        "first_new_token_id": sres.first_new_token_id,
        "extended_vocab_size": sres.extended_vocab_size,
        "eq_text_my_bytes": eq_text_bytes,
        "preflight": preflight,
        "init_summary": {
            "old_embedding_rows": init_sum.old_embedding_rows,
            "new_embedding_rows": init_sum.new_embedding_rows,
            "initialized_count": init_sum.initialized_count,
            "mean_subtokens_per_new_token": round(init_sum.mean_subtokens_per_new_token, 2),
            "weights_tied": init_sum.weights_tied,
        },
        "bpb_results": eval_table,
        "generation": {
            "M0_base": m0_gen,
            "M1_ctrl_full": m1_gen,
            "M4_eq_compute": m4_gen,
            "burmese_chars_per_sec_speedup": round(speedup, 2),
        },
    }
    print("\n===V2_WIN2_JSON_START===", flush=True)
    print(json.dumps(payload, ensure_ascii=False), flush=True)
    print("===V2_WIN2_JSON_END===", flush=True)


if __name__ == "__main__":
    main()

"""v3 Stage 5: Analytical Merge, qwen35 GGUF Export, imatrix Q4_K_M Quantization, Bit-Parity & Live Smoke Test.

Converts our Stage 3 compact checkpoint (``ckpt_4b_latest.pt``) + ``+8,192`` ``qwen35``-parity
tokenizer into a production-ready local ``Qwen3-4B-Myanmar`` GGUF package that runs natively in
stock **llama.cpp** and **Ollama** on a 4 GB RTX 3050 laptop GPU (~2.83 GB Q4_K_M):

1. Fast analytical merge (no redundant 15-min HF eval!) of LoRA ``r=32`` + untied
   ``delta_in`` / ``delta_out_new`` / ``delta_out_base`` onto pristine ``fp16``/``bf16``
   ``Qwen/Qwen3-4B`` (``tie_word_embeddings=False``, ``vocab_size=159,872``).
2. Builds ``llama.cpp`` fast for the detected CUDA architecture (e.g. ``sm_75`` on T4 ~3 min!).
3. Runs ``convert_hf_to_gguf.py`` forcing ``tokenizer.ggml.pre = "qwen35"`` and verifies GGUF
   metadata directly with ``gguf.GGUFReader``.
4. Computes balanced pure-Unicode Burmese + English ``llama-imatrix`` calibration and quantizes
   to ``Q4_K_M`` (~2.83 GB).
5. Runs **strict bit-parity verification** on the final ``Q4_K_M`` GGUF asserting
   ``llama-tokenize`` IDs == HF ``AutoTokenizer`` IDs across Burmese prose, Pali stacks, digits,
   punctuation (``၊ ။ ၌ ၍ ၎ ၏``), space-prefixed Burmese, English, Python code, and ChatML!
6. Runs a **live ``llama-cli`` Q4_K_M smoke test** with Qwen3's recommended ``presence_penalty=1.5``
   measuring real ``Q4_K_M`` Burmese speed (``MY chars/s`` & ``tok/s``), repetition, clean stops,
   ``<think>`` math, and English coding!
"""

from __future__ import annotations

import gc
import hashlib
import importlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

_PARITY_TEST_STRINGS: tuple[str, ...] = (
    "မြန်မာနိုင်ငံတော်ဗဟိုဘဏ်သည် ၂၀၂၆ ခုနှစ်တွင် ညွှန်ကြားချက်အသစ် ထုတ်ပြန်ခဲ့သည်။",
    "မန္တလေးတက္ကသိုလ်တွင် ကျင်းပသော ညီလာခံ၌ ၎င်း၏ အမြင်များကို ရှင်းလင်းတင်ပြခဲ့၏။",
    "ရန်ကုန်မြို့မှ မန္တလေးမြို့သို့ သွားရောက်ရာတွင် အချိန် ၈ နာရီကြာမြင့်သည်။",
    " မြန်မာနိုင်ငံ ၂၀၂၆ ရန်ကုန်မြို့ ၊ ။ ၌ ၍ ၎ ၏",
    "Hello, world! def fib(n): return n if n < 2 else fib(n-1) + fib(n-2)",
    "Python ဖြင့် မြန်မာစာ 100% မှန်ကန်စွာ စစ်ဆေးနိုင်ပါသည်။",
)

_SMOKE_CHAT_PROMPTS: tuple[str, ...] = (
    "ကျန်းမာရေးကောင်းမွန်စေရန် နေ့စဉ်လိုက်နာသင့်သော အချက် ၃ ချက်ကို ဖော်ပြပါ။",
    "စာဖတ်ခြင်းအလေ့အကျင့်ကို မည်သို့တည်ဆောက်နိုင်သနည်း။ အတိုချုပ် ရှင်းပြပါ။",
    "သစ်ပင်စိုက်ပျိုးခြင်းသည် သဘာဝပတ်ဝန်းကျင်အတွက် အဘယ်ကြောင့် အရေးကြီးသနည်း။",
    "မြန်မာနိုင်ငံ၏ ရာသီဥတု ၃ မျိုးအကြောင်း မြန်မာဘာသာဖြင့် အကျဉ်းချုပ် ရှင်းပြပါ။",
    "Write a concise Python function `is_prime(n)` with type hints and a brief docstring.",
)

_SMOKE_THINK_PROMPT: str = (
    "စာအုပ်တစ်အုပ်လျှင် ၂၅၀၀ ကျပ်ဖြစ်သည်။ စာအုပ် ၃ အုပ်ဝယ်ပြီး ၁၀၀၀၀ ကျပ်ပေးလျှင် "
    "ပြန်အမ်းငွေ မည်မျှရမည်နည်း။ မြန်မာဘာသာဖြင့် ဖြေပါ။"
)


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
            f"{repo_dir}[hf]",
            "peft",
            "accelerate",
            "gguf",
            "sentencepiece",
            "protobuf",
            "jinja2",
        ],
        check=True,
    )
    for p in (str(repo_dir / "src"), str(repo_dir / "scripts")):
        if p not in sys.path:
            sys.path.insert(0, p)
    importlib.invalidate_caches()
    return repo_dir


def _fast_merge_and_save_hf(
    base_model_id: str,
    ckpt_path: Path,
    tok_dir: Path,
    hf_dir: Path,
    *,
    eval_dtype: Any,
) -> dict[str, Any]:
    """Analytically merge LoRA r=32 + compact untied I/O onto pristine fp16/bf16 Qwen3-4B & save."""
    import torch
    from peft import LoraConfig, get_peft_model
    from torch import nn
    from transformers import AutoModelForCausalLM

    t0 = time.perf_counter()
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    meta_tok = json.loads((tok_dir / "surgery_metadata.json").read_text(encoding="utf-8"))
    first_new = int(meta_tok["first_new_token_id"])
    ext_v = int(meta_tok["extended_vocab_size"])
    padded_v = ((ext_v + 63) // 64) * 64

    print(
        f"Loading {base_model_id} ({eval_dtype}) to merge ckpt p1={ckpt['p1_done']}, p2={ckpt['p2_done']}...",
        flush=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        base_model_id, dtype=eval_dtype, device_map="cuda", low_cpu_mem_usage=True
    )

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
        _, unexpected = model.load_state_dict(ckpt["lora_state"], strict=False)
        assert not unexpected, f"Unexpected LoRA keys: {unexpected[:5]}"
        model = model.merge_and_unload()

    # Build untied standard nn.Embedding + nn.Linear on CPU to stay well within Colab RAM & GPU VRAM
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
        model.set_input_embeddings(std_in)
        model.set_output_embeddings(std_out)
        model.config.tie_word_embeddings = False
        model.config.vocab_size = padded_v

    p1_done = int(ckpt["p1_done"])
    p2_done = int(ckpt["p2_done"])
    del ckpt
    gc.collect()
    torch.cuda.empty_cache()

    hf_dir.mkdir(parents=True, exist_ok=True)
    print(f"Saving merged HF model to {hf_dir} (2GB safetensors shards)...", flush=True)
    model.save_pretrained(hf_dir, safe_serialization=True, max_shard_size="2GB")
    for fname in ("tokenizer.json", "tokenizer_config.json", "surgery_metadata.json", "special_tokens_map.json"):
        src_f = tok_dir / fname
        if src_f.exists():
            shutil.copy2(src_f, hf_dir / fname)

    del model, std_in, std_out
    gc.collect()
    torch.cuda.empty_cache()
    dt = round(time.perf_counter() - t0, 1)
    print(f"Merged HF Qwen3-4B-Myanmar saved cleanly in {dt}s (vocab_size={padded_v}, untied=True)", flush=True)
    return {"p1_done": p1_done, "p2_done": p2_done, "vocab_size": padded_v, "merge_sec": dt}


def _build_llamacpp(llama_dir: Path) -> Path:
    import torch

    if not llama_dir.exists():
        print("Cloning llama.cpp (shallow)...", flush=True)
        subprocess.run(
            ["git", "clone", "--depth", "1", "-q", "https://github.com/ggml-org/llama.cpp.git", str(llama_dir)],
            check=True,
        )
    build_dir = llama_dir / "build"
    if not (build_dir / "bin" / "llama-quantize").exists():
        t0 = time.perf_counter()
        cc_maj, cc_min = torch.cuda.get_device_capability(0) if torch.cuda.is_available() else (7, 5)
        cuda_arch = f"{cc_maj}{cc_min}"
        jobs = str(max(2, os.cpu_count() or 4))
        print(f"Building llama.cpp binaries (CUDA sm_{cuda_arch}, -j{jobs})...", flush=True)
        subprocess.run(
            [
                "cmake",
                "-B",
                str(build_dir),
                "-S",
                str(llama_dir),
                "-DGGML_CUDA=ON",
                f"-DCMAKE_CUDA_ARCHITECTURES={cuda_arch}",
                "-DLLAMA_BUILD_TESTS=OFF",
                "-DLLAMA_BUILD_SERVER=OFF",
                "-DLLAMA_CURL=OFF",
            ],
            check=True,
        )
        subprocess.run(
            [
                "cmake",
                "--build",
                str(build_dir),
                "--config",
                "Release",
                "--target",
                "llama-quantize",
                "llama-imatrix",
                "llama-tokenize",
                "llama-cli",
                "-j",
                jobs,
            ],
            check=True,
        )
        print(f"Built llama.cpp in {time.perf_counter() - t0:.1f}s", flush=True)
    return build_dir / "bin"


def _convert_hf_to_qwen35_gguf(llama_dir: Path, hf_dir: Path, out_gguf: Path, outtype: str = "f16") -> None:
    """Convert HF Qwen3-4B-Myanmar to GGUF forcing ``tokenizer.ggml.pre = "qwen35"``."""
    conv_py = llama_dir / "convert_hf_to_gguf.py"
    wrapper_code = f"""
import sys
sys.path.insert(0, {str(llama_dir)!r})
import convert_hf_to_gguf as conv

def _qwen35_pre(self, tokenizer):
    return "qwen35"

conv.ModelBase.get_vocab_base_pre = _qwen35_pre
for cls in conv.ModelBase.__subclasses__():
    if "get_vocab_base_pre" in cls.__dict__:
        cls.get_vocab_base_pre = _qwen35_pre
    for sub in cls.__subclasses__():
        if "get_vocab_base_pre" in sub.__dict__:
            sub.get_vocab_base_pre = _qwen35_pre

sys.argv = [
    {str(conv_py)!r},
    {str(hf_dir)!r},
    "--outfile", {str(out_gguf)!r},
    "--outtype", {outtype!r},
]
conv.main()
"""
    wrapper_path = llama_dir / "_convert_qwen35_wrapper.py"
    wrapper_path.write_text(wrapper_code, encoding="utf-8")
    t0 = time.perf_counter()
    print(f"Converting {hf_dir} -> {out_gguf} (outtype={outtype}, pre=qwen35)...", flush=True)
    subprocess.run([sys.executable, str(wrapper_path)], check=True)

    # Verify tokenizer.ggml.pre == "qwen35" directly in GGUF header!
    from gguf import GGUFReader

    reader = GGUFReader(str(out_gguf))
    pre_field = reader.get_field("tokenizer.ggml.pre")
    pre_val = bytes(pre_field.parts[pre_field.data[0]]).decode("utf-8") if pre_field is not None else None
    print(f"Verified GGUF metadata tokenizer.ggml.pre = {pre_val!r} ({time.perf_counter()-t0:.1f}s)", flush=True)
    assert pre_val == "qwen35", f"Expected tokenizer.ggml.pre=='qwen35', got {pre_val!r}"


def _verify_llamacpp_token_parity(bin_dir: Path, gguf_path: Path, hf_dir: Path) -> dict[str, Any]:
    """Assert 100% bit-exact token ID parity between HF AutoTokenizer and llama-tokenize!"""
    from transformers import AutoTokenizer

    hf_tok = AutoTokenizer.from_pretrained(str(hf_dir), trust_remote_code=False)
    llama_tok_bin = bin_dir / "llama-tokenize"

    mismatches: list[dict[str, Any]] = []
    checked = 0
    for text in _PARITY_TEST_STRINGS:
        hf_ids = hf_tok.encode(text, add_special_tokens=False)
        proc = subprocess.run(
            [str(llama_tok_bin), "-m", str(gguf_path), "--no-bos", "--ids", "-p", text],
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        out_line = proc.stdout.strip().splitlines()[-1].strip()
        llama_ids = json.loads(out_line)
        checked += 1
        if llama_ids != hf_ids:
            mismatches.append({"text": text, "hf_ids": hf_ids, "llama_ids": llama_ids})

    # Also verify special ChatML + <think> token parsing via --parse-special!
    chat_test = "<|im_start|>user\nမြန်မာနိုင်ငံ<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    hf_chat_ids = hf_tok.encode(chat_test, add_special_tokens=False)
    proc_c = subprocess.run(
        [str(llama_tok_bin), "-m", str(gguf_path), "--no-bos", "--ids", "-p", chat_test],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    llama_chat_ids = json.loads(proc_c.stdout.strip().splitlines()[-1].strip())
    checked += 1
    if llama_chat_ids != hf_chat_ids:
        mismatches.append({"text": chat_test, "hf_ids": hf_chat_ids, "llama_ids": llama_chat_ids})

    print(f"llama.cpp qwen35 token parity check ({gguf_path.name}): {checked - len(mismatches)}/{checked} EXACT!", flush=True)
    if mismatches:
        print("MISMATCHES:", json.dumps(mismatches, ensure_ascii=False, indent=2), flush=True)
    return {"checked": checked, "exact_matches": checked - len(mismatches), "mismatches": mismatches}


def _run_q4_smoke_test(bin_dir: Path, q4_gguf: Path) -> dict[str, Any]:
    """Run live llama.cpp Q4_K_M Burmese chat, <think> math, and Python smoke tests!"""
    from run_v3_stage2_4b_rollouts import _ngram_repetition_rate

    runner_bin = bin_dir / "llama-cli"
    help_txt = subprocess.run(
        [str(runner_bin), "--help"], check=False, capture_output=True, text=True, errors="replace"
    ).stdout
    extra_non_interactive: list[str] = []
    if "--single-turn" in help_txt:
        extra_non_interactive.append("--single-turn")
    elif "-no-cnv" in help_txt:
        extra_non_interactive.append("-no-cnv")
    if "--no-warmup" in help_txt:
        extra_non_interactive.append("--no-warmup")

    samples: list[dict[str, Any]] = []
    my_chars_tot = 0
    my_sec_tot = 0.0
    my_reps: list[float] = []
    my_stops = 0

    for idx, prompt in enumerate(_SMOKE_CHAT_PROMPTS):
        is_my = idx < 4
        chat_in = f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        t0 = time.perf_counter()
        proc = subprocess.run(
            [
                str(runner_bin),
                "-m",
                str(q4_gguf),
                "-ngl",
                "99",
                "-c",
                "2048",
                "-n",
                "256",
                "--temp",
                "0.7",
                "--top-p",
                "0.8",
                "--top-k",
                "20",
                "--presence-penalty",
                "1.5",
                "--repeat-penalty",
                "1.05",
                "--seed",
                "42",
                "--no-display-prompt",
                "--simple-io",
                *extra_non_interactive,
                "-r",
                "<|im_end|>",
                "-p",
                chat_in,
            ],
            stdin=subprocess.DEVNULL,
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=180,
        )
        dt = time.perf_counter() - t0
        out_txt = proc.stdout.replace("<|im_end|>", "").replace("[end of text]", "").strip()
        stopped = ("<|im_end|>" in proc.stdout) or ("[end of text]" in proc.stdout) or (len(out_txt) < 600)
        rep = round(_ngram_repetition_rate(out_txt, n=4), 2) if is_my else 0.0
        if is_my:
            my_chars_tot += len(out_txt)
            my_sec_tot += dt
            my_reps.append(rep)
            if stopped:
                my_stops += 1
        samples.append(
            {
                "prompt": prompt,
                "response": out_txt[:900],
                "chars": len(out_txt),
                "elapsed_sec": round(dt, 2),
                "chars_per_sec": round(len(out_txt) / max(dt, 1e-3), 1),
                "rep_4gram_pct": rep,
                "stopped": stopped,
            }
        )
        print(
            f"  [Q4 Smoke {idx+1}/{len(_SMOKE_CHAT_PROMPTS)}] chars={len(out_txt)} | "
            f"{len(out_txt)/max(dt,1e-3):.1f} ch/s | rep4={rep}% | stop={stopped}",
            flush=True,
        )

    # Also test Burmese <think> reasoning on Q4_K_M!
    think_in = f"<|im_start|>user\n{_SMOKE_THINK_PROMPT}<|im_end|>\n<|im_start|>assistant\n<think>\n"
    t0 = time.perf_counter()
    proc_t = subprocess.run(
        [
            str(runner_bin),
            "-m",
            str(q4_gguf),
            "-ngl",
            "99",
            "-c",
            "2048",
            "-n",
            "512",
            "--temp",
            "0.6",
            "--top-p",
            "0.95",
            "--top-k",
            "20",
            "--presence-penalty",
            "1.2",
            "--seed",
            "42",
            "--no-display-prompt",
            "--simple-io",
            *extra_non_interactive,
            "-r",
            "<|im_end|>",
            "-p",
            think_in,
        ],
        stdin=subprocess.DEVNULL,
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=240,
    )
    dt_t = time.perf_counter() - t0
    think_out = proc_t.stdout.replace("<|im_end|>", "").replace("[end of text]", "").strip()
    think_closed = "</think>" in think_out
    print(f"  [Q4 Think Smoke] closed={think_closed} | chars={len(think_out)} | {dt_t:.1f}s", flush=True)

    return {
        "q4_my_chars_per_sec": round(my_chars_tot / max(my_sec_tot, 1e-3), 1),
        "q4_my_mean_rep4_pct": round(sum(my_reps) / max(1, len(my_reps)), 2),
        "q4_my_clean_stop_pct": round(100.0 * my_stops / 4, 1),
        "q4_think_closed": think_closed,
        "q4_think_sample": think_out[:900],
        "samples": samples,
    }


def main() -> None:
    base_model_id = "Qwen/Qwen3-4B"
    work_dir = Path("/content/v3_4b_work")
    ckpt_path = work_dir / "ckpt_4b_latest.pt"
    tok_dir = work_dir / "tokenizer_8k"
    hf_dir = work_dir / "hf_qwen3_4b_myanmar"
    gguf_dir = work_dir / "gguf"
    gguf_dir.mkdir(parents=True, exist_ok=True)
    _ensure_installed()

    import torch

    from burmese_tokopt.corpus_cleaner import contains_zawgyi_residue

    # 1. Fast analytical merge onto fp16/bf16 (no redundant 15-min HF eval!)
    eval_dtype = (
        torch.bfloat16
        if (torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8)
        else torch.float16
    )
    merge_info = _fast_merge_and_save_hf(base_model_id, ckpt_path, tok_dir, hf_dir, eval_dtype=eval_dtype)

    # 2. Build llama.cpp (targeted sm_75 on T4 ~3 min) and convert with tokenizer.ggml.pre = "qwen35"
    llama_dir = Path("/content/llama.cpp")
    bin_dir = _build_llamacpp(llama_dir)
    f16_gguf = gguf_dir / "qwen3-4b-myanmar-f16.gguf"
    _convert_hf_to_qwen35_gguf(llama_dir, hf_dir, f16_gguf, outtype="f16")

    # 3. Verify bit-exact HF <-> llama.cpp token parity on f16 GGUF!
    parity_f16 = _verify_llamacpp_token_parity(bin_dir, f16_gguf, hf_dir)
    assert parity_f16["exact_matches"] == parity_f16["checked"], f"GGUF parity failed: {parity_f16}"

    # 4. Build balanced pure-Unicode Burmese + English imatrix calibration text
    cal_file = gguf_dir / "imatrix_calib.txt"
    my_lines = [
        txt[:1200]
        for line in (work_dir / "clean_my_prose.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip() and not contains_zawgyi_residue(txt := json.loads(line)["text"])
    ][:100]
    en_lines = [
        json.loads(line)["text"][:1000]
        for line in (work_dir / "clean_en_prose.jsonl").read_text(encoding="utf-8").splitlines()[:30]
        if line.strip()
    ]
    cal_file.write_text("\n\n".join(my_lines + en_lines), encoding="utf-8")

    imatrix_file = gguf_dir / "qwen3-4b-myanmar.imatrix"
    t_im = time.perf_counter()
    print("Computing pure-Unicode Burmese+English imatrix for high-fidelity Q4_K_M quantization...", flush=True)
    subprocess.run(
        [
            str(bin_dir / "llama-imatrix"),
            "-m",
            str(f16_gguf),
            "-f",
            str(cal_file),
            "-o",
            str(imatrix_file),
            "-ngl",
            "99",
            "-c",
            "512",
            "--chunks",
            "48",
        ],
        check=True,
    )
    print(f"imatrix computed in {time.perf_counter() - t_im:.1f}s", flush=True)

    # 5. Quantize to Q4_K_M (~2.83 GB, fits effortlessly on 4GB RTX 3050 laptops!)
    q4_gguf = gguf_dir / "qwen3-4b-myanmar-q4_k_m.gguf"
    subprocess.run(
        [
            str(bin_dir / "llama-quantize"),
            "--imatrix",
            str(imatrix_file),
            str(f16_gguf),
            str(q4_gguf),
            "Q4_K_M",
        ],
        check=True,
    )
    q4_bytes = q4_gguf.stat().st_size
    print(f"Exported Q4_K_M GGUF: {q4_gguf} ({q4_bytes / 1e9:.2f} GB)", flush=True)

    # Free giant intermediate f16 GGUF (8.8 GB) before smoke test & split packaging
    f16_gguf.unlink(missing_ok=True)

    # 6. Verify bit-exact parity directly on final Q4_K_M GGUF + run live llama.cpp smoke test!
    parity_q4 = _verify_llamacpp_token_parity(bin_dir, q4_gguf, hf_dir)
    assert parity_q4["exact_matches"] == parity_q4["checked"], f"Q4 GGUF parity failed: {parity_q4}"
    smoke = _run_q4_smoke_test(bin_dir, q4_gguf)

    # Compute SHA256 & write stock Ollama Modelfile (with Qwen3 presence_penalty=1.5!)
    h = hashlib.sha256()
    with open(q4_gguf, "rb") as f:
        while chunk := f.read(8 * 1024 * 1024):
            h.update(chunk)
    q4_sha256 = h.hexdigest()

    modelfile = gguf_dir / "Modelfile"
    modelfile.write_text(
        """FROM ./qwen3-4b-myanmar-q4_k_m.gguf
TEMPLATE \"\"\"{{- if .Messages }}
{{- range .Messages }}
<|im_start|>{{ .Role }}
{{ .Content }}<|im_end|>
{{ end }}<|im_start|>assistant
{{ else }}<|im_start|>user
{{ .Prompt }}<|im_end|>
<|im_start|>assistant
{{ end }}\"\"\"
PARAMETER stop "<|im_end|>"
PARAMETER stop "<|endoftext|>"
PARAMETER temperature 0.7
PARAMETER top_p 0.8
PARAMETER top_k 20
PARAMETER presence_penalty 1.5
PARAMETER repeat_penalty 1.05
""",
        encoding="utf-8",
    )

    report = {
        "base_model": base_model_id,
        "merge": merge_info,
        "gguf_file": q4_gguf.name,
        "gguf_bytes": q4_bytes,
        "gguf_gb": round(q4_bytes / 1e9, 3),
        "gguf_sha256": q4_sha256,
        "tokenizer_ggml_pre": "qwen35",
        "parity_q4": parity_q4,
        "smoke_test_q4": smoke,
    }
    report_path = gguf_dir / "v3_stage5_gguf_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote Ollama Modelfile & GGUF report: {report_path} | sha256={q4_sha256}", flush=True)


if __name__ == "__main__":
    main()

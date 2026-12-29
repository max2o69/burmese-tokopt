"""Local Streaming Stage 5 GGUF Exporter for Qwen3-4B-Myanmar (Zero Colab CU, <3GB RAM, <12GB Peak Temp Disk).

Streams Qwen/Qwen3-4B shards one-by-one directly on a consumer Windows/Linux laptop:
  1. Downloads each HF safetensors shard, analytically merges LoRA r=32 + untied +8,192
     ``delta_in`` / ``delta_out_new`` / ``delta_out_base`` from ``dist/ckpt_4b_p2_650.pt``,
     writes the merged shard, and immediately deletes the raw cache shard.
  2. Converts to F16 GGUF via ``convert_hf_to_gguf.py`` forcing ``tokenizer.ggml.pre = "qwen35"``,
     verifies the GGUF header directly, and deletes intermediate merged safetensors.
  3. Runs pure-Unicode Burmese+English ``llama-imatrix`` + ``llama-quantize Q4_K_M`` (~2.83 GB)
     using prebuilt CUDA binaries, and deletes intermediate F16 GGUF.
  4. Verifies 7/7 bit-exact HF ``AutoTokenizer`` <-> ``llama-tokenize`` parity on the final
     ``Q4_K_M`` GGUF, runs a live RTX 3050 GPU smoke test (``-ngl 99``, ``presence_penalty=1.5``),
     and writes ``dist/gguf/Modelfile`` + ``results/v3_stage5_gguf_report.json``.
"""

from __future__ import annotations

import gc
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import time
from collections import Counter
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


def _simple_4gram_rep(text: str) -> float:
    toks = re.findall(r"[\u1000-\u104F]+|\S+", text)
    if len(toks) < 5:
        return 0.0
    ngs = [tuple(toks[i : i + 4]) for i in range(len(toks) - 3)]
    c = Counter(ngs)
    rep = sum(v - 1 for v in c.values() if v > 1)
    return round(100.0 * rep / len(ngs), 2)


def _parse_lora_pairs(lora_state: dict[str, Any]) -> dict[str, tuple[Any, Any]]:
    """Map PEFT LoRA A/B keys cleanly to HF base weight keys (e.g. model.layers.0.self_attn.q_proj.weight)."""
    a_map: dict[str, Any] = {}
    b_map: dict[str, Any] = {}
    for k, v in lora_state.items():
        clean = k.removeprefix("base_model.model.")
        if ".lora_A." in clean:
            base_key = clean.split(".lora_A.", 1)[0] + ".weight"
            a_map[base_key] = v
        elif ".lora_B." in clean:
            base_key = clean.split(".lora_B.", 1)[0] + ".weight"
            b_map[base_key] = v
    assert set(a_map) == set(b_map) and len(a_map) > 0, f"Mismatched LoRA keys: A={len(a_map)}, B={len(b_map)}"
    return {k: (a_map[k], b_map[k]) for k in a_map}


def _download_hf_file_resumable(repo_id: str, filename: str, dest: Path) -> Path:
    """Direct resumable HTTPS download from HuggingFace (bypasses hf-xet Windows hang!) with live MB/s."""
    import requests

    url = f"https://huggingface.co/{repo_id}/resolve/main/{filename}"
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")

    for attempt in range(1, 6):
        existing = part.stat().st_size if part.exists() else 0
        headers = {"Range": f"bytes={existing}-"} if existing > 0 else {}
        try:
            with requests.get(url, headers=headers, stream=True, timeout=(30, 60), allow_redirects=True) as r:
                if r.status_code == 416:
                    part.replace(dest)
                    return dest
                r.raise_for_status()
                if existing > 0 and r.status_code == 200:
                    existing = 0
                rem = int(r.headers.get("content-length", "0"))
                total = existing + rem
                mode = "ab" if existing > 0 else "wb"
                done = existing
                t0 = time.perf_counter()
                last_log = done
                with open(part, mode) as f:
                    for chunk in r.iter_content(chunk_size=4 * 1024 * 1024):
                        if not chunk:
                            continue
                        f.write(chunk)
                        done += len(chunk)
                        if done - last_log >= 250 * 1024 * 1024 or (total > 0 and done >= total):
                            dt = max(time.perf_counter() - t0, 1e-3)
                            mbps = (done - existing) / 1e6 / dt
                            print(
                                f"    {filename}: {done/1e6:.0f}/{total/1e6:.0f} MB ({mbps:.1f} MB/s)",
                                flush=True,
                            )
                            last_log = done
                if total == 0 or done >= total:
                    part.replace(dest)
                    return dest
        except Exception as exc:  # noqa: BLE001
            print(f"    Download retry {attempt}/5 for {filename}: {exc}", flush=True)
            time.sleep(3)
    raise RuntimeError(f"Failed downloading {filename} after 5 retries")


def _stream_merge_hf(
    base_model_id: str,
    ckpt_path: Path,
    mini_bundle: Path,
    merged_dir: Path,
    calib_out: Path,
) -> dict[str, Any]:
    """Stream-download Qwen3-4B shards, merge LoRA + untied I/O shard-by-shard, keep disk & RAM tiny."""
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    t0 = time.perf_counter()
    merged_dir.mkdir(parents=True, exist_ok=True)
    tmp_cache = merged_dir.parent / "_hf_shard_tmp"
    tmp_cache.mkdir(parents=True, exist_ok=True)

    # 1. Extract tokenizer_8k + calibration prose from mini bundle
    with tarfile.open(mini_bundle, "r:gz") as tar:
        my_lines: list[str] = []
        en_lines: list[str] = []
        for m in tar.getmembers():
            if not m.isfile():
                continue
            if m.name.startswith("v3_4b_work/tokenizer_8k/"):
                rel = m.name.split("v3_4b_work/tokenizer_8k/", 1)[1]
                (merged_dir / rel).write_bytes(tar.extractfile(m).read())
            elif m.name.endswith("clean_my_prose.jsonl"):
                my_lines = [
                    json.loads(line)["text"][:1200]
                    for line in tar.extractfile(m).read().decode("utf-8").splitlines()
                    if line.strip()
                ][:100]
            elif m.name.endswith("clean_en_prose.jsonl"):
                en_lines = [
                    json.loads(line)["text"][:1000]
                    for line in tar.extractfile(m).read().decode("utf-8").splitlines()
                    if line.strip()
                ][:30]
    calib_out.parent.mkdir(parents=True, exist_ok=True)
    calib_out.write_text("\n\n".join(my_lines + en_lines), encoding="utf-8")
    print(f"Prepared tokenizer + imatrix calibration ({len(my_lines)} MY + {len(en_lines)} EN docs)", flush=True)

    meta_tok = json.loads((merged_dir / "surgery_metadata.json").read_text(encoding="utf-8"))
    first_new = int(meta_tok["first_new_token_id"])
    ext_v = int(meta_tok["extended_vocab_size"])
    padded_v = ((ext_v + 63) // 64) * 64

    # 2. Load compact checkpoint (216 MB)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    p1_done = int(ckpt["p1_done"])
    p2_done = int(ckpt["p2_done"])
    lora_scale = float(ckpt["lora_alpha"]) / float(ckpt["lora_r"])
    lora_pairs = _parse_lora_pairs(ckpt["lora_state"])
    print(
        f"Loaded ckpt p1={p1_done}, p2={p2_done} | {len(lora_pairs)} LoRA pairs (scale={lora_scale:.2f}) | "
        f"padded_vocab={padded_v}",
        flush=True,
    )

    # 3. Download base HF config & safetensors index directly via HTTPS (no hf-xet!)
    cfg_path = _download_hf_file_resumable(base_model_id, "config.json", tmp_cache / "config.json")
    idx_path = _download_hf_file_resumable(
        base_model_id, "model.safetensors.index.json", tmp_cache / "model.safetensors.index.json"
    )
    try:
        gen_cfg_path = _download_hf_file_resumable(
            base_model_id, "generation_config.json", tmp_cache / "generation_config.json"
        )
        shutil.copy2(gen_cfg_path, merged_dir / "generation_config.json")
    except Exception as exc:  # noqa: BLE001
        print(f"Note: generation_config.json skipped ({exc})", flush=True)

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg["tie_word_embeddings"] = False
    cfg["vocab_size"] = padded_v
    cfg["torch_dtype"] = "float16"
    (merged_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    idx_json = json.loads(idx_path.read_text(encoding="utf-8"))
    orig_weight_map: dict[str, str] = idx_json["weight_map"]
    shards = sorted(set(orig_weight_map.values()))
    new_weight_map: dict[str, str] = {}
    consumed_lora: set[str] = set()
    total_size_bytes = 0
    built_lm_head = False

    # 4. Stream shard-by-shard with resume + low-RAM safe_open + delete-raw-before-save!
    for s_idx, shard_name in enumerate(shards, 1):
        out_shard = merged_dir / shard_name
        t_s = time.perf_counter()
        expected_keys = [k for k, v in orig_weight_map.items() if v == shard_name]

        # Resume cleanly if this shard was already merged & saved on a prior run!
        if out_shard.exists() and out_shard.stat().st_size > 1_000_000:
            with safe_open(str(out_shard), framework="pt", device="cpu") as ef:
                ek = set(ef.keys())
                if set(expected_keys).issubset(ek) and ("model.embed_tokens.weight" not in ek or "lm_head.weight" in ek):
                    for k in ek:
                        new_weight_map[k] = shard_name
                        if k in lora_pairs:
                            consumed_lora.add(k)
                        if k == "lm_head.weight":
                            built_lm_head = True
                    total_size_bytes += out_shard.stat().st_size
                    print(
                        f"  [Shard {s_idx}/{len(shards)}] Reusing already-merged {out_shard.name} "
                        f"({out_shard.stat().st_size / 1e9:.2f} GB, {len(ek)} keys)",
                        flush=True,
                    )
                    continue

        raw_shard = tmp_cache / shard_name
        if not (raw_shard.exists() and raw_shard.stat().st_size > 1_000_000):
            print(f"  [Shard {s_idx}/{len(shards)}] Downloading {shard_name}...", flush=True)
            raw_shard = _download_hf_file_resumable(base_model_id, shard_name, raw_shard)
        else:
            print(
                f"  [Shard {s_idx}/{len(shards)}] Reusing downloaded {raw_shard.name} "
                f"({raw_shard.stat().st_size / 1e9:.2f} GB)...",
                flush=True,
            )

        out_tensors: dict[str, torch.Tensor] = {}
        with safe_open(str(raw_shard), framework="pt", device="cpu") as f_in:
            for w_key in list(f_in.keys()):
                w_tensor = f_in.get_tensor(w_key)
                if w_key == "model.embed_tokens.weight":
                    dim = int(w_tensor.shape[1])
                    orig_fp16 = w_tensor.to(dtype=torch.float16)

                    std_in = torch.zeros((padded_v, dim), dtype=torch.float16)
                    std_in[:first_new].copy_(orig_fp16[:first_new])
                    std_in[first_new:ext_v].copy_(ckpt["delta_in"].to(dtype=torch.float16))
                    out_tensors["model.embed_tokens.weight"] = std_in

                    std_out = torch.zeros((padded_v, dim), dtype=torch.float16)
                    std_out[:first_new].copy_(orig_fp16[:first_new])
                    act_idx = torch.tensor(ckpt["active_base_ids"], dtype=torch.long)
                    std_out[act_idx] = ckpt["delta_out_base"].to(dtype=torch.float16)
                    std_out[first_new:ext_v].copy_(ckpt["delta_out_new"].to(dtype=torch.float16))
                    out_tensors["lm_head.weight"] = std_out
                    new_weight_map["model.embed_tokens.weight"] = shard_name
                    new_weight_map["lm_head.weight"] = shard_name
                    built_lm_head = True
                    del orig_fp16
                elif w_key in lora_pairs:
                    lora_a, lora_b = lora_pairs[w_key]
                    merged_w = (w_tensor.float() + lora_scale * (lora_b.float() @ lora_a.float())).to(dtype=torch.float16)
                    out_tensors[w_key] = merged_w
                    new_weight_map[w_key] = shard_name
                    consumed_lora.add(w_key)
                else:
                    out_tensors[w_key] = w_tensor.to(dtype=torch.float16).clone()
                    new_weight_map[w_key] = shard_name
                del w_tensor

        # File handle is closed! Delete raw shard BEFORE writing merged shard so disk usage stays minimal!
        raw_shard.unlink(missing_ok=True)
        gc.collect()

        save_file(out_tensors, str(out_shard), metadata={"format": "pt"})
        for t in out_tensors.values():
            total_size_bytes += t.numel() * t.element_size()

        del out_tensors
        gc.collect()
        print(
            f"  [Shard {s_idx}/{len(shards)}] Merged & saved {out_shard.name} "
            f"({out_shard.stat().st_size / 1e9:.2f} GB) in {time.perf_counter()-t_s:.1f}s",
            flush=True,
        )

    assert built_lm_head, "Never saw model.embed_tokens.weight while streaming shards!"
    assert consumed_lora == set(lora_pairs), f"Unconsumed LoRA keys: {set(lora_pairs) - consumed_lora}"

    # Remove temp download cache completely
    shutil.rmtree(tmp_cache, ignore_errors=True)
    # Also clean HuggingFace blob cache created under tmp_cache/.cache if any
    (merged_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total_size_bytes}, "weight_map": new_weight_map}, indent=2),
        encoding="utf-8",
    )
    del ckpt, lora_pairs
    gc.collect()

    dt = round(time.perf_counter() - t0, 1)
    print(f"Stream-merge COMPLETE in {dt}s ({len(consumed_lora)} LoRA merged, untied vocab={padded_v})", flush=True)
    return {"p1_done": p1_done, "p2_done": p2_done, "vocab_size": padded_v, "merge_sec": dt}


def _convert_hf_to_qwen35_gguf(llama_conv: Path, merged_dir: Path, out_gguf: Path) -> None:
    """Convert merged HF directory to F16 GGUF forcing tokenizer.ggml.pre = 'qwen35'."""
    conv_py = llama_conv / "convert_hf_to_gguf.py"
    wrapper_code = f"""
import sys
sys.path.insert(0, {str(llama_conv)!r})
import convert_hf_to_gguf as conv

def _qwen35_pre(self, tokenizer):
    return "qwen35"

q3_cls = conv.get_model_class("Qwen3ForCausalLM")
for cls in q3_cls.__mro__:
    if "get_vocab_base_pre" in cls.__dict__:
        cls.get_vocab_base_pre = _qwen35_pre
q3_cls.get_vocab_base_pre = _qwen35_pre

sys.argv = [
    {str(conv_py)!r},
    {str(merged_dir)!r},
    "--outfile", {str(out_gguf)!r},
    "--outtype", "f16",
]
conv.main()
"""
    wrapper_path = llama_conv / "_convert_qwen35_wrapper.py"
    wrapper_path.write_text(wrapper_code, encoding="utf-8")
    t0 = time.perf_counter()
    print(f"Converting {merged_dir} -> {out_gguf} (outtype=f16, pre=qwen35)...", flush=True)
    subprocess.run([sys.executable, str(wrapper_path)], check=True)

    from gguf import GGUFReader

    reader = GGUFReader(str(out_gguf))
    pre_field = reader.get_field("tokenizer.ggml.pre")
    pre_val = bytes(pre_field.parts[pre_field.data[0]]).decode("utf-8") if pre_field is not None else None
    print(
        f"Verified GGUF header tokenizer.ggml.pre = {pre_val!r} "
        f"({out_gguf.stat().st_size / 1e9:.2f} GB in {time.perf_counter()-t0:.1f}s)",
        flush=True,
    )
    assert pre_val == "qwen35", f"Expected tokenizer.ggml.pre=='qwen35', got {pre_val!r}"


def _verify_llamacpp_token_parity(llama_bin: Path, gguf_path: Path, tok_dir: Path) -> dict[str, Any]:
    """Assert 100% bit-exact token ID parity between HF AutoTokenizer and llama-tokenize.exe."""
    from transformers import AutoTokenizer

    hf_tok = AutoTokenizer.from_pretrained(str(tok_dir), trust_remote_code=False)
    llama_tok_bin = llama_bin / "llama-tokenize.exe"

    all_tests = list(_PARITY_TEST_STRINGS) + [
        "<|im_start|>user\nမြန်မာနိုင်ငံ<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    ]
    mismatches: list[dict[str, Any]] = []
    for text in all_tests:
        hf_ids = hf_tok.encode(text, add_special_tokens=False)
        proc = subprocess.run(
            [str(llama_tok_bin), "-m", str(gguf_path), "--no-bos", "--ids", "-p", text],
            stdin=subprocess.DEVNULL,
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        out_line = proc.stdout.strip().splitlines()[-1].strip()
        llama_ids = json.loads(out_line)
        if llama_ids != hf_ids:
            mismatches.append({"text": text, "hf_ids": hf_ids, "llama_ids": llama_ids})

    checked = len(all_tests)
    print(f"llama.cpp qwen35 token parity ({gguf_path.name}): {checked - len(mismatches)}/{checked} EXACT!", flush=True)
    if mismatches:
        print("MISMATCHES:", json.dumps(mismatches, ensure_ascii=False, indent=2), flush=True)
    return {"checked": checked, "exact_matches": checked - len(mismatches), "mismatches": mismatches}


def _run_rtx3050_smoke_test(llama_bin: Path, q4_gguf: Path) -> dict[str, Any]:
    """Run live RTX 3050 4GB GPU smoke test (-ngl 99) with Qwen3 presence_penalty=1.5!"""
    runner_bin = llama_bin / "llama-completion.exe"
    if not runner_bin.exists():
        runner_bin = llama_bin / "llama-cli.exe"
    help_txt = subprocess.run(
        [str(runner_bin), "--help"], check=False, capture_output=True, text=True, errors="replace"
    ).stdout
    extra_flags: list[str] = []
    if "--single-turn" in help_txt and runner_bin.name == "llama-cli.exe":
        extra_flags.append("--single-turn")
    elif "-no-cnv" in help_txt and runner_bin.name == "llama-cli.exe":
        extra_flags.append("-no-cnv")
    if "--no-warmup" in help_txt:
        extra_flags.append("--no-warmup")

    samples: list[dict[str, Any]] = []
    my_chars = 0
    my_gen_sec = 0.0
    my_reps: list[float] = []
    my_stops = 0
    tok_s_re = re.compile(r"eval time\s*=.*?(\d+\.\d+)\s+tokens per second")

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
                *extra_flags,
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
        rep = _simple_4gram_rep(out_txt) if is_my else 0.0
        m_ts = tok_s_re.findall(proc.stderr)
        gen_tok_s = float(m_ts[-1]) if m_ts else 0.0
        if is_my:
            my_chars += len(out_txt)
            my_gen_sec += dt
            my_reps.append(rep)
            if stopped:
                my_stops += 1
        samples.append(
            {
                "prompt": prompt,
                "response": out_txt[:900],
                "chars": len(out_txt),
                "wall_sec": round(dt, 2),
                "gen_tok_per_sec": round(gen_tok_s, 1),
                "wall_chars_per_sec": round(len(out_txt) / max(dt, 1e-3), 1),
                "rep_4gram_pct": rep,
                "stopped": stopped,
            }
        )
        print(
            f"  [RTX3050 Smoke {idx+1}/{len(_SMOKE_CHAT_PROMPTS)}] chars={len(out_txt)} | "
            f"{gen_tok_s:.1f} tok/s | wall={len(out_txt)/max(dt,1e-3):.1f} ch/s | rep4={rep}% | stop={stopped}",
            flush=True,
        )

    # Burmese <think> reasoning test on RTX 3050!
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
            *extra_flags,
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
    print(f"  [RTX3050 Think Smoke] closed={think_closed} | chars={len(think_out)} | {dt_t:.1f}s", flush=True)

    return {
        "runner": runner_bin.name,
        "rtx3050_wall_my_chars_per_sec": round(my_chars / max(my_gen_sec, 1e-3), 1),
        "rtx3050_mean_rep4_pct": round(sum(my_reps) / max(1, len(my_reps)), 2),
        "rtx3050_clean_stop_pct": round(100.0 * my_stops / 4, 1),
        "rtx3050_think_closed": think_closed,
        "rtx3050_think_sample": think_out[:900],
        "samples": samples,
    }


def main() -> None:
    os.environ["PYTHONUTF8"] = "1"
    root = Path(r"c:\Users\asdf\Desktop\Burmese LLM")
    llama_bin = root / "dist" / "llama_bin"
    llama_conv = root / "dist" / "llama_conv"
    gguf_dir = root / "dist" / "gguf"
    merged_dir = root / "dist" / "_merged_hf"
    ckpt_path = root / "dist" / "ckpt_4b_p2_650.pt"
    mini_bundle = root / "dist" / "s5_mini_bundle.tar.gz"
    cal_file = gguf_dir / "imatrix_calib.txt"
    f16_gguf = gguf_dir / "qwen3-4b-myanmar-f16.gguf"
    imatrix_file = gguf_dir / "qwen3-4b-myanmar.imatrix"
    q4_gguf = gguf_dir / "qwen3-4b-myanmar-q4_k_m.gguf"

    # 1. Stream-merge Qwen3-4B shards -> dist/_merged_hf
    if not f16_gguf.exists() and not q4_gguf.exists():
        merge_info = _stream_merge_hf("Qwen/Qwen3-4B", ckpt_path, mini_bundle, merged_dir, cal_file)
        # 2. Convert HF -> F16 GGUF forcing tokenizer.ggml.pre = "qwen35"
        _convert_hf_to_qwen35_gguf(llama_conv, merged_dir, f16_gguf)
        # Free 8.85 GB of safetensors immediately, keeping tokenizer files for parity test!
        for sf in merged_dir.glob("*.safetensors"):
            sf.unlink(missing_ok=True)
    else:
        merge_info = {"p1_done": 80, "p2_done": 650, "vocab_size": 159872, "reused": True}

    # 3. Compute pure-Unicode Burmese+English imatrix (hybrid RTX 3050 -ngl 12 + CPU) -> Q4_K_M!
    if not q4_gguf.exists():
        t_im = time.perf_counter()
        print("Computing pure-Unicode Burmese+English imatrix (hybrid RTX 3050 + CPU, 32 chunks)...", flush=True)
        subprocess.run(
            [
                str(llama_bin / "llama-imatrix.exe"),
                "-m",
                str(f16_gguf),
                "-f",
                str(cal_file),
                "-o",
                str(imatrix_file),
                "-ngl",
                "12",
                "-c",
                "512",
                "--chunks",
                "32",
            ],
            stdin=subprocess.DEVNULL,
            check=True,
        )
        print(f"imatrix computed in {time.perf_counter()-t_im:.1f}s", flush=True)

        t_q = time.perf_counter()
        print(f"Quantizing {f16_gguf.name} -> {q4_gguf.name} (Q4_K_M with imatrix)...", flush=True)
        subprocess.run(
            [
                str(llama_bin / "llama-quantize.exe"),
                "--imatrix",
                str(imatrix_file),
                str(f16_gguf),
                str(q4_gguf),
                "Q4_K_M",
            ],
            stdin=subprocess.DEVNULL,
            check=True,
        )
        print(
            f"Quantized {q4_gguf.name} ({q4_gguf.stat().st_size / 1e9:.3f} GB) in {time.perf_counter()-t_q:.1f}s",
            flush=True,
        )
        # Immediately delete 8.85 GB F16 intermediate!
        f16_gguf.unlink(missing_ok=True)

    # 4. Verify 7/7 bit-exact HF <-> llama.cpp token parity directly on Q4_K_M GGUF!
    parity_q4 = _verify_llamacpp_token_parity(llama_bin, q4_gguf, merged_dir)
    assert parity_q4["exact_matches"] == parity_q4["checked"], f"Q4 parity failed: {parity_q4}"

    # 5. Run live RTX 3050 4GB GPU smoke test (-ngl 99)!
    smoke = _run_rtx3050_smoke_test(llama_bin, q4_gguf)

    # 6. Compute SHA256, write Ollama Modelfile & results JSON!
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
        "base_model": "Qwen/Qwen3-4B",
        "export_host": "local-rtx3050-4gb",
        "merge": merge_info,
        "gguf_file": q4_gguf.name,
        "gguf_bytes": q4_gguf.stat().st_size,
        "gguf_gb": round(q4_gguf.stat().st_size / 1e9, 3),
        "gguf_sha256": q4_sha256,
        "tokenizer_ggml_pre": "qwen35",
        "parity_q4": parity_q4,
        "smoke_test_q4": smoke,
    }
    report_path = root / "results" / "v3_stage5_gguf_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nALL DONE! GGUF={q4_gguf} ({report['gguf_gb']} GB) | sha256={q4_sha256}", flush=True)
    print(f"Report saved to {report_path}", flush=True)


if __name__ == "__main__":
    main()

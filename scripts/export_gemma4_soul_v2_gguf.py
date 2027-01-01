"""v10.2 Offline GGUF Exporter for Gemma-4-E4B-Myanmar-Soul-v2 (Exact BF16 Merge -> Q4_K_M + Smoke Test).

Merges the verified v10.1 Reference-KL DPO LoRA adapter (``gemma4_e4b_myanmar_soul_v2_lora.zip``,
258 text-only matrices, r=16, alpha=32) directly into pristine BF16 ``google/gemma-4-E4B-it``
weights using streaming 4-shard safetensors output (<5 GB peak RAM!), converts to GGUF via latest
``llama.cpp``, quantizes to ``Q4_K_M`` (~5 GB — runs offline on iPhone PocketPal AI, Ollama,
LM Studio, and 4-6 GB laptops!), and runs a live 6-prompt Yangon Burmese ``llama-cli`` smoke test.

Usage (on Colab CPU / High-RAM CPU / GPU):
  python scripts/export_gemma4_soul_v2_gguf.py [lora_zip] [scale=1.0] [quant=Q4_K_M]
"""

from __future__ import annotations

import gc
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

LLAMA_CPP_RELEASE_TAG = "b13886"
LLAMA_CPP_LINUX_URL = (
    f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_CPP_RELEASE_TAG}/"
    f"llama-{LLAMA_CPP_RELEASE_TAG}-bin-ubuntu-x64.tar.gz"
)

_SMOKE_PROMPTS: list[tuple[str, str]] = [
    ("prodrop_today", "ဒီနေ့ အပြင်ဘယ်သွားဖြစ်လဲ"),
    ("prodrop_sleepy", "အိပ်ချင်နေပြီလား"),
    ("casual_noodles", "ညသန်းခေါင်ကြီး ခေါက်ဆွဲပြုတ်စားချင်နေတာ နင်သာဆိုစားမလား"),
    ("buddy_grab", "မိုးနည်းနည်းရွာတာနဲ့ Grab ဈေးက နှစ်ဆတက်သွားပြီကွာ"),
    ("factual_bagan", "ပုဂံမြို့က မြန်မာနိုင်ငံရဲ့ ဘယ်တိုင်းဒေသကြီးထဲမှာရှိတာလဲ တိုတိုပြောပြပါ"),
    ("factual_math", "ကော်ဖီတစ်ခွက် ၃၅၀၀ ကျပ်ဆို ၄ ခွက်ဝယ်ရင် စုစုပေါင်း ဘယ်လောက်ကျမလဲ"),
]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(8 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def _ensure_deps() -> Path:
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-q",
            "-U",
            "huggingface_hub",
            "safetensors",
            "transformers>=5.5.0",
            "gguf",
            "sentencepiece",
            "protobuf",
            "jinja2",
            "mistral-common",
        ],
        check=True,
    )
    llama_dir = Path("/content/llama.cpp")
    if not llama_dir.exists():
        print(f"Cloning llama.cpp ({LLAMA_CPP_RELEASE_TAG}) for exact binary/converter parity...", flush=True)
        subprocess.run(
            [
                "git",
                "clone",
                "--branch",
                LLAMA_CPP_RELEASE_TAG,
                "--depth",
                "1",
                "-q",
                "https://github.com/ggml-org/llama.cpp.git",
                str(llama_dir),
            ],
            check=True,
        )
    return llama_dir


def _setup_llama_binaries(llama_dir: Path, bin_root: Path) -> tuple[Path, dict[str, str]]:
    """Fetch prebuilt llama.cpp Ubuntu x64 binaries (25 MB, ~2s) with automatic CPU cmake fallback."""
    bin_root.mkdir(parents=True, exist_ok=True)
    tgz = bin_root / f"llama-{LLAMA_CPP_RELEASE_TAG}-bin-ubuntu-x64.tar.gz"
    if not tgz.exists():
        print(f"Downloading prebuilt llama.cpp {LLAMA_CPP_RELEASE_TAG} ({LLAMA_CPP_LINUX_URL})...", flush=True)
        urllib.request.urlretrieve(LLAMA_CPP_LINUX_URL, tgz)
    extract_dir = bin_root / "prebuilt"
    if not extract_dir.exists():
        extract_dir.mkdir(parents=True, exist_ok=True)
        with tarfile.open(tgz, "r:gz") as tar:
            tar.extractall(path=extract_dir)

    # Locate llama-quantize inside extracted tree
    found = list(extract_dir.rglob("llama-quantize"))
    if found:
        bdir = found[0].parent
        env = dict(os.environ)
        env["LD_LIBRARY_PATH"] = f"{bdir}:{env.get('LD_LIBRARY_PATH', '')}"
        chk = subprocess.run([str(bdir / "llama-quantize"), "--help"], check=False, env=env, capture_output=True, text=True)
        if chk.returncode == 0 or "usage:" in (chk.stdout + chk.stderr).lower():
            print(f"Verified prebuilt llama.cpp binaries at {bdir}!", flush=True)
            return bdir, env
        print(f"Prebuilt binary check failed (rc={chk.returncode}), falling back to CPU cmake build...", flush=True)

    # Bulletproof CPU-only cmake fallback (~90s on 8 cores)
    build_dir = llama_dir / "build"
    jobs = str(max(2, os.cpu_count() or 4))
    subprocess.run(
        [
            "cmake",
            "-B",
            str(build_dir),
            "-S",
            str(llama_dir),
            "-DGGML_CUDA=OFF",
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
            "llama-completion",
            "llama-cli",
            "-j",
            jobs,
        ],
        check=True,
    )
    bdir = build_dir / "bin"
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = f"{bdir}:{env.get('LD_LIBRARY_PATH', '')}"
    return bdir, env


def _load_lora_pairs(lora_zip: Path, user_scale: float) -> tuple[dict[str, tuple[Any, Any]], float, Path]:
    from safetensors.torch import load_file

    extract_dir = lora_zip.parent / "_lora_unpacked"
    if extract_dir.exists():
        shutil.rmtree(extract_dir)
    extract_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(lora_zip, "r") as zf:
        zf.extractall(extract_dir)

    cfg = json.loads((extract_dir / "adapter_config.json").read_text(encoding="utf-8"))
    r = float(cfg["r"])
    alpha = float(cfg["lora_alpha"])
    eff_scale = (alpha / r) * user_scale

    st = load_file(str(extract_dir / "adapter_model.safetensors"), device="cpu")
    a_map: dict[str, Any] = {}
    b_map: dict[str, Any] = {}
    for k, v in st.items():
        clean = k.removeprefix("base_model.model.")
        if ".lora_A." in clean:
            base_k = clean.split(".lora_A.", 1)[0] + ".weight"
            a_map[base_k] = v
        elif ".lora_B." in clean:
            base_k = clean.split(".lora_B.", 1)[0] + ".weight"
            b_map[base_k] = v
    assert set(a_map) == set(b_map) and len(a_map) > 0, f"Bad LoRA keys: A={len(a_map)}, B={len(b_map)}"
    pairs = {k: (a_map[k], b_map[k]) for k in sorted(a_map)}
    print(f"Loaded {len(pairs)} LoRA pairs (r={int(r)}, alpha={int(alpha)}, eff_scale={eff_scale:.3f})", flush=True)
    return pairs, eff_scale, extract_dir


def _stream_merge_gemma4_bf16(
    base_id: str,
    lora_pairs: dict[str, tuple[Any, Any]],
    eff_scale: float,
    merged_dir: Path,
    raw_dir: Path,
) -> dict[str, Any]:
    """Stream-merge LoRA into BF16 Gemma-4-E4B-it, writing ~4 GB shards (<5 GB peak RAM!)."""
    import torch
    from huggingface_hub import snapshot_download
    from safetensors import safe_open
    from safetensors.torch import save_file

    t0 = time.perf_counter()
    print(f"Downloading {base_id} (16 GB) into {raw_dir}...", flush=True)
    snapshot_download(
        repo_id=base_id,
        local_dir=str(raw_dir),
        allow_patterns=["*.safetensors", "*.json", "*.jinja", "*.model"],
    )
    print(f"Downloaded {base_id} in {time.perf_counter() - t0:.1f}s", flush=True)

    merged_dir.mkdir(parents=True, exist_ok=True)
    for f in raw_dir.iterdir():
        if f.is_file() and not f.name.endswith(".safetensors") and f.name != "model.safetensors.index.json":
            shutil.copy2(f, merged_dir / f.name)

    src_sf = raw_dir / "model.safetensors"
    assert src_sf.exists(), f"Expected single shard {src_sf}"

    max_shard_bytes = 3_900_000_000  # ~3.9 GB per output shard -> peak RAM < 5 GB!
    buf: dict[str, torch.Tensor] = {}
    buf_bytes = 0
    shard_tensors_list: list[dict[str, str]] = []
    shard_idx = 0
    consumed: set[str] = set()
    max_delta = 0.0
    mean_delta_sum = 0.0
    total_size = 0

    def _flush_shard() -> None:
        nonlocal buf, buf_bytes, shard_idx, total_size
        if not buf:
            return
        shard_idx += 1
        tmp_name = f"model-{shard_idx:05d}-of-NNNNN.safetensors"
        save_file(buf, str(merged_dir / tmp_name), metadata={"format": "pt"})
        shard_tensors_list.append({k: tmp_name for k in buf})
        total_size += buf_bytes
        print(f"  Wrote merged shard {shard_idx} ({buf_bytes / 1e9:.2f} GB, {len(buf)} tensors)", flush=True)
        buf.clear()
        buf_bytes = 0
        gc.collect()

    with safe_open(str(src_sf), framework="pt", device="cpu") as f_in:
        all_keys = list(f_in.keys())
        print(f"Streaming {len(all_keys)} tensors from {src_sf.name} and merging {len(lora_pairs)} LoRA layers...", flush=True)
        for key in all_keys:
            w = f_in.get_tensor(key)
            if key in lora_pairs:
                lora_a, lora_b = lora_pairs[key]
                delta = eff_scale * (lora_b.float() @ lora_a.float())
                d_max = float(delta.abs().max().item())
                d_mean = float(delta.abs().mean().item())
                max_delta = max(max_delta, d_max)
                mean_delta_sum += d_mean
                w_out = (w.float() + delta).to(dtype=w.dtype)
                del delta, w
                consumed.add(key)
            else:
                w_out = w.clone()
                del w

            t_bytes = w_out.numel() * w_out.element_size()
            if buf and (buf_bytes + t_bytes > max_shard_bytes):
                _flush_shard()
            buf[key] = w_out
            buf_bytes += t_bytes
    _flush_shard()

    assert consumed == set(lora_pairs), f"Missing LoRA keys: {sorted(set(lora_pairs) - consumed)[:5]}"

    # Rename temporary shard filenames to exact HF convention model-00001-of-0000N.safetensors
    weight_map: dict[str, str] = {}
    for i, smap in enumerate(shard_tensors_list, 1):
        old_name = f"model-{i:05d}-of-NNNNN.safetensors"
        new_name = f"model-{i:05d}-of-{shard_idx:05d}.safetensors"
        (merged_dir / old_name).replace(merged_dir / new_name)
        for k in smap:
            weight_map[k] = new_name

    (merged_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total_size}, "weight_map": weight_map}, indent=2),
        encoding="utf-8",
    )

    # Free the 16 GB raw download immediately!
    shutil.rmtree(raw_dir, ignore_errors=True)
    gc.collect()
    dt = round(time.perf_counter() - t0, 1)
    print(
        f"Exact BF16 merge COMPLETE in {dt}s ({len(consumed)}/{len(lora_pairs)} layers, "
        f"mean_abs_delta={mean_delta_sum/len(consumed):.5f}, max_abs_delta={max_delta:.5f})",
        flush=True,
    )
    return {
        "merged_layers": len(consumed),
        "num_shards": shard_idx,
        "mean_abs_delta": round(mean_delta_sum / len(consumed), 6),
        "max_abs_delta": round(max_delta, 6),
        "merge_sec": dt,
    }


def _run_one_smoke(
    bin_dir: Path,
    env: dict[str, str],
    gguf_path: Path,
    user_msg: str,
    chat_prompt: str,
    threads: str,
) -> tuple[bool, str, float, str]:
    """Run a single prompt via llama-cli (--jinja --single-turn) with detailed stderr capture."""
    cli = bin_dir / "llama-cli"
    help_txt = subprocess.run([str(cli), "--help"], check=False, env=env, capture_output=True, text=True, errors="replace").stdout

    cmd = [
        str(cli),
        "-m",
        str(gguf_path),
        "-t",
        threads,
        "-c",
        "1024",
        "-n",
        "96",
        "--temp",
        "0.0",
        "--no-display-prompt",
        "--simple-io",
        "--jinja",
        "--chat-template-kwargs",
        '{"enable_thinking": false}',
        "-p",
        user_msg,
    ]
    if "--single-turn" in help_txt:
        cmd.insert(3, "--single-turn")
    if "--no-warmup" in help_txt:
        cmd.insert(3, "--no-warmup")

    t0 = time.perf_counter()
    cp = subprocess.run(
        cmd,
        check=False,
        env=env,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=240,
    )
    dt = round(time.perf_counter() - t0, 2)
    if cp.returncode == 0:
        reply = cp.stdout.replace("<turn|>", "").replace("<end_of_turn>", "").replace("[end of text]", "").strip()
        if "<channel|>" in reply:
            reply = reply.split("<channel|>", 1)[-1].strip()
        if "<thought|>" in reply:
            reply = reply.split("<thought|>", 1)[-1].strip()
        return True, reply, dt, ""

    err_tail = (cp.stderr or cp.stdout or "")[-1200:]
    print(f"  [llama-cli rc={cp.returncode}] stderr:\n{err_tail}", flush=True)

    # Fallback: try llama-completion with explicit pre-formatted chat_prompt
    comp = bin_dir / "llama-completion"
    if comp.exists():
        p_txt = chat_prompt.removeprefix("<bos>")
        cmd2 = [
            str(comp),
            "-m",
            str(gguf_path),
            "-t",
            threads,
            "-c",
            "1024",
            "-n",
            "96",
            "--temp",
            "0.0",
            "--no-display-prompt",
            "--simple-io",
            "-r",
            "<turn|>",
            "-p",
            p_txt,
        ]
        t1 = time.perf_counter()
        cp2 = subprocess.run(
            cmd2,
            check=False,
            env=env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=240,
        )
        dt2 = round(time.perf_counter() - t1, 2)
        if cp2.returncode == 0:
            reply2 = cp2.stdout.replace("<turn|>", "").replace("[end of text]", "").strip()
            return True, reply2, dt2, ""
        err_tail2 = (cp2.stderr or cp2.stdout or "")[-1200:]
        print(f"  [llama-completion rc={cp2.returncode}] stderr:\n{err_tail2}", flush=True)
        return False, "", dt2, err_tail2
    return False, "", dt, err_tail


def _smoke_test_gguf(
    bin_dir: Path,
    env: dict[str, str],
    q4_gguf: Path,
    merged_dir: Path,
) -> tuple[bool, list[dict[str, Any]]]:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(merged_dir))
    threads = str(max(2, os.cpu_count() or 4))
    results: list[dict[str, Any]] = []
    print(f"\n--- Live GGUF Smoke Test ({q4_gguf.name}, {threads} threads) ---", flush=True)
    for key, user_msg in _SMOKE_PROMPTS:
        chat_prompt = tok.apply_chat_template(
            [{"role": "user", "content": user_msg}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        ok, reply, dt, err = _run_one_smoke(bin_dir, env, q4_gguf, user_msg, chat_prompt, threads)
        if not ok:
            return False, [{"key": key, "prompt": user_msg, "error": err}]
        results.append({"key": key, "prompt": user_msg, "reply": reply, "elapsed_sec": dt})
        print(f"  [{key}] ({dt}s) -> {reply}", flush=True)
    return True, results


def _split_for_parallel_download(gguf_path: Path, parts_dir: Path, chunk_mb: int = 600) -> dict[str, Any]:
    parts_dir.mkdir(parents=True, exist_ok=True)
    chunk_bytes = chunk_mb * 1024 * 1024
    parts: list[dict[str, Any]] = []
    idx = 0
    with open(gguf_path, "rb") as src:
        while True:
            data = src.read(chunk_bytes)
            if not data:
                break
            pname = f"part_{idx:03d}.bin"
            pfile = parts_dir / pname
            pfile.write_bytes(data)
            parts.append(
                {
                    "name": pname,
                    "bytes": len(data),
                    "sha256": hashlib.sha256(data).hexdigest(),
                }
            )
            idx += 1
    manifest = {
        "filename": gguf_path.name,
        "total_bytes": gguf_path.stat().st_size,
        "total_sha256": _sha256_file(gguf_path),
        "parts": parts,
    }
    (parts_dir / "parts_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Split {gguf_path.name} into {len(parts)} chunks (~{chunk_mb} MB each) in {parts_dir}", flush=True)
    return manifest


def main() -> None:
    work_dir = Path("/content/v10_2_gguf")
    work_dir.mkdir(parents=True, exist_ok=True)
    lora_zip = Path(sys.argv[1]) if len(sys.argv) > 1 else (work_dir / "gemma4_e4b_myanmar_soul_v2_lora.zip")
    user_scale = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
    quant = sys.argv[3] if len(sys.argv) > 3 else "Q4_K_M"
    base_id = "google/gemma-4-E4B-it"
    t_global = time.perf_counter()

    print(f"=== v10.2 Gemma-4-E4B-Myanmar-Soul-v2 GGUF Export (scale={user_scale}, quant={quant}) ===", flush=True)
    assert lora_zip.exists(), f"Missing LoRA zip: {lora_zip}"

    llama_dir = _ensure_deps()
    bin_dir, llama_env = _setup_llama_binaries(llama_dir, work_dir / "llama_bin")
    lora_pairs, eff_scale, lora_unpacked = _load_lora_pairs(lora_zip, user_scale)

    merged_dir = work_dir / "merged_hf"
    raw_dir = work_dir / "raw_base"
    merge_info = _stream_merge_gemma4_bf16(base_id, lora_pairs, eff_scale, merged_dir, raw_dir)
    del lora_pairs
    gc.collect()

    # Convert merged HF -> BF16 GGUF (text + PLE; vision/audio cleanly skipped by default!)
    bf16_gguf = work_dir / "gemma-4-e4b-myanmar-soul-v2-bf16.gguf"
    t_conv = time.perf_counter()
    print(f"Converting {merged_dir} -> {bf16_gguf.name} (bf16)...", flush=True)
    subprocess.run(
        [
            sys.executable,
            str(llama_dir / "convert_hf_to_gguf.py"),
            str(merged_dir),
            "--outfile",
            str(bf16_gguf),
            "--outtype",
            "bf16",
            "--model-name",
            "Gemma-4-E4B-Myanmar-Soul-v2",
        ],
        check=True,
    )
    conv_sec = round(time.perf_counter() - t_conv, 1)
    print(f"Converted BF16 GGUF ({bf16_gguf.stat().st_size / 1e9:.2f} GB) in {conv_sec}s", flush=True)

    # Bonus: export tiny ~70 MB standalone LoRA GGUF BEFORE deleting merged_hf safetensors!
    lora_gguf = work_dir / "gemma-4-e4b-myanmar-soul-v2-lora-f16.gguf"
    lora_gguf_ok = False
    conv_lora = llama_dir / "convert_lora_to_gguf.py"
    if conv_lora.exists():
        cp_l = subprocess.run(
            [
                sys.executable,
                str(conv_lora),
                "--base",
                str(merged_dir),
                "--outfile",
                str(lora_gguf),
                "--outtype",
                "f16",
                str(lora_unpacked),
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        if cp_l.returncode == 0 and lora_gguf.exists():
            lora_gguf_ok = True
            print(f"Bonus LoRA GGUF exported: {lora_gguf.name} ({lora_gguf.stat().st_size / 1e6:.1f} MB)", flush=True)
        else:
            print(f"Note: bonus convert_lora_to_gguf skipped ({cp_l.stderr[-220:].strip()})", flush=True)

    # Free merged safetensors (~16 GB) immediately while keeping tokenizer/config files for smoke test!
    for sf in merged_dir.glob("*.safetensors"):
        sf.unlink(missing_ok=True)

    # Quantize BF16 -> Q4_K_M (~5.3 GB); keep bf16_gguf until live smoke test passes, with Q4_0 fallback if PLE Q6_K fails!
    q_slug = quant.lower()
    q4_gguf = work_dir / f"gemma-4-e4b-myanmar-soul-v2-{q_slug}.gguf"
    threads = str(max(2, os.cpu_count() or 4))
    t_q = time.perf_counter()
    print(f"Quantizing {bf16_gguf.name} -> {q4_gguf.name} ({quant}, {threads} threads)...", flush=True)
    subprocess.run(
        [str(bin_dir / "llama-quantize"), str(bf16_gguf), str(q4_gguf), quant, threads],
        env=llama_env,
        check=True,
    )
    quant_sec = round(time.perf_counter() - t_q, 1)
    q4_bytes = q4_gguf.stat().st_size
    print(f"Quantized {q4_gguf.name} ({q4_bytes / 1e9:.3f} GB) in {quant_sec}s!", flush=True)

    # Live smoke test directly on the final quantized GGUF!
    smoke_ok, smoke = _smoke_test_gguf(bin_dir, llama_env, q4_gguf, merged_dir)
    if not smoke_ok and quant.upper() != "Q4_0":
        print("\nWARNING: Q4_K_M smoke test failed on CPU — retrying with official Q4_0 quant...", flush=True)
        q4_gguf.unlink(missing_ok=True)
        quant = "Q4_0"
        q4_gguf = work_dir / "gemma-4-e4b-myanmar-soul-v2-q4_0.gguf"
        t_q2 = time.perf_counter()
        subprocess.run(
            [str(bin_dir / "llama-quantize"), str(bf16_gguf), str(q4_gguf), "Q4_0", threads],
            env=llama_env,
            check=True,
        )
        quant_sec = round(time.perf_counter() - t_q2, 1)
        q4_bytes = q4_gguf.stat().st_size
        print(f"Quantized fallback {q4_gguf.name} ({q4_bytes / 1e9:.3f} GB) in {quant_sec}s!", flush=True)
        smoke_ok, smoke = _smoke_test_gguf(bin_dir, llama_env, q4_gguf, merged_dir)

    assert smoke_ok, f"GGUF smoke test failed even after fallback: {smoke}"

    # Free 15 GB BF16 GGUF now that live smoke test PASSED!
    bf16_gguf.unlink(missing_ok=True)

    # Read GGUF metadata header to verify architecture & chat template
    from gguf import GGUFReader

    reader = GGUFReader(str(q4_gguf))
    arch_f = reader.get_field("general.architecture")
    arch = bytes(arch_f.parts[arch_f.data[0]]).decode("utf-8") if arch_f is not None else "unknown"
    has_tpl = reader.get_field("tokenizer.chat_template") is not None
    print(f"GGUF Header Verified: general.architecture={arch!r}, has_chat_template={has_tpl}", flush=True)

    # Split for fast 4-way parallel download (80 MB chunks stay well under proxy timeouts!)
    manifest = _split_for_parallel_download(q4_gguf, work_dir / "parts", chunk_mb=80)

    report = {
        "suite": "v10_2_gemma4_soul_v2_gguf",
        "base_model": base_id,
        "lora_scale": user_scale,
        "quant": quant,
        "llama_cpp_release": LLAMA_CPP_RELEASE_TAG,
        "gguf_file": q4_gguf.name,
        "gguf_bytes": q4_bytes,
        "gguf_gb": round(q4_bytes / 1e9, 3),
        "gguf_sha256": manifest["total_sha256"],
        "gguf_arch": arch,
        "has_chat_template": has_tpl,
        "bonus_lora_gguf": lora_gguf.name if lora_gguf_ok else None,
        "bonus_lora_mb": round(lora_gguf.stat().st_size / 1e6, 1) if lora_gguf_ok else None,
        "merge": merge_info,
        "convert_sec": conv_sec,
        "quant_sec": quant_sec,
        "total_sec": round(time.perf_counter() - t_global, 1),
        "smoke_test_q4": smoke,
    }
    report_path = work_dir / "v10_2_soul_v2_gguf_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {report_path}\n===V10_2_GGUF_DONE===", flush=True)


if __name__ == "__main__":
    main()

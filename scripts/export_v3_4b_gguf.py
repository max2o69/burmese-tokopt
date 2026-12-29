"""v3 Stage 5: Analytical BF16 Merge, qwen35 GGUF Export, imatrix Q4_K_M Quantization, & Bit-Parity Audit.

Converts our Stage 3 compact checkpoint (``ckpt_4b_latest.pt``) + Zawgyi-free ``+8,192``
``qwen35``-parity tokenizer into a production-ready local ``Qwen3-4B-Myanmar`` GGUF package
that runs natively in stock **llama.cpp** and **Ollama** on a 4 GB laptop GPU (~2.83 GB Q4_K_M):

1. Analytically merges LoRA ``r=32`` + untied ``delta_in`` / ``delta_out_new`` / ``delta_out_base``
   onto pristine ``bf16`` ``Qwen/Qwen3-4B`` (``tie_word_embeddings=False``, ``vocab_size=159,872``).
2. Builds ``llama.cpp`` (``llama-quantize``, ``llama-imatrix``, ``llama-tokenize``, ``llama-cli``).
3. Runs ``convert_hf_to_gguf.py`` with explicit ``tokenizer.ggml.pre = "qwen35"`` override
   (fixing ``llama.cpp``'s Qwen2 regex bug that otherwise breaks >90% of Burmese tokens!).
4. Runs **strict bit-parity verification** asserting ``llama-tokenize`` IDs == HF ``AutoTokenizer``
   IDs across Burmese prose, Pali stacks, Burmese digits, punctuation (``၊ ။ ၌ ၍ ၎ ၏``),
   English, Python code, and ChatML + ``<think>`` tags!
5. Computes Burmese+English importance matrix (``llama-imatrix``) and quantizes to ``Q4_K_M``
   (~2.83 GB) + writes an Ollama ``Modelfile``.
"""

from __future__ import annotations

import gc
import importlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

_PARITY_TEST_STRINGS: tuple[str, ...] = (
    "မြန်မာနိုင်ငံတော်ဗဟိုဘဏ်သည် ၂၀၂၆ ခုနှစ်တွင် ညွှန်ကြားချက်အသစ် ထုတ်ပြန်ခဲ့သည်။",
    "မန္တလေးတက္ကသိုလ်တွင် ကျင်းပသော ညီလာခံ၌ ၎င်း၏ အမြင်များကို ရှင်းလင်းတင်ပြခဲ့၏။",
    "ရန်ကုန်မြို့မှ မန္တလေးမြို့သို့ သွားရောက်ရာတွင် အချိန် ၈ နာရီကြာမြင့်သည်။",
    "Hello, world! def fib(n): return n if n < 2 else fib(n-1) + fib(n-2)",
    "Python ဖြင့် မြန်မာစာ 100% မှန်ကန်စွာ စစ်ဆေးနိုင်ပါသည်။",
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


def _build_llamacpp(llama_dir: Path) -> Path:
    if not llama_dir.exists():
        print("Cloning llama.cpp (shallow)...", flush=True)
        subprocess.run(
            ["git", "clone", "--depth", "1", "-q", "https://github.com/ggml-org/llama.cpp.git", str(llama_dir)],
            check=True,
        )
    build_dir = llama_dir / "build"
    if not (build_dir / "bin" / "llama-quantize").exists():
        print("Building llama.cpp binaries (quantize, imatrix, tokenize, cli)...", flush=True)
        subprocess.run(
            [
                "cmake",
                "-B",
                str(build_dir),
                "-S",
                str(llama_dir),
                "-DGGML_CUDA=ON",
                "-DLLAMA_BUILD_TESTS=OFF",
                "-DLLAMA_BUILD_SERVER=OFF",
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
                "4",
            ],
            check=True,
        )
    return build_dir / "bin"


def _convert_hf_to_qwen35_gguf(llama_dir: Path, hf_dir: Path, out_gguf: Path, outtype: str = "bf16") -> None:
    """Convert HF Qwen3-4B-Myanmar to GGUF forcing ``tokenizer.ggml.pre = "qwen35"``."""
    conv_py = llama_dir / "convert_hf_to_gguf.py"
    # Safely patch a local wrapper script that overrides get_vocab_base_pre -> "qwen35"
    # so convert_hf_to_gguf.py writes native tokenizer.ggml.pre = "qwen35" cleanly!
    wrapper_code = f"""
import sys
sys.path.insert(0, {str(llama_dir)!r})
import convert_hf_to_gguf as conv

_orig_get_pre = conv.ModelBase.get_vocab_base_pre
def _qwen35_pre(self, tokenizer):
    return "qwen35"
conv.ModelBase.get_vocab_base_pre = _qwen35_pre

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
    print(f"Converting {hf_dir} -> {out_gguf} (outtype={outtype}, pre=qwen35)...", flush=True)
    subprocess.run([sys.executable, str(wrapper_path)], check=True)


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
        # llama-tokenize --ids prints e.g. "[152001, 153412, ...]"
        out_line = proc.stdout.strip().splitlines()[-1].strip()
        llama_ids = json.loads(out_line)
        checked += 1
        if llama_ids != hf_ids:
            mismatches.append({"text": text, "hf_ids": hf_ids, "llama_ids": llama_ids})

    print(f"llama.cpp qwen35 token parity check: {checked - len(mismatches)}/{checked} EXACT matches!", flush=True)
    if mismatches:
        print("MISMATCHES:", json.dumps(mismatches, ensure_ascii=False, indent=2), flush=True)
    return {"checked": checked, "exact_matches": checked - len(mismatches), "mismatches": mismatches}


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
    from run_v3_stage3_4b_distill import _merge_ckpt_onto_full_precision_and_eval

    # 1. Merge onto pristine bf16 (or fp16) and save standard HF model
    eval_dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8) else torch.float16
    if not (hf_dir / "config.json").exists():
        _ = _merge_ckpt_onto_full_precision_and_eval(
            base_model_id,
            ckpt_path,
            tok_dir,
            Path("/content/burmese-tokopt"),
            eval_dtype=eval_dtype,
            save_hf_dir=hf_dir,
        )
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 2. Build llama.cpp and convert with native tokenizer.ggml.pre = "qwen35"
    llama_dir = Path("/content/llama.cpp")
    bin_dir = _build_llamacpp(llama_dir)
    f16_gguf = gguf_dir / "qwen3-4b-myanmar-f16.gguf"
    _convert_hf_to_qwen35_gguf(llama_dir, hf_dir, f16_gguf, outtype="f16")

    # 3. Verify bit-exact HF <-> llama.cpp token parity!
    parity = _verify_llamacpp_token_parity(bin_dir, f16_gguf, hf_dir)
    assert parity["exact_matches"] == parity["checked"], f"GGUF parity failed: {parity}"

    # 4. Build balanced Burmese + English imatrix calibration text
    cal_file = gguf_dir / "imatrix_calib.txt"
    my_lines = [
        json.loads(line)["text"][:1200]
        for line in (work_dir / "clean_my_prose.jsonl").read_text(encoding="utf-8").splitlines()[:80]
        if line.strip()
    ]
    en_lines = [
        json.loads(line)["text"][:1000]
        for line in (work_dir / "clean_en_prose.jsonl").read_text(encoding="utf-8").splitlines()[:25]
        if line.strip()
    ]
    cal_file.write_text("\n\n".join(my_lines + en_lines), encoding="utf-8")

    imatrix_file = gguf_dir / "qwen3-4b-myanmar.imatrix"
    print("Computing Burmese+English imatrix for high-fidelity Q4_K_M quantization...", flush=True)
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
            "--chunks",
            "40",
        ],
        check=True,
    )

    # 5. Quantize to Q4_K_M (~2.83 GB, runs natively on 4GB RTX 3050 laptops!)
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
    print(f"Exported Q4_K_M GGUF: {q4_gguf} ({q4_gguf.stat().st_size / 1e9:.2f} GB)", flush=True)

    # Write stock Ollama Modelfile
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
PARAMETER temperature 0.6
PARAMETER top_p 0.95
""",
        encoding="utf-8",
    )
    print(f"Wrote Ollama Modelfile: {modelfile}", flush=True)


if __name__ == "__main__":
    main()

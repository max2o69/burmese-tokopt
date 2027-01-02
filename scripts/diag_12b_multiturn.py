"""Honest 4-turn Yangon Burmese diagnostic for Gemma-4-12B-it (Vanilla vs v11 Soul LoRA).

Tests real multi-turn conversational Burmese (including the user's exact phone chat flow)
with ``enable_thinking=False`` so we can inspect verbatim replies for:
  - Hallucinated/gibberish Burmese compounds (e.g., E4B's 'မွေ့ယာဆန်ဆန်', 'ခက်ရင်းကိတ်')
  - Multi-turn collapse back into markdown bullet-point AI slop
  - Literal English-to-Burmese translationese & fake slashes ('ညီ/မ')
  - Genuine conversational continuity, Yangon idioms, and pronoun/register matching
"""

from __future__ import annotations

import gc
import json
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from typing import Any

CONVERSATIONS: list[dict[str, Any]] = [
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

NATURAL_SOUL_SYS = (
    "You are texting in natural, everyday spoken Yangon Burmese like a real local friend. "
    "Match the user's tone and pronouns naturally (never invent weird slashes like ညီ/မ, "
    "never use stiff literary prose or '။', and NEVER use markdown bullet lists or bold headers). "
    "Keep replies concise, genuine, and human (1-3 short natural sentences)."
)


def _ensure_deps() -> None:
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-q",
            "-U",
            "bitsandbytes",
            "peft",
            "accelerate",
        ],
        check=True,
    )
    chk = subprocess.run(
        [sys.executable, "-c", "import transformers; assert hasattr(transformers, 'Gemma4UnifiedForConditionalGeneration')"],
        check=False,
        capture_output=True,
    )
    if chk.returncode != 0:
        print("Installing latest transformers from git for Gemma4UnifiedForConditionalGeneration...", flush=True)
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", "-U", "git+https://github.com/huggingface/transformers.git"],
            check=True,
        )


def _model_device(model: Any) -> Any:
    import torch

    for p in model.parameters():
        if p.device.type != "meta":
            return p.device
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _generate_turn(model: Any, tok: Any, messages: list[dict[str, str]], max_new_tokens: int = 160) -> tuple[str, int]:
    import torch

    try:
        prompt_str = tok.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        prompt_str = tok.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

    dev = _model_device(model)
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


def _run_arm(name: str, model: Any, tok: Any, system_prompt: str | None) -> list[dict[str, Any]]:
    import torch

    print(f"\n==================== {name} ====================", flush=True)
    results: list[dict[str, Any]] = []
    for conv in CONVERSATIONS:
        torch.manual_seed(42)
        msgs: list[dict[str, str]] = []
        if system_prompt:
            msgs.append({"role": "system", "content": system_prompt})
        transcript: list[dict[str, Any]] = []
        print(f"\n--- [{conv['id']}] {conv['title']} ---", flush=True)
        for idx, user_msg in enumerate(conv["turns"], start=1):
            msgs.append({"role": "user", "content": user_msg})
            reply, n_toks = _generate_turn(model, tok, msgs)
            msgs.append({"role": "assistant", "content": reply})
            transcript.append({"turn": idx, "user": user_msg, "assistant": reply, "tokens": n_toks})
            print(f"  T{idx} U: {user_msg}", flush=True)
            print(f"  T{idx} A ({n_toks}t): {reply}", flush=True)
        results.append({"id": conv["id"], "title": conv["title"], "transcript": transcript})
    return results


def _set_lora_scale(model: Any, factor: float) -> dict[int, float]:
    orig: dict[int, float] = {}
    for mod in model.modules():
        if hasattr(mod, "scaling") and isinstance(mod.scaling, dict) and "default" in mod.scaling:
            orig[id(mod)] = float(mod.scaling["default"])
            mod.scaling["default"] = orig[id(mod)] * factor
    return orig


def main() -> None:
    t0 = time.time()
    _ensure_deps()

    import torch
    import transformers
    from peft import PeftModel
    from transformers import AutoTokenizer, BitsAndBytesConfig

    model_id = "google/gemma-4-12B-it"
    lora_zip = Path("/content/gemma_4_12b_it_myanmar_soul_lora.zip")
    part_files = sorted(Path("/content").glob("lora12b.part*"))
    if part_files and not lora_zip.exists():
        with lora_zip.open("wb") as out_f:
            for p in part_files:
                out_f.write(p.read_bytes())
                p.unlink()
        print(f"Reassembled {lora_zip.name}: {lora_zip.stat().st_size / 1e6:.1f} MB", flush=True)

    compute_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"

    print(f"Loading {model_id} in 4-bit NF4 + {compute_dtype} on {gpu_name}...", flush=True)
    tok = AutoTokenizer.from_pretrained(model_id)
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_use_double_quant=True,
    )
    model_cls = getattr(transformers, "Gemma4UnifiedForConditionalGeneration", transformers.AutoModelForCausalLM)
    model = model_cls.from_pretrained(
        model_id,
        quantization_config=bnb_cfg,
        device_map={"": 0},
        low_cpu_mem_usage=True,
        torch_dtype=compute_dtype,
    )
    model.eval()
    print(f"Loaded in {time.time() - t0:.1f}s | VRAM={torch.cuda.memory_allocated() / 1e9:.2f} GB", flush=True)

    report: dict[str, Any] = {"model_id": model_id, "arms": {}}
    report["arms"]["vanilla_raw"] = _run_arm("Vanilla 12B-it (RAW, thinking=OFF)", model, tok, None)
    report["arms"]["vanilla_prompted"] = _run_arm("Vanilla 12B-it (Natural-Yangon System Prompt)", model, tok, NATURAL_SOUL_SYS)

    if lora_zip.exists():
        lora_dir = Path("/content/v11_12b_lora")
        if lora_dir.exists():
            import shutil

            shutil.rmtree(lora_dir)
        with zipfile.ZipFile(lora_zip, "r") as zf:
            zf.extractall(lora_dir)
        # Handle nested folder if zip wraps adapter inside a subdirectory
        adapter_root = lora_dir
        if not (adapter_root / "adapter_config.json").exists():
            found = list(lora_dir.rglob("adapter_config.json"))
            if found:
                adapter_root = found[0].parent
        print(f"\nLoading v11 12B LoRA from {adapter_root}...", flush=True)
        model = PeftModel.from_pretrained(model, str(adapter_root))
        model.eval()
        _set_lora_scale(model, 0.75)
        report["arms"]["v11_soul_s075_raw"] = _run_arm("v11 12B-Soul (scale=0.75, RAW)", model, tok, None)
        report["arms"]["v11_soul_s075_prompted"] = _run_arm("v11 12B-Soul (scale=0.75, Prompted)", model, tok, NATURAL_SOUL_SYS)

    out_path = Path("/content/diag_12b_multiturn_report.json")
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSAVED {out_path} in {time.time() - t0:.1f}s", flush=True)
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

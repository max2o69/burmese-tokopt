---
language:
  - my
  - en
license: mit
tags:
  - burmese
  - myanmar
  - gemma4
  - lora
  - orpo
  - spoken-burmese
  - burmese-soul
base_model: google/gemma-4-E4B-it
---

# `gemma-4-e4b-myanmar-soul-lora` (`v2` Reference-KL DPO + `v1` ORPO)

**Natural Spoken Yangon Burmese ("Soul") Text-Only LoRA Adapter (`r=16`, `34.88M` params) for Apache-2.0 `google/gemma-4-E4B-it`.**

- **`v2` (`gemma4_e4b_myanmar_soul_v2_lora`, RECOMMENDED):** Trained in `7.6 min` (`90` steps = `2.0` epochs) with **Exact Precomputed Reference-KL Length-Normalized DPO** (`beta=2.0`, `sft_w=0.15`, `lr=6e-5`) on `180` semantic-safe Yangon pairs (`Myanmar-Soul-DPO-200`, adding practical Q&A + hard semantic-slip negatives). Eliminates `v1`'s untethered ORPO hallucinations (`0` hallucinations on 16 unseen prompts), pushes Raw Clean Soul Pass to **`92.9%`** (**`100.0%`** with 1-line prompt), slashes output tokens **`-82.2%` (`151.2 → 26.9`)**, and raises **`Belebele-MY` to `77.67%` (`+1.00pp` over Vanilla!)**.
- **`v1` (`gemma4_e4b_myanmar_soul_lora`):** Trained in `8.8 min` (`100` steps) with untethered single-stage ORPO — stronger raw `BLiMP-Spoken-120` shift (`71.67%`), but higher semantic drift on edge prompts (`sft=0.44` overfit).

## Verified Results (`results/v10_burmese_soul_eval.json` & `results/v10_1_kl_dpo_soul_eval.json`)

| Metric | `Qwen3-4B` | Vanilla `Gemma-4-E4B-it` | `v10` ORPO (`v1`) | **`v10.1` KL-DPO (`v2`, s=1.0)** | **`v10.1` KL-DPO (`v2`, s=0.7+1L)** |
|---|---:|---:|---:|---:|---:|
| **`BLiMP-Myanmar-Spoken-120`** (UTF-8 BPB) | `39.17%` | `45.83%` | **`71.67%`** | `53.33%` | `52.50%` |
| **Held-Out `DPO-20` Win Rate (Raw / 1-Line)** | — | `0% / 15%` | `95% / 95%` | **`90% / 100%`** | `55% / 95%` |
| **Unseen Yangon Chat: Avg Output Tokens** | `160.0` | `151.2` | `27.9` (`-81.5%`) | **`26.9` (`-82.2%`)** | **`25.6` (`-83.1%`)** |
| **Unseen Yangon Chat: Literary Slop / Pronoun Clash** | `71% / 36%` | `100% / 36%` | **`0% / 0%`** | **`0% / 0%`** | `0% / 7%` |
| **Unseen Yangon Chat: Clean Soul Pass (Raw / 1-Line)** | `21% / 0%` | `0% / 14%` | `78.6% / 78.6%` | **`92.9% / 100.0%`** | `71.4% / 85.7%` |
| **Hallucinations / Garbled Words (16 Unseen)** | Severe | `1` Hangul leak | `3` slips | **`0` hallucinations** | **`0` hallucinations** |
| **Guardrails: `BLiMP-240` / `Bel-MY(300)` / `Bel-EN(200)`** | — | `90.0 / 76.7 / 90.5%` | `92.1 / 77.0 / 93.0%` | **`91.3 / 77.7 / 91.5%`** | *(same base weights)* |

## Usage

```python
import torch
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoTokenizer

base_id = "google/gemma-4-E4B-it"
tok = AutoTokenizer.from_pretrained(base_id)
model = AutoModelForImageTextToText.from_pretrained(base_id, device_map="auto", dtype=torch.bfloat16)
model = PeftModel.from_pretrained(model, "./gemma4_e4b_myanmar_soul_v2_lora")

prompt = tok.apply_chat_template(
    [{"role": "user", "content": "ဒီနေ့ အပြင်ဘယ်သွားဖြစ်လဲ"}],
    tokenize=False, add_generation_prompt=True, enable_thinking=False,
)
out = model.generate(**tok(prompt, return_tensors="pt").to(model.device), max_new_tokens=96, do_sample=False)
print(tok.decode(out[0], skip_special_tokens=True))
# -> "မသွားဖြစ်ဘူး အိမ်မှာပဲ အနားယူမယ်" (13 tokens vs Vanilla's 160-token AI disclaimer essay!)
```

## Honest Notes
- **`v2` Reference-KL DPO** cures `v1` ORPO's hallucination / slang-parroting failure mode (e.g. `v1` hallucinated *"Grab drivers delivering with ice cubes"* and wrote `၄ ဆယ်` instead of `၄` on math, both 100% fixed in `v2`).
- Remaining subtle slips (`casual_alarm` snooze idiom and kinship echo on `polite_food_rec`) trace directly to **Vanilla `google/gemma-4-E4B-it`'s own 4B base Burmese comprehension ceiling** (verified verbatim: Vanilla itself misread the snooze prompt as insomnia!). For best meaning accuracy, pair `v2` at LoRA `scale=0.70` with a 1-line spoken-Burmese system prompt (`100%` natural spoken style, zero hallucinations).
- Source & MIT License: https://github.com/max2o69/burmese-tokopt

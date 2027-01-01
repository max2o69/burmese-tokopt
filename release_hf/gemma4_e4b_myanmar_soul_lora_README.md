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

# `gemma-4-e4b-myanmar-soul-lora`

**Natural Spoken Yangon Burmese ("Soul") Text-Only LoRA Adapter (`r=16`, `34.88M` params) for Apache-2.0 `google/gemma-4-E4B-it`.**

Trained in `8.8 min` (`100` single-stage ORPO steps + anti-forgetting knowledge replay) on `100` original contrastive Yangon Burmese conversation pairs (`Myanmar-Soul-DPO-120`), transforming verbose textbook Burmese AI slop into crisp, register-aware spoken Burmese — **even with ZERO system prompt** — while **slashing output tokens by `-81.5%`** and **improving every intelligence guardrail**.

## Verified Results (`results/v10_burmese_soul_eval.json`)

| Metric | `Qwen3-4B` | Vanilla `Gemma-4-E4B-it` | **`Gemma-4-E4B-Myanmar-Soul`** | Delta vs Vanilla |
|---|---:|---:|---:|---:|
| **`BLiMP-Myanmar-Spoken-120`** (6-cat UTF-8 BPB) | `39.17%` | `45.83%` | **`71.67%`** | **`+25.84pp`** |
| └ `register_clash` / `spoken_mood_particles` | `25% / 70%` | `35% / 85%` | **`90% / 100%`** | **`+55pp / +15pp`** |
| **Held-Out `DPO-20` Win Rate (No System Prompt)** | — | `0.0%` (`-3.05`) | **`95.0%` (`+2.79`)** | **`+95.0pp`** |
| **Unseen Yangon Chat: Avg Output Tokens (Raw)** | `160.0` | `151.2` | **`27.9`** | **`-81.5%` (`5.4×` fewer)** |
| **Unseen Yangon Chat: Literary Slop Rate (Raw)** | `71.4%` | `100.0%` | **`0.0%`** | **`-100.0pp`** |
| **Unseen Yangon Chat: Pronoun Clash Rate (Raw)** | `35.7%` | `35.7%` | **`0.0%`** | **`-35.7pp`** |
| **Guardrail: `BLiMP-MY-240` (Classic Grammar)** | — | `90.00%` | **`92.08%`** | **`+2.08pp`** |
| **Guardrail: `Belebele-MY` (300) / `EN` (200)** | — | `76.67% / 90.50%` | **`77.00% / 93.00%`** | **`+0.33pp / +2.50pp`** |

## Usage

```python
import torch
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoTokenizer

base_id = "google/gemma-4-E4B-it"
tok = AutoTokenizer.from_pretrained(base_id)
model = AutoModelForImageTextToText.from_pretrained(base_id, device_map="auto", dtype=torch.bfloat16)
model = PeftModel.from_pretrained(model, "./gemma4_e4b_myanmar_soul_lora")

prompt = tok.apply_chat_template(
    [{"role": "user", "content": "ဒီနေ့ အပြင်ဘယ်သွားဖြစ်လဲ"}],
    tokenize=False, add_generation_prompt=True, enable_thinking=False,
)
out = model.generate(**tok(prompt, return_tensors="pt").to(model.device), max_new_tokens=96, do_sample=False)
print(tok.decode(out[0], skip_special_tokens=True))
# -> "ဘာမှမသွားဘူး အိမ်မှာပဲ နှပ်နေမယ်" (14 tokens vs Vanilla's 160-token AI disclaimer essay!)
```

## Honest Notes
- Trained on a compact 100-pair proof-of-concept DPO seed set: works dramatically well on tone, register-switching (`ငါ/နင်`, `ငါ/မင်း`, `အစ်ကို/အစ်မ`), and concision, while a few edge replies still exhibit occasional 4B-scale phrasing quirks — scaling community-audited `Myanmar-Soul-DPO` pairs from `100 → 1,000+` is the clean next step!
- Source & MIT License: https://github.com/max2o69/burmese-tokopt

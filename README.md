# burmese-tokopt

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/max2o69/burmese-tokopt/blob/main/notebooks/win2_colab_demo.ipynb)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Open-source Burmese token-efficiency toolkit and provider-aware compression bridge for frontier LLMs.

## Why?
Burmese (Myanmar) text pays a **2× to 11× token tax** across modern LLM tokenizers compared to parallel English. `burmese-tokopt` measures that tax and reduces Burmese token consumption across frontier LLMs with explicit losslessness contracts and strict non-expansion guarantees (`compressed_tokens <= original_tokens`).

## Quickstart (Local — \$0, No API Keys)

```bash
# Core install (instant, CPU-only, Win 1 + offline Burglish & protected spans)
uv sync --python 3.12 --extra dev

# Run the built-in 4-part live demo
uv run btok demo

# Inspect token counts & Burmese/English tax
uv run btok inspect "မောင်အောင်သည် ရန်ကုန်မြို့မှ မန္တလေးမြို့သို့ ဒီဇင်ဘာလ ၁၅ ရက်နေ့တွင် သွားခဲ့သည်။"

# See which Burmese names, places, dates & quotes are auto-protected before MT
uv run btok spans "မောင်အောင်သည် ရန်ကုန်မြို့မှ မန္တလေးမြို့သို့ ဒီဇင်ဘာလ ၁၅ ရက်နေ့တွင် သွားခဲ့သည်။"

# Compare strategies side-by-side (offline)
uv run btok compare "မောင်အောင်သည် ရန်ကုန်မြို့မှ မန္တလေးမြို့သို့ ဒီဇင်ဘာလ ၁၅ ရက်နေ့တွင် သွားခဲ့သည်။" --show-outputs
```

## Enabling Protected-Span Selective Translation (Win 2)

You do **not** need paid Colab compute units for Win 2—MIT-licensed `facebook/m2m100_418M` (~850 MB in `fp16` / ~1.6 GB in `fp32`) runs locally on CPU or an RTX 3050 (4 GB VRAM), OR on **Free Google Colab CPU / T4 GPU (0 paid units)**.

### Option A: Run Locally
```bash
uv sync --python 3.12 --extra dev --extra translate
uv run btok demo --translator m2m100
uv run btok compress --file sample.txt --mode semantic --translator m2m100 --show-text
```

### Option B: Run on Free Google Colab (1 Click — 0 Paid Compute Units)
1. Click the **Open in Colab** badge at the top of this README (or open [notebooks/win2_colab_demo.ipynb](https://colab.research.google.com/github/max2o69/burmese-tokopt/blob/main/notebooks/win2_colab_demo.ipynb)).
2. In **Runtime → Change runtime type**, pick **CPU** (0 units) or **T4 GPU** (free tier, much faster).
3. Click **Runtime → Run all**—Cell 1 installs `burmese-tokopt[translate]` straight from GitHub automatically!

## Explicit Losslessness Modes
- **`exact`**: Byte-exact reversibility (`decode(encode(x)) == x`). Repeated-span aliasing with verified round-trip and non-expansion guarantee.
- **`canonical`**: Conservative Unicode hygiene (high-confidence Zawgyi→Unicode with Shan/Mon cousin-script guards, ZWSP/BOM cleanup, NFC/UTN #11 mark fixes, optional Burmese→ASCII digits) + exact aliasing.
- **`semantic`**: Protected-span selective translation (`M2M100-418M` MIT or `NLLB-200` CC-BY-NC) that keeps Burmese names, places, dates, currency, and quotes verbatim, with automatic per-sentence fallback if MT ever drops a placeholder—plus provider-aware routing with unchanged fallback.

## License
MIT

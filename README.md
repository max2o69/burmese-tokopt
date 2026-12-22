# burmese-tokopt

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/max2o69/burmese-tokopt/blob/main/notebooks/win2_colab_demo.ipynb)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Open-source Burmese token-efficiency toolkit, provider-aware compression bridge, and linguistic failure benchmark for frontier LLMs.

## Why?
Burmese (Myanmar) text pays a **2.4× to 11.6× token tax** across modern LLM tokenizers compared to parallel English. `burmese-tokopt` measures that tax and reduces Burmese token consumption across frontier LLMs with:
- **Explicit losslessness modes** (`exact`, `canonical`, `semantic`),
- **Protected-span selective translation + entity aliasing** (keeping Burmese names, places, dates, currency, and quotes verbatim),
- **Placeholder-integrity fallback** (never silently drops a protected entity if MT hallucinates), and
- **Strict non-expansion guarantee** (`compressed_tokens <= original_tokens` for the target tokenizer).

---

## End-to-End Live Accuracy & Output Compression (`Qwen/Qwen3-4B` on Colab T4)

![Win 4 Pareto Chart: Token Savings vs. Real Qwen3-4B QA Accuracy](results/pareto_win4_qwen3.png)

Evaluated end-to-end across all **38 QA-eligible Burmese minimal pairs** (`data/burmese_minimal_pairs.jsonl`, full predictions saved in [`results/win4_qwen3_results.json`](results/win4_qwen3_results.json)):

| Strategy | Real `Qwen3-4B` Accuracy | Qwen3 Ctx Tok | Qwen3 Saved | `o200k` Saved | `cl100k` Saved | Qwen3 Tok / Correct |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: |
| `original` *(Raw Burmese)* | 36/38 (94.7%) | 4,316 | 0.0% | 0.0% | 0.0% | 119.9 |
| `canonical_alias` *(Zero-ML)* | 37/38 (97.4%) | 4,167 | -3.5% | -2.4% | -4.8% | 112.6 |
| `burglish_ascii` *(Exploratory)* | 9/38 (23.7%) | 1,359 | -68.5% | -21.7% | -76.0% | 151.0 *(worse!)* |
| **`selective_alias` *(Ours)*** | **37/38 (97.4%)** | **1,645** | **-61.9%** | **-44.6%** | **-65.1%** | **44.5 *(2.7× better)*** |
| `full_mt_pivot` *(Unprotected)* | 32/38 (84.2%)* | 614 | -85.8% | -64.3% | -89.6% | 19.2 |

- **Higher accuracy than raw Burmese at 2.7× lower cost per right answer:** `selective_alias` cut **61.9%** of Qwen3 context tokens (**-44.6%** `o200k`, **-65.1%** `cl100k`) while *beating* raw Burmese accuracy (**97.4% vs. 94.7%**, because canonical ASCII digits prevented Qwen3 from misreading Burmese `၃၀ သိန်း` as `30,000` on `num_02b`). Its only miss (`rep_01a`) was output truncation at `max_new_tokens=48`—on all items fitting the output cap it scored **37/37 (100%)**.
- **Unprotected `full_mt_pivot` caused 5 real entity-hallucination QA failures:** Qwen3 faithfully repeated NLLB's corrupted names (`Mnangagwa`, `Ms. Mahwah`, `Dr. Zhuhai`, `Aung San Suu Kyi`) and even flipped a legal contract question (`neg_01a`) from **Yes → No** because `ဦးသိန်းဇော်` became `Aung San Suu Kyi`. *(Note: 1 of the 6 strict regex misses on `full_mt_pivot`, `num_02a` `"300 thousand"`, was semantically valid; even crediting it leaves `full_mt_pivot` at **33/38 = 86.8%** vs. **97.4%** for `selective_alias`.)*
- **Plain-ASCII Burglish destroyed comprehension (23.7% accuracy):** Despite cutting 68.5% of Qwen3 tokens, its cost per correct answer (**151.0**) was *worse* than sending raw Burmese (**119.9**).
- **Output-side compression (`structured.py`) cut real `Qwen3-4B` output tokens by 72.3% (`473 → 131`, 5/5 valid JSON, 100% exact Burmese reconstruction):** Instead of generating expensive Burmese strings (`{"bank":"မြန်မာနိုင်ငံတော်ဗဟိုဘဏ်",...}` = 116 Qwen3 tokens), Qwen3 emitted `{"bank":"E1","regions":["E2","E3"]}` (22 Qwen3 tokens) and `burmese-tokopt` restored exact Myanmar Unicode locally.

---

## Live Compression Workloads (`NLLB-200-distilled-600M`, Colab CPU — 0 GPU Units)

| Workload | Tokenizer | Original | Exact Alias | Selective Hybrid | **Selective + Alias** | Full MT Pivot |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **1. Parallel Sentence** *(EN = 30)* | `o200k_base` | 87 (2.90×) | 87 (0%) | **59 (-32.2%, 1.97×)** | 59 (-32.2%) | 33 (-62.1%, 1.10×) |
| **2. Messy Zawgyi + ZWSP** | `o200k_base` | 62 | 62 (0%) | **17 (-72.6%)** | 17 (-72.6%) | 12 (-80.6%) |
| **2. Messy Zawgyi + ZWSP** | `cl100k_base` | 222 | 222 (0%) | **27 (-87.8%)** | 27 (-87.8%) | 12 (-94.6%) |
| **3. Burmese Financial Report** | `o200k_base` | 388 | 316 (-18.6%) | 198 (-49.0%) | **160 (-58.8%)** | 107 (-72.4%) |
| **3. Burmese Financial Report** | `cl100k_base` | 1,448 | 955 (-34.0%) | 532 (-63.3%) | **271 (-81.3%)** | 110 (-92.4%) |

### Why Naive MT Pivot Is Dangerous (Real Observed Failures)
Even strong local MT models silently hallucinate or erase Burmese entities when run unprotected:
- **`NLLB-200-600M` (`full_mt_pivot`):**
  - Turned **`ဦးသိန်းဇော်`** into **"Aung San Suu Kyi"** (`neg_01a`), and completely deleted his name in the negative twin (`neg_01b`).
  - Turned **`မောင်အောင်`** into **"Mnangagwa"** (President of Zimbabwe!) and **`ကိုကျော်ဇင်`** into **"Kwon Jin"**.
  - Drifted `"Central Bank of Myanmar"` → `"State Bank of Myanmar"` across paragraphs.
- **`M2M100-418M` (`full_mt_pivot`):** turned **`မြန်မာနိုင်ငံတော်ဗဟိုဘဏ်`** into **"The National Bank of the Republic of Lithuania"** and **"National Bank of Latvia"**, and inverted *"technological development rapidly progressed"* into *"has come to an end"*.

### 40-Item Burmese Minimal-Pair Challenge Audit (`NLLB-200-600M`, Colab CPU)
Full per-category breakdown in [`results/win3_nllb_challenge.md`](results/win3_nllb_challenge.md):

| Strategy | `o200k` Savings | `cl100k` Savings | Exact Entity Survival | Polarity (Neg/Time) | Shan/Mon Guard |
| :--- | ---: | ---: | ---: | :---: | :---: |
| `canonical_alias` | -2.3% | -5.6% | 57/57 (100.0%) | - | 2/2 |
| `selective_hybrid` | **-42.5%** | **-63.0%** | **54/57 (94.7%)*** | **7/7** | **2/2** |
| `selective_alias` | **-42.9%** | **-65.0%** | **54/57 (94.7%)*** | **7/7** | **2/2** |
| `full_mt_pivot` | -61.4% | -87.6% | 6/57 (10.5%) | 7/7 | 2/2 |

*\*The 3 misses (`ကျန်းမာရေးဝန်ကြီးဌာန`, `ကိုကျော်ဇင်`) were immediately fixed in `spans.py` (guarding `က` before combining marks `[\u102B-\u103E]`).*

**Our `selective_alias` output on the 4-paragraph report (`388 → 160` tokens, `-58.8%` on `o200k_base` / `-81.3%` on `cl100k_base`):**
```text
[Map: @1=မြန်မာနိုင်ငံတော်ဗဟိုဘဏ်; @2=တိုင်းဒေသကြီး]
@1 has issued a new directive to stabilize foreign exchange rates in 2026 ခုနှစ် ဒီဇင်ဘာလ 15 ရက်နေ့.
According to the directive, private banks within ရန်ကုန်@2 and မန္တလေး@2 must comply with @1's established foreign exchange rules.
Businessmen from ရန်ကုန်@2 said that the new foreign exchange policy of @1 is important for the import and export industries.
In addition, @1 will continue to conduct foreign exchange rate checks at banks in ရန်ကုန်@2 and မန္တလေး@2 within 2026 ခုနှစ်.
```

---

## Quickstart (Local — \$0, No API Keys)

```bash
# Core install (instant, CPU-only)
uv sync --python 3.12 --extra dev

# Run the built-in 4-part live demo
uv run btok demo

# Inspect token counts & Burmese/English tax
uv run btok inspect "မောင်အောင်သည် ရန်ကုန်မြို့မှ မန္တလေးမြို့သို့ ဒီဇင်ဘာလ ၁၅ ရက်နေ့တွင် သွားခဲ့သည်။"

# See which Burmese names, places, dates & quotes are auto-protected before MT
uv run btok spans "မောင်အောင်သည် ရန်ကုန်မြို့မှ မန္တလေးမြို့သို့ ဒီဇင်ဘာလ ၁၅ ရက်နေ့တွင် သွားခဲ့သည်။"

# Compare strategies side-by-side (offline)
uv run btok compare "မောင်အောင်သည် ရန်ကုန်မြို့မှ မန္တလေးမြို့သို့ ဒီဇင်ဘာလ ၁၅ ရက်နေ့တွင် သွားခဲ့သည်။" --show-outputs

# Run the 40-item Burmese minimal-pair challenge audit (offline or with --translator nllb)
uv run btok eval-challenge

# Demo output-side token compression (-67.2% o200k / -90.1% cl100k output tokens)
uv run btok output-demo
```

## Enabling Protected-Span Selective Translation

### Option A: Run Locally (CPU or GPU)
```bash
uv sync --python 3.12 --extra dev --extra translate
uv run btok demo --translator nllb
uv run btok compress --file sample.txt --mode semantic --translator nllb --show-text
```

### Option B: Run on Free Google Colab (1 Click — 0 Paid Compute Units)
1. Click the **Open in Colab** badge at the top of this README (or open [notebooks/win2_colab_demo.ipynb](https://colab.research.google.com/github/max2o69/burmese-tokopt/blob/main/notebooks/win2_colab_demo.ipynb)).
2. Pick **CPU** (0 paid units) or **T4 GPU**, then click **Runtime → Run all**.

### Option C: Run from Terminal via `google-colab-cli` (Auto-Teardown)
```bash
colab run -s burmese-nllb --timeout 0 scripts/run_win2_benchmark.py nllb
colab run -s burmese-win3 --timeout 0 scripts/run_win3_challenge.py nllb
colab run --gpu T4 -s burmese-win4 --timeout 0 scripts/run_win4_qwen_eval.py Qwen/Qwen3-4B
```

## Burmese Minimal-Pair Challenge Set (`data/burmese_minimal_pairs.jsonl`)
40 curated Burmese items (including minimal pairs) testing **10 linguistic failure modes**:
negation polarity (`မ...ဘူး`/`မ...ပါ`), temporal order (`မတိုင်မီ` vs `ပြီးမှ`), honorific names, Burmese numerals/currency/dates, literary vs. spoken diglossia (`လျှင်` vs `ရင်`), direct quotes & IDs, Pali stacked consonants, kinship terms, mixed English-Burmese, messy Zawgyi/ZWSP/UTN #11 traps, and Shan/Mon cousin-script false-positive guards.

## Explicit Losslessness Modes
- **`exact`**: Byte-exact reversibility (`decode(encode(x)) == x`). Repeated-span aliasing with verified round-trip and non-expansion guarantee.
- **`canonical`**: Conservative Unicode hygiene (high-confidence Zawgyi→Unicode with Shan/Mon cousin-script guards, ZWSP/BOM cleanup, NFC/UTN #11 mark fixes, optional Burmese→ASCII digits) + exact aliasing.
- **`semantic`**: Protected-span selective translation (`NLLB-200` CC-BY-NC or `M2M100-418M` MIT) + entity aliasing, with automatic per-sentence fallback on placeholder drop and provider-aware non-expansion routing.

## License
MIT

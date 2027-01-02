# burmese-tokopt

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/max2o69/burmese-tokopt/blob/main/notebooks/win2_colab_demo.ipynb)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Open-source Burmese LLM tokenization research & toolkit solving the **2.4×–11.7× Burmese token tax** down to **`0.96×` English parity** with **`0.00%` inference overhead**.

> **NEW — Read the Full Scale-Verified Breakthrough Report: [`BREAKTHROUGH_REPORT.md`](BREAKTHROUGH_REPORT.md)**
> - **`MyanSyl` (Lossless 7-Slot Myanmar Phonemic Syllable Encoding)**: `100.0000%` lossless (`0/17,813` docs), **`1.012×` EN at `65k`**, **`0.957×` EN at `96k`**, and **`0.954×` self-EN (`0.989×` Gemma-4 EN) inside ONE shared bilingual `EN + MY` `96k` vocab**!
> - **Monolingual `135M CompSyl-65k` (`0.00e+00` overhead)**: **`0.5697` FLORES-200 MY BPB** (`-0.0446` vs flat), **`1.2556` Rare-Tail BPB**, **`91.67%` `BLiMP-MY-240`** (`+11.67pp` vs UTF-8 BPE, `+26.7pp` on classifiers) — matching Google's `8B` `Gemma-4-E4B-it` with `60×` fewer params and `2.37×` fewer tokens!
> - **Bilingual `160M SuperCompSyl-96k` (`EN + MY`, `0.954×` self-EN, `0.00e+00` overhead)**: **`0.6096` FLORES-200 MY BPB** (`-0.0407` vs UTF-8 BPE), **`1.7775` FLORES-200 EN BPB (`-0.0008` BETTER than UTF-8 BPE — zero English degradation!)**, **`86.25%` `BLiMP-MY-240`** (`+8.75pp`), **`64.58%` `BLiMP-EN-240`** (`+4.58pp`), **`-0.1259 BPB` matched rare-tail rescue**, and **`> 2.0×` data efficiency** (`E3 @ 130.6 MB` beats `E1 @ 250 MB`!).
> - **Zero-Resize `Gemma-4-E4B-Myanmar` (`V = 262,144`, `0` Extra Params)**: `-41.98%` FLORES MY tokens (`1.402×` EN), `0/488` EN regressions, `-0.0824` better MY BPB, `±0.00pp` EN Belebele drop.
> - **Natural Spoken Burmese ("Soul" Phase `v10 → v11` Reference-KL DPO):**
>   - **Spoken-Boosted Zero-Resize Gemma-4 (`+6.1k`)** cures the `-20%` literary packing drop (`3.70 → 4.50 ch/tok`) and **beats English (`0.942×` EN)** on unseen spoken Yangon chat with `0` extra params!
>   - **`Gemma-4-E4B-Myanmar-Soul-v2` (`v10.1` Reference-KL DPO + `5.33 GB` offline `Q4_K_M` GGUF):** `0` hallucinations across 16 unseen prompts, **`92.9%` Raw / `100.0%` 1-Line Clean Soul Pass** (`0%` slop, **`-82.2%` tokens `151.2 → 26.9`**), **`90% / 100%` `DPO-20`**, **`Belebele-MY 76.7% → 77.7%`**, plus live-verified `llama.cpp` `Q4_K_M` GGUF (`6–11 t/s` CPU)!
>   - **`Gemma-4-12B-Myanmar-Soul` (`v11`, `12B` Dense + 260-pair Kinship/Idiom KL-DPO on L4):** Smashes the `4B` comprehension ceiling — **`83.00%` `Belebele-MY` (`+5.3pp > E4B`, `+31.1pp > Qwen3-4B`)**, **`95.50%` `Belebele-EN`**, **`100.0%` (`20/20`) Held-Out `DPO-20` (even with ZERO system prompt!)**, **`100.0%` (`14/14`) 1-Line Clean Soul Pass (`-83.5%` tokens `148.3 → 24.4`, `0%` slop, `0%` pronoun clash)**, curing both `E4B`'s snooze/kinship blind spots AND Vanilla `12B-it`'s false NSFW refusal on midnight noodles!

![The 2026 Frontier Burmese Token Tax & Breaking 1.00x English Parity](results/charts/frontier_burmese_token_tax.png)

![160M Bilingual EN+MY SuperCompSyl-96k Breakthrough](results/charts/bilingual_supercompsyl_96k.png)

![v10 Burmese Soul Phase: BLiMP-Spoken-120, Unseen Yangon Chat, and Spoken-Boosted Zero-Resize Gemma-4](results/charts/burmese_soul_breakthrough.png)

---

## 3-Line Drop-In for Frontier Labs & Myanmar Devs (`v0.3.0`)

- **1-Page Tokenizer/Pretraining Spec (Rust / `tiktoken` / `SentencePiece` / PyTorch):** [`docs/MYANSYL_SPEC.md`](docs/MYANSYL_SPEC.md)
- **Launch Post & Share Kit (X Thread / Show HN):** [`LAUNCH_POST.md`](LAUNCH_POST.md)
- **HuggingFace Release Packager (`BLiMP-MY-240` + `BLiMP-MY-Spoken-120` + `Myanmar-Soul-DPO-260` + Zero-Resize Gemma-4 Tokenizer):** `uv run python scripts/publish_hf_bundle.py`

```python
import burmese_tokopt as btok

# 1. Train 100% lossless MyanSyl 7-slot syllable tokenizer (0.954x self-EN in shared 96k vocab!)
tok = btok.train_myansyl_tokenizer(docs, vocab_size=98304, mode="bilingual_freespace")

# 2. Drop-in CompSyl embedding: exact chain-rule step_cache() VJP (+10.4% E2E, +6.6% at 262k!)
emb = btok.CompSylEmbedding.from_tokenizer(tok, d_model=768, max_syllables=12)
with emb.step_cache():
    for x, y in grad_accum_batches:
        w = emb.compute_weight_matrix()  # Cached across all micro-batches -> 56.4x faster overhead!
        ...

# 3. Compile away for deployment: plain nn.Embedding(V, d) with 0.00e+00 error & 0.00% runtime overhead!
flat_embedding = emb.compile_to_flat_embedding()
```

### Verified Fast Kernel Speedup (`Tesla T4`, `d = 768`, `grad_acc = 16`, [`results/v9_comphangul_kernel_bench.json`](results/v9_comphangul_kernel_bench.json))

| Benchmark | Flat `nn.Embedding` | Legacy Dense | **Fast Sparse + `step_cache()`** | Result |
|---|---:|---:|---:|---|
| Isolated `V = 98,304` (50% MY) | `640.8 ms` (`1.92 GB`) | `6,136.8 ms` (`9.58×`) | **`738.2 ms` (`1.152×`, `3.21 GB`)** | **`56.4×` faster overhead**, `max_grad_diff = 3.55e-06` |
| Isolated `V = 262,144` (Gemma-4) | `1,873.8 ms` (`4.96 GB`) | **`OOM` (`> 14.56 GB`)** | **`1,997.6 ms` (`1.066×`, `5.77 GB`)** | **Only `+6.6%` at 262k vocab** (untied: `258.4 ms`) |
| **Full E2E `160M` 12L LM (`fp16`)** | `2.761 s/st` (`5.40 GB`) | `8.493 s/st` (`3.08×`, `9.38 GB`) | **`3.049 s/st` (`1.104×`, `5.75 GB`)** | **`2.79×` faster E2E**, **`-3.63 GB` VRAM**, **`0.00%` inference cost** |

```bash
# Try MyanSyl 7-slot Myanmar syllable decomposition in your terminal right now:
uv run btok myansyl-demo "ငါ့ဖုန်း ဘယ်နားမှာ ထားမိမှန်း မသိတော့ဘူး"
```

---

## Why?
Burmese (Myanmar) text pays a **2.4× to 11.6× token tax** across modern LLM tokenizers compared to parallel English. `burmese-tokopt` measures that tax and reduces Burmese token consumption across frontier LLMs with:
- **Explicit losslessness modes** (`exact`, `canonical`, `semantic`),
- **Protected-span selective translation + entity aliasing** (keeping Burmese names, places, dates, currency, and quotes verbatim),
- **Placeholder-integrity fallback** (never silently drops a protected entity if MT hallucinates), and
- **Strict non-expansion guarantee** (`compressed_tokens <= original_tokens` for the target tokenizer).

---

## v2 Flagship: Native Burmese Tokenizer Surgery for Qwen3 (`8.98× → 1.21×` English, `-86.5%` Tokens)

![v2 Tokenizer Surgery Sweep on 488 Held-Out FLORES-200 Passages](results/v2_tokenizer_sweep.png)

Why does Qwen3 burn **~9× more tokens** on Burmese than English? We diagnosed two root causes and fixed both natively inside HuggingFace's Rust `ByteLevel BPE` `tokenizer.json` ([`tokenizer_surgery.py`](src/burmese_tokopt/tokenizer_surgery.py)):
1. **Qwen3's `\p{M}` pre-tokenizer bug:** Qwen3's regex (`[^\r\n\p{L}\p{N}]?\p{L}+`) treats Myanmar combining marks (`\p{M}`) as non-letters and **steals every syllable's trailing vowel/asat/tone mark onto the *next* consonant**, shattering `မြန်မာနိုင်ငံတော်ဗဟိုဘဏ်` into **38 byte crumbs**.
2. **Naive ByteLevel BPE wastes ~85–91% of added slots on broken 3-byte UTF-8 prefixes:** Because every Myanmar character starts with `0xE1 0x80`, standard ByteLevel BPE glues partial UTF-8 lead bytes onto preceding characters (`12.6%` valid UTF-8, `6.9%` reachable at `+8k`).

**Our Solution — UTF-8-Atomic Two-Stage Syllable → Concept SuperBPE (`two_stage_superbpe`):**
- **Phase 0 (~80 merges):** Complete all observed 3-byte Myanmar Unicode characters atomically (**100.0% valid UTF-8**, zero partial-byte waste).
- **Phase 1:** Syllable-bounded BPE learns clean Burmese orthographic syllables (zero cross-syllable mark leakage).
- **Phase 2:** Multi-syllable concept BPE over whole Myanmar runs creates Chinese-style **1-concept = 1-token** merges (`မြန်မာနိုင်ငံတော်`, `ညွှန်ကြားချက်`, `ထုတ်ပြန်ခဲ့သည်`)—registered contiguously past Qwen3's special tokens so `<|im_start|>` IDs and all English/code/Chinese tokenizations stay **100.0% bit-identical**.

### Controlled Sweep on 488 Held-Out Parallel FLORES-200 Passages (`mya_Mymr` vs. `eng_Latn`)
Trained on 8,295 cleaned, decontaminated Burmese docs (24.58M chars from `FineWeb-2` + `Wikipedia`, [`results/v2_tokenizer_sweep.json`](results/v2_tokenizer_sweep.json)):

| Mode | +Tokens | MY Tok | **MY / EN** | vs. Base | Tok / Syl | Bytes / Tok | Valid UTF-8 | Reachable | Eval Util | Safety |
| :--- | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `base_qwen3` | 0 | 432,893 | **8.98×** | 0.0% | 5.17 | 1.89 | - | - | - | BASE |
| `unconstrained` *(naive BPE)* | +8,192 | 251,206 | **5.21×** | -42.0% | 3.00 | 3.25 | 12.6% | 6.9% | 2.3% | PASS |
| `unconstrained` *(naive BPE)* | +16,384 | 247,815 | **5.14×** | -42.8% | 2.96 | 3.30 | 16.5% | 4.6% | 1.4% | PASS |
| `syllable_only` *(UTF-8-atomic)* | +2,048 | 94,717 | **1.96×** | -78.1% | 1.13 | 8.63 | 100.0% | 96.6% | 89.7% | PASS |
| `syllable_only` *(UTF-8-atomic)* | +8,192 | 91,697 | **1.90×** | -78.8% | 1.10 | 8.91 | 100.0% | 96.6% | 35.3% | PASS |
| **`two_stage_superbpe` *(Ours)*** | **+1,024** | 97,425 | **2.02×** | -77.5% | 1.16 | 8.39 | 99.9% | **100.0%** | **94.2%** | **PASS** |
| **`two_stage_superbpe` *(Ours)*** | **+2,048** | 83,569 | **1.73×** | -80.7% | 1.00 | 9.78 | **100.0%** | **100.0%** | **89.9%** | **PASS** |
| **`two_stage_superbpe` *(Ours)*** | **+4,096** | 71,773 | **1.49×** | -83.4% | 0.86 | 11.38 | **100.0%** | **100.0%** | **80.6%** | **PASS** |
| **`two_stage_superbpe` *(Ours)*** | **+8,192** | 64,642 | **1.34×** | -85.1% | 0.77 | 12.64 | **100.0%** | **100.0%** | 62.1% | **PASS** |
| **`two_stage_superbpe` *(Ours)*** | **+16,384** | **58,362** | **1.21×** | **-86.5%** | **0.70** | **14.00** | **100.0%** | **100.0%** | 43.1% | **PASS** |

*`Safety = PASS` requires: 100% special token ID invariance (`<|im_start|>`, `<|endoftext|>`), 0.00% English/Python/JSON/Chinese token regression, and 100.0% exact NFC round-trip across all 488 held-out FLORES passages.*

**Real Sentence Showcase — Base Qwen3 (`145` tokens) → `two_stage_superbpe +16k` (`19` tokens — fewer than the 23-token English translation!):**
```text
မြန်မာနိုင်ငံတော် | ဗဟို | ဘဏ် | သည် |  | ၂ | ၀ | ၂ | ၆ |  ခုနှစ် |  ဒီဇင်ဘာလ |  | ၁ | ၅ |  ရက်နေ့တွင် |  ညွှန်ကြားချက် | အသစ် |  ထုတ်ပြန်ခဲ့သည် | ။
```

### Ready-to-Use Release Tokenizers (`v0.2.0` — 74.64M Pali-Safe Burmese Chars)
Download `qwen3-myanmar-superbpe-4k.zip` or `qwen3-myanmar-superbpe-8k.zip` directly from the [GitHub Releases](https://github.com/max2o69/burmese-tokopt/releases/tag/v0.2.0) page (trained on `24,339` Pali-safe FineWeb-2 + Burmese Wikipedia docs, verified **100% bit-identical** in `transformers.AutoTokenizer` with `<|im_start|>`, `<think>`, `</think>`, and `apply_chat_template` preserved—full audit in [`results/v2_release_audit.json`](results/v2_release_audit.json)):

| Release Package | Vocab Size (New IDs) | FLORES MY/EN | Spoken | Literary | Code-Switched | Valid UTF-8 | Reachable | `AutoTokenizer` |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **`qwen3-myanmar-superbpe-4k`** | `155,765` (`151669..155764`) | **1.58×** (-82.4%) | **-79.3%** | **-83.5%** | **-75.5%** | 99.95% | 98.5% | **100% exact** |
| **`qwen3-myanmar-superbpe-8k`** | `159,861` (`151669..159860`) | **1.40×** (-84.4%) | **-81.2%** | **-85.2%** | **-77.7%** | **99.98%** | **100.0%** | **100% exact** |

```python
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("./qwen3-myanmar-superbpe-8k")
ids = tok.encode("မြန်မာနိုင်ငံတော်ဗဟိုဘဏ်သည် ၂၀၂၆ ခုနှစ်တွင် ညွှန်ကြားချက်အသစ် ထုတ်ပြန်ခဲ့သည်။")
# 19 tokens instead of Base Qwen3's 118 tokens (-83.9%)!
```

### v2 Win 2: Controlled M0–M4 Adaptation Study on `Qwen/Qwen3-0.6B-Base` (Colab T4)

![v2 Win 2 Controlled M0-M4 Study on Qwen3-0.6B-Base](results/v2_win2_qwen06b.png)

To prove our tokenizer improves **actual language modeling & inference speed**—not just token counts—we attached **`+4,096` `two_stage_superbpe`** to **`Qwen/Qwen3-0.6B-Base`** ([`embedding_init.py`](src/burmese_tokopt/embedding_init.py), [`run_v2_win2_qwen06b.py`](scripts/run_v2_win2_qwen06b.py), [`results/v2_win2_qwen06b_results.json`](results/v2_win2_qwen06b_results.json)):
- Explicitly initialized **all 4,096 new IDs** (including Qwen3's **271 hidden padding rows** `151,665..151,935`) via NACHOS sub-token mean (avg `8.59` base sub-tokens per new Burmese token) while keeping `embed_tokens` and `lm_head` **100% tied**.
- Froze all original rows `0..151,664` with a backward gradient mask (verified `orig_row_max_grad == 0.0`).
- Evaluated **Bits-per-Byte (BPB)** on **488 held-out FLORES-200 Burmese & English passages** against the mandatory **M1 Control** (original Qwen3 tokenizer + LoRA `r=16`) under **both Protocol A (Equal Text = 900 Burmese docs, 6.07M bytes) and Protocol B (Equal Compute = 240 steps)**:

| Model | Tokenizer | Steps (Time) | **MY BPB (↓)** | **EN BPB Retention** | MY Bytes/Tok | Real Decode Speed |
| :--- | :--- | :---: | :---: | :---: | ---: | :---: |
| `M0_base` | Base Qwen3 | 0 (`0s`) | `0.7118` | `0.8828` | `1.89` | `17.9` chars/s (`0.66` c/tok) |
| `M1_eq_step_short` *(Control)* | Base Qwen3 | 92 (`460s`) | `0.6969` | `0.8821` | `1.89` | — |
| `M1_ctrl_full` *(Control — Eq Text & Compute)* | Base Qwen3 | 240 (`1,199s`) | `0.6930` | `0.8812` | `1.89` | `10.4` chars/s *(PEFT)* (`0.65` c/tok) |
| `M2_init_only` *(NACHOS Init)* | `+4,096` Ours | 0 (`0s`) | `1.1043` | **`0.8828`** *(0 drift)* | **`11.37`** | — |
| `M3_emb_warmup` *(New Emb Only)* | `+4,096` Ours | 60 (`244s`) | `0.8241` | **`0.8828`** *(0 drift)* | **`11.37`** | — |
| **`M4_eq_text` *(Protocol A: Equal Text)*** | `+4,096` Ours | **152 (`742s`, -38% time)** | **`0.6921`** | `0.8861` | **`11.37`** | — |
| **`M4_eq_compute` *(Protocol B: Equal Compute)*** | `+4,096` Ours | **240 (`1,216s`, same GPU)** | **`0.6476`** | `0.8878` *(+0.005)* | **`11.37`** | **`36.5` chars/s (`3.52×` vs M1, `78.1%` new IDs)** |

- **Beats M1 under Equal Text with 38% less GPU time:** `M4_eq_text` (`0.6921`) beat `M1_ctrl_full` (`0.6930`) in `742s` vs `1,199s`.
- **Crushes M1 under Equal Compute:** In the exact same `240`-step budget (`~1,200s`), `M4_eq_compute` drove Burmese BPB down to **`0.6476`** (`-0.0642` vs M0 — **3.4× larger improvement** than M1's `-0.0188`), with only `+0.0050` English BPB drift (`0.56%`).
- **Real generation speedup confirmed:** `M4` emits **78.1% new Burmese token IDs** (`2.33` vs `0.65` chars/token), decoding **`3.52×` faster** than M1 (`36.5` vs `10.4` Burmese chars/s under identical unmerged PEFT LoRA, and `2.04×` faster even vs. unadapted M0).

---

## v1: Universal Black-Box Prompt & Output Compression (`Qwen/Qwen3-4B` on Colab T4)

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

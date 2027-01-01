# Launch Post & Developer Share Kit (`burmese-tokopt` v0.3.0)

> Ready-to-post copy for **GitHub Release**, **X / Twitter Thread**, **Hacker News (Show HN)**, and **Myanmar Dev Communities**. Every single number below is directly verified in `results/*.json`.

---

## 1. X / Twitter Thread (Short, High-Signal, Chart-First)

**Tweet 1 (Hook + Chart 1: `results/charts/frontier_burmese_token_tax.png`):**
> Burmese speakers pay a **2.4x to 11.7x LLM token tax** on Llama 3.3, Qwen3, GPT-4o, Llama 4, and Gemma 4.
>
> We open-sourced **Mymr-Jamo ("Burmese Hangul") + Compile-Away CompHangul** (MIT, $0 cash):
> - **0.954x English tokens** inside a shared EN+MY 96k vocab (beats English!)
> - **0.00% English loss**
> - **0.00% inference overhead** (compiles to a plain `nn.Embedding`)
>
> Thread + code 🧵👇

**Tweet 2 (The "Aha" — Why existing tokenizers break Burmese):**
> Why did frontier tokenizers wreck Burmese? Three concrete bugs:
> 1. Every Myanmar char is 3 UTF-8 bytes starting with `0xE1 0x80` -> ByteLevel BPE wastes merges on torn byte garbage.
> 2. English regexes duplicate `"word"` and `" word"` even though Burmese spaces clauses, not words.
> 3. Big Burmese vocabs starve rare words & numeral classifiers.

**Tweet 3 (Burmese Hangul + Chart 2: `results/charts/comphangul_scaling_breakthrough.png`):**
> Fix 1: **Mymr-Jamo** — a 100.000% lossless (`0 / 17,813` docs) 7-slot phonemic decomposition (onset, aspiration, medial, vowel, coda, tone, Pali stack) — basically Korean Hangul Jamo for Burmese.
>
> Fix 2: **CompHangul** — composes every Burmese word from its Hangul syllables during training, then **compiles away into a plain `nn.Embedding` (`0.00e+00` error, 0% runtime overhead)**.
>
> At 135M scale: **91.67% on BLiMP-Myanmar-240** (+11.7pp vs UTF-8 BPE, **+26.7pp on classifiers**) — matching Google's 8B Gemma-4-E4B-it with **60x fewer params & 2.37x fewer tokens**.

**Tweet 4 (Shared Bilingual Proof + Chart 3: `results/charts/bilingual_supercomphangul_96k.png`):**
> "Cool, but does it hurt English in a shared vocab?"
>
> Tested head-to-head on a 160M Bilingual EN+MY model (`V = 98,304`, half of GPT-4o's 200k):
> - FLORES MY tokens: **0.954x self-EN / 0.989x Gemma-4 EN** (-32 FEWER English tokens too!)
> - FLORES MY BPB: **0.6096** (-0.041 vs UTF-8 BPE)
> - FLORES EN BPB: **1.7775** (vs 1.7783 — **zero English loss!**)
> - **>2.0x data/compute efficiency**: beats full-budget UTF-8 BPE using half the steps.

**Tweet 5 (Zero-Resize Gemma 4 + Burmese Soul ORPO Bonus + Chart 4: `results/charts/burmese_soul_breakthrough.png`):**
> Two extra gifts in the repo:
> 1. **Spoken-Boosted Zero-Resize Gemma-4 (`+6.1k`, 0 extra params):** fixes the -20% literary packing drop (`3.70 -> 4.50 ch/tok`) and **beats English (`0.942x` EN)** on real spoken Yangon chat!
> 2. **`Gemma-4-E4B-Myanmar-Soul` (ORPO LoRA, 8.8 min on 1 T4):** flips **BLiMP-Spoken-120** `45.8% -> 71.7%` (Qwen3-4B = `39.2%`), cuts raw chat tokens **`151 -> 28` (-81.5%!)**, drops literary slop **`100% -> 0%`**, with **ZERO forgetting** (`Belebele-EN 90.5->93.0%`, `MY 76.7->77.0%`)!

**Tweet 6 (3-Line Drop-In Code + Verified GPU Kernel Speedup):**
> Zero dusty PDFs — 3-line PyTorch drop-in, verified **56.4x faster CompHangul training kernel** (`+10.4%` E2E on a 160M Transformer, `+6.6%` at Gemma-4 262k vocab, `max_grad_diff = 3.55e-06`, **0.00% inference overhead**), 1-page spec for Rust/`tiktoken`/`SentencePiece` devs, and open benchmarks (`BLiMP-Myanmar-240` + `BLiMP-Myanmar-Spoken-60`).
>
> Repo (MIT): https://github.com/max2o69/burmese-tokopt

---

## 2. Hacker News — Show HN Post

**Title:**
> Show HN: Burmese Hangul (Mymr-Jamo) + Compile-Away CompHangul – Beating English token parity (0.954x) in a shared 96k vocab with 0% inference overhead

**Body:**
> Burmese speakers pay a 2.4x (Gemma 4) to 11.7x (Llama 3.3) token tax on modern LLMs. We built an MIT-licensed toolkit and ran controlled scaling experiments (65M -> 135M monolingual, 160M bilingual EN+MY, plus Zero-Resize Gemma-4 surgery) to solve it without slowing inference or hurting English.
>
> Key engineering ideas:
> 1. **Mymr-Jamo (100% lossless bijection, 0/17,813 doc errors):** Decomposes NFC Myanmar syllables into 7 self-delimiting phonemic PUA slots (onset, aspirate, medial, vowel, coda, tone, Pali stack), eliminating 0xE1 0x80 UTF-8 tearing. Inside a single shared 98,304 EN+MY vocab, Free-Space Mymr-Jamo BPE hits **0.954x self-EN** (0.989x Gemma-4 EN) while reducing English tokens by -32 vs standard UTF-8 BPE.
> 2. **Compile-Away CompHangul (0.00% runtime overhead):** Composes word embeddings from their Hangul syllables + 7-slot Jamo features during training (solving rare-word and numeral-classifier starvation), then compiles to a plain `nn.Embedding(V, d)` (`max_err = 0.00e+00`). With sparse Burmese-only indexing + exact chain-rule `step_cache()` VJP across gradient accumulation micro-batches, embedding overhead drops **56.4x** (`max_grad_diff = 3.55e-06`): end-to-end 160M Transformer step time drops from 8.49s (3.08x, 9.38 GB) to **3.05s (1.10x, 5.75 GB)**, and scales to Gemma-4 `V = 262k` at just **+6.6% overhead** (where dense composition OOMs).
> 3. **Results:**
>    - 135M Monolingual (`V = 65k`): 0.5697 FLORES MY BPB (-0.045 vs flat), 91.67% BLiMP-MY-240 (+11.7pp vs UTF-8, +26.7pp on classifiers — matching 8B Gemma-4-E4B-it's 91.67%).
>    - 160M Bilingual EN+MY (`V = 98k`): 0.6096 MY BPB (-0.041), 1.7775 EN BPB (vs 1.7783 UTF-8 — zero English drop), 86.25% BLiMP-MY (+8.75pp), >2.0x data efficiency.
>    - Honest negative result included: we also tried post-hoc 1-T4 LoRA transplantation on Zero-Resize Gemma-4-E4B (-42% prefill tokens, -0.082 MY BPB, 0.0pp EN Belebele drop), and documented why tied-`lm_head` base-token inertia limits free-decode adoption to 12.4% without pretraining or untied CPT.
>
> Code, 1-page spec (`docs/MYMR_JAMO_SPEC.md`), and benchmarks: https://github.com/max2o69/burmese-tokopt

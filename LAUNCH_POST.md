# Launch Post & Developer Share Kit (`burmese-tokopt` v0.3.0)

> Ready-to-post copy for **GitHub Release**, **X / Twitter Thread**, **Hacker News (Show HN)**, and **Myanmar Dev Communities**. Every single number below is directly verified in `results/*.json`.

---

## 1. X / Twitter Thread (Short, High-Signal, Chart-First)

**Tweet 1 (Hook + Chart 1: `results/charts/frontier_burmese_token_tax.png`):**
> Burmese speakers pay a **2.4x to 11.7x LLM token tax** on Llama 3.3, Qwen3, GPT-4o, Llama 4, and Gemma 4 — AND get robotic textbook essays instead of natural speech.
>
> We open-sourced **MyanSyl + Compile-Away CompSyl + Myanmar-Soul** (MIT, $0 cash):
> - **0.954x English tokens** in a shared EN+MY 96k vocab (beats English!)
> - **0.00% English loss** & **0.00% inference overhead**
> - **Gemma-4-12B-Myanmar-Soul:** **83.0% Belebele-MY**, **100% unseen Yangon Soul**, **-83.5% output tokens** + offline 5.3 GB phone GGUF!
>
> Thread + code 🧵👇

**Tweet 2 (The "Aha" — Why existing tokenizers break Burmese):**
> Why did frontier tokenizers wreck Burmese? Three concrete bugs:
> 1. Every Myanmar char is 3 UTF-8 bytes starting with `0xE1 0x80` -> ByteLevel BPE wastes merges on torn byte garbage.
> 2. English regexes duplicate `"word"` and `" word"` even though Burmese spaces clauses, not words.
> 3. Big Burmese vocabs starve rare words & numeral classifiers.

**Tweet 3 (MyanSyl + CompSyl + Chart 2: `results/charts/compsyl_scaling_breakthrough.png`):**
> Fix 1: **MyanSyl** — a 100.000% lossless (`0 / 17,813` docs) 7-slot Myanmar phonemic syllable decomposition (onset, aspiration, medial, vowel, coda, tone, Pali stack) in disjoint self-delimiting codepoint bands.
>
> Fix 2: **CompSyl** — composes every Burmese token from its syllables + 7 phonemic slots during training, then **compiles away into a plain `nn.Embedding` (`0.00e+00` error, 0% runtime overhead)**.
>
> At 135M scale: **91.67% on BLiMP-Myanmar-240** (+11.7pp vs UTF-8 BPE, **+26.7pp on classifiers**) — matching Google's 8B Gemma-4-E4B-it with **60x fewer params & 2.37x fewer tokens**.

**Tweet 4 (Shared Bilingual Proof + Chart 3: `results/charts/bilingual_supercompsyl_96k.png`):**
> "Cool, but does it hurt English in a shared vocab?"
>
> Tested head-to-head on a 160M Bilingual EN+MY model (`V = 98,304`, half of GPT-4o's 200k):
> - FLORES MY tokens: **0.954x self-EN / 0.989x Gemma-4 EN** (-32 FEWER English tokens too!)
> - FLORES MY BPB: **0.6096** (-0.041 vs UTF-8 BPE)
> - FLORES EN BPB: **1.7775** (vs 1.7783 — **zero English loss!**)
> - **>2.0x data/compute efficiency**: beats full-budget UTF-8 BPE using half the steps.

**Tweet 5 (Burmese "Soul" Breakthrough — E4B Offline GGUF + 12B Flagship + Chart 4: `results/charts/burmese_soul_breakthrough.png`):**
> Fixing tokenization is half the battle — frontier LLMs still reply to casual Yangon Burmese with 150-token robotic essays (`100%` literary slop; Vanilla Gemma-4-12B even falsely refused a midnight instant-noodle prompt as NSFW!).
>
> With **Reference-KL Spoken DPO** (`Myanmar-Soul-DPO-260`, zero forgetting!):
> - **Gemma-4-12B-Myanmar-Soul:** **83.0% Belebele-MY** (+31pp > Qwen3-4B!), **95.5% Belebele-EN**, **100% held-out DPO-20 raw**, **100% 1-line Yangon Soul**, **-83.5% output tokens** (`148 -> 24 tok`)!
> - **Gemma-4-E4B-Myanmar-Soul-v2:** 0 hallucinations + **5.33 GB `Q4_K_M` offline GGUF** for iPhone / laptops!
> - **Spoken-Boosted Zero-Resize Gemma-4 (`+6.1k`, 0 extra params):** **0.942x EN** on unseen Yangon chat!

**Tweet 6 (3-Line Drop-In Code + Verified GPU Kernel Speedup):**
> Zero dusty PDFs — 3-line PyTorch drop-in, verified **56.4x faster CompSyl training kernel** (`+10.4%` E2E on a 160M Transformer, `+6.6%` at Gemma-4 262k vocab, `max_grad_diff = 3.55e-06`, **0.00% inference overhead**), 1-page spec (`docs/MYANSYL_SPEC.md`), and open benchmarks (`BLiMP-Myanmar-240` + `BLiMP-Spoken-120` + `Myanmar-Soul-DPO-260`).
>
> Repo (MIT): https://github.com/max2o69/burmese-tokopt

---

## 2. Hacker News — Show HN Post

**Title:**
> Show HN: MyanSyl + Compile-Away CompSyl – Beating English token parity (0.954x) for Burmese in a shared 96k vocab with 0% inference overhead

**Body:**
> Burmese speakers pay a 2.4x (Gemma 4) to 11.7x (Llama 3.3) token tax on modern LLMs. We built an MIT-licensed toolkit and ran controlled scaling experiments (65M -> 135M monolingual, 160M bilingual EN+MY, Zero-Resize Gemma-4 surgery, plus Reference-KL Spoken DPO on Gemma-4-E4B and Gemma-4-12B) to solve both the tokenization tax and robotic textbook Burmese output without slowing inference or hurting English.
>
> Key engineering ideas:
> 1. **MyanSyl (100% lossless bijection, 0/17,813 doc errors):** Decomposes NFC Myanmar syllables into 7 self-delimiting phonemic PUA slots (onset, aspirate, medial, vowel, coda, tone, Pali stack), eliminating 0xE1 0x80 UTF-8 tearing. Inside a single shared 98,304 EN+MY vocab, Free-Space MyanSyl BPE hits **0.954x self-EN** (0.989x Gemma-4 EN) while reducing English tokens by -32 vs standard UTF-8 BPE.
> 2. **Compile-Away CompSyl (0.00% runtime overhead):** Composes word embeddings from their Myanmar syllables + 7-slot phonemic features during training (solving rare-word and numeral-classifier starvation), then compiles to a plain `nn.Embedding(V, d)` (`max_err = 0.00e+00`). With sparse Burmese-only indexing + exact chain-rule `step_cache()` VJP across gradient accumulation micro-batches, embedding overhead drops **56.4x** (`max_grad_diff = 3.55e-06`): end-to-end 160M Transformer step time drops from 8.49s (3.08x, 9.38 GB) to **3.05s (1.10x, 5.75 GB)**, and scales to Gemma-4 `V = 262k` at just **+6.6% overhead** (where dense composition OOMs).
> 3. **Results:**
>    - 135M Monolingual (`V = 65k`): 0.5697 FLORES MY BPB (-0.045 vs flat), 91.67% BLiMP-MY-240 (+11.7pp vs UTF-8, +26.7pp on classifiers — matching 8B Gemma-4-E4B-it's 91.67%).
>    - 160M Bilingual EN+MY (`V = 98k`): 0.6096 MY BPB (-0.041), 1.7775 EN BPB (vs 1.7783 UTF-8 — zero English drop), 86.25% BLiMP-MY (+8.75pp), >2.0x data efficiency.
>    - Reference-KL Spoken Burmese DPO: **Gemma-4-12B-Myanmar-Soul** hits **83.0% Belebele-MY**, **95.5% Belebele-EN**, **100% held-out DPO-20 raw**, and **100% 1-line Yangon Soul** (`-83.5%` output tokens, `0%` literary slop); **Gemma-4-E4B-Myanmar-Soul-v2** exports to a live-verified 5.33 GB `Q4_K_M` offline GGUF.
>    - Honest negative results included: we document why post-hoc 1-T4 LoRA tokenizer transplant on tied-`lm_head` Gemma-4-E4B hits base-token inertia in free decoding, and why untethered ORPO drifts on semantics vs Reference-KL DPO.
>
> Code, 1-page spec (`docs/MYANSYL_SPEC.md`), and benchmarks: https://github.com/max2o69/burmese-tokopt

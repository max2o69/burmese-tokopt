# `Mymr-Jamo` ("Burmese Hangul") & Compile-Away `CompHangul` — 1-Page Engineering Spec

> **Audience:** Tokenizer & pretraining engineers (HuggingFace `tokenizers`, `tiktoken`, `SentencePiece`, PyTorch, TorchTitan, Megatron-LM, vLLM, llama.cpp).
> **License:** MIT (`https://github.com/max2o69/burmese-tokopt`).

---

## 1. Why Frontier Tokenizers Fail Burmese (`2.4×–11.7×` Tax)

1. **`0xE1 0x80` ByteLevel UTF-8 Tearing:** Every Myanmar codepoint (`U+1000..U+109F`) is 3 UTF-8 bytes sharing prefix `0xE1 0x80/0x81`. ByteLevel BPE wastes merges reconstructing partial UTF-8 lead bytes across syllable boundaries.
2. **Leading-Space Duplication:** English-centric ` ?[\p{L}\p{M}]+` splits duplicate `"word"` and `" word"` tokens even though Burmese uses spaces between *clauses/phrases*, not words.
3. **Rare-Word Starvation at Large Vocab:** Simply throwing `65k–96k` BPE slots at Burmese fixes token count (`~1.0×` EN) but collapses rare-word / Pali / classifier generalization unless tokens share sub-word Burmese syllable & phonemic geometry during pretraining.

---

## 2. `Mymr-Jamo` Bijection (`100.0000%` Lossless NFC Round-Trip)

`Mymr-Jamo` transforms NFC Myanmar Unicode (`U+1000..U+109F`) into a **self-delimiting, single-codepoint-per-feature** Private Use Area stream (`U+E001..U+E0A9`, 169 symbols + escape `U+E000`) analogous to Korean Hangul Jamo — then runs standard Rust/SentencePiece BPE cleanly over it.

### Canonical 7-Slot Burmese Syllable Decomposition
Each Burmese syllable parses into up to 7 phonemic slots emitted in **strictly disjoint codepoint bands** (making every syllable boundary 100% self-delimiting without separator tokens!):

| Order | Slot | Codepoint Range | Size | Linguistic Content |
|---:|---|---|---:|---|
| 1 | **Onset** | `U+E001..U+E01B` | 27 | Base consonant family (maps aspirated pairs `ခ→က+asp`, `ဖ→ပ+asp`, etc.) |
| 2 | **Aspirate** | `U+E01C..U+E01F` | 4 | `plain` (implicit), `stop_asp`, `ha_hto` (`ှ`), `kinzi/other` |
| 3 | **Medial** | `U+E020..U+E02F` | 16 | `ျ`, `ြ`, `ွ`, `ျွ`, `ြွ` and canonical combinations |
| 4 | **Vowel** | `U+E030..U+E055` | 38 | Exact Myanmar vowel signs (`ာ`, `ါ`, `ိ`, `ီ`, `ု`, `ူ`, `ေ`, `ဲ`, `ော`, `ေါ`, `ို`, etc.) |
| 5 | **Coda** | `U+E056..U+E07A` | 37 | Asat-killed finals (`က်`, `င်`, `စ်`, `ည်`, `တ်`, `န်`, `ပ်`, `မ်`, `ယ်`, `ံ`, etc.) |
| 6 | **Tone** | `U+E07B..U+E07F` | 5 | `level` (implicit), `creaky` (`့`), `heavy` (`း`), orthographic variants |
| 7 | **Stack / Virama** | `U+E080..U+E0A9` | 42 | Pali/Sanskrit stacked subjoined consonants (`္` + C2) & kinzi |
| Esc | **Escape** | `U+E000` + char | 1 | Escapes any rare irregular Myanmar cluster or literal PUA input (`100%` lossless) |

- **Exact Reference Implementation:** [`src/burmese_tokopt/mymr_jamo.py`](../src/burmese_tokopt/mymr_jamo.py) (~260 LOC, zero external deps).
- **Verified Losslessness:** `0 / 17,813` docs (`42.67M` pure-Unicode Myanmar chars) round-trip errors.

### Recommended Pre-Tokenizer Regex (Bilingual Shared Vocab)
```regex
(?:[\uE001-\uE0A9]+ ?)+[။၊]? ?|\uE000.|(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
```
- **Why this works:** Standard GPT-4/Qwen3 regex handles English/code/CJK untouched while Burmese runs in `U+E001..U+E0A9` naturally merge across Burmese phrase spaces whenever cross-space collocations beat within-chunk merges.
- **Measured Fertility (`V = 98,304`, shared 50/50 info EN+MY):** `46,940` MY tokens vs `49,221` EN tokens (**`0.954×` self-EN, `0.989×` Gemma-4 EN, `1.000×` GPT-4o EN**, `-32` fewer EN tokens than UTF-8 BPE!).

---

## 3. Compile-Away `CompHangul` Embedding (`0.00%` Inference Overhead)

During pretraining, every Burmese vocabulary token $w$ (containing $k_w \le 12$ parsed Burmese syllables $s_{w,1}, \dots, s_{w,k_w}$ and 4 binary phrase/punctuation flags $f_w \in \{0,1\}^4$) composes its row in the embedding matrix $E \in \mathbb{R}^{V \times d}$ as:

$$E_{\text{syl\_full}}[s] = E_{\text{syl}}[s] + \sum_{r=1}^{7} E_{\text{jamo}, r}[\text{slot}_r(s)]$$

$$E[w] = \frac{1}{\sqrt{k_w}} \sum_{i=1}^{k_w} \Big( E_{\text{syl\_full}}[s_{w,i}] \odot (1 + g_i) + b_i \Big) + f_w W_f + E_{\text{lex}}[w]$$

Non-Burmese rows (English, code, CJK, specials) stay pure $E[w] = E_{\text{lex}}[w]$.

### Fast Training Kernel (Exact Chain-Rule VJP + Sparse Burmese-Only Scan)
1. **Sparse-Per-Position Composition:** Only touches the $N_{\text{my}}$ Burmese rows and only active syllable positions (`O(sum_w k_w)` instead of `O(V · K_max)` — `7×–20×` fewer ops on `96k–262k` multilingual vocabs!).
2. **Exact `step_cache()` VJP for Tied `embed_tokens == lm_head`:** Materialize $W$ once per optimizer step as a detached leaf (`requires_grad=True`), run all $G$ gradient-accumulation micro-batches at flat `nn.Embedding` speed, then backprop `comp_my.backward(W.grad[my_tok_ids])` ONCE at step end ($\sum_m (\partial W/\partial\theta)^\top g_m = (\partial W/\partial\theta)^\top \sum_m g_m$ — mathematically exact, AMP `GradScaler`-compatible, `G×` faster!).
3. **Untied Active-Subset `forward(input_ids)`:** Only composes unique Burmese IDs present in the current batch (`~500` rows instead of `V`).
4. **Compile-Away Deployment:** After training, materialize `W = embed.compute_weight_matrix().detach()` into a standard `nn.Embedding(V, d)` (`max_err = 0.00e+00`, **`0.00%` runtime overhead** in vLLM / llama.cpp / TensorRT-LLM / HF `transformers`!).

### Verified Tesla T4 GPU Kernel Benchmark (`results/v9_comphangul_kernel_bench.json`, `d = 768`, `grad_acc = 16`)

| Benchmark | Flat `nn.Embedding` | Legacy Dense `CompHangul` | **Fast Sparse + `step_cache()`** | Speedup / VRAM |
|---|---:|---:|---:|---|
| Isolated `V = 98,304` (50% MY) | `640.8 ms` (`1.92 GB`) | `6,136.8 ms` (`9.58×`, `6.47 GB`) | **`738.2 ms` (`1.152×`, `3.21 GB`)** | **`56.4×` faster overhead**, `max_grad_diff = 3.55e-06` |
| Isolated `V = 262,144` (Gemma-4 scale) | `1,873.8 ms` (`4.96 GB`) | **`OOM` (`> 14.56 GB`)** | **`1,997.6 ms` (`1.066×`, `5.77 GB`)** | **Only `+6.6%` at 262k** (untied: `258.4 ms`) |
| **Full E2E `160M` 12L Transformer (`fp16`)** | `2.761 s/st` (`5.40 GB`) | `8.493 s/st` (`3.08×`, `9.38 GB`) | **`3.049 s/st` (`1.104×`, `5.75 GB`)** | **`2.79×` faster E2E**, **`-3.63 GB` VRAM**, **`+10.4%` step cost** (`+5.6%` net vs UTF-8 BPE!) |

---

## 4. 3-Line PyTorch Integration

```python
import burmese_tokopt as btok

tok = btok.train_mymr_jamo_tokenizer(docs, vocab_size=98304, mode="bilingual_freespace")
emb = btok.CompHangulEmbedding.from_tokenizer(tok, d_model=768, max_syllables=12)

with emb.step_cache():  # Exact chain-rule VJP across grad_accum micro-batches
    for x, y in micro_batches:
        w = emb.compute_weight_matrix()  # Share across input embed & tied lm_head
        ...

# At export: zero custom code needed in inference engines!
flat_embedding = emb.compile_to_flat_embedding()  # plain nn.Embedding(98304, 768)
```

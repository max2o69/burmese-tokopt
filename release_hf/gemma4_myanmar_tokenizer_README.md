---
language:
  - my
  - en
license: mit
tags:
  - burmese
  - myanmar
  - gemma4
  - tokenizer
  - zero-resize
  - superbpe
base_model: google/gemma-4-E4B-it
---

# `gemma-4-myanmar-zero-resize-tokenizer`

**Zero-Resize Burmese Tokenizer Surgery for Google Gemma 4 (`V = 262,144` unchanged, `0` extra parameters, `-41.98%` Burmese tokens, `0/488` English regressions).**

Packs `+6,127` clean, UTF-8-atomic Burmese word and cross-space tokens (keeping Myanmar digits `၀..၉` atomic for math) directly into Gemma 4's pre-allocated unused vocabulary slots (`<unused100>..<unused6226>`).

## Verified FLORES-200 Parallel Benchmark (488 Passages)

| Metric | Vanilla Gemma 4 (`262k`) | Zero-Resize Gemma-4-Myanmar (`262k`) | Delta |
|---|---:|---:|---:|
| Vocab Size / Extra Params | `262,144` / `0` | **`262,144` / `0`** | **Zero resize** |
| FLORES-200 Burmese Tokens | `114,678` (`2.416×` EN) | **`66,531` (`1.402×` EN)** | **`-41.98%`** |
| FLORES-200 Burmese Bytes / Token | `7.13` | **`12.28`** | **`+72.2%` (`1.72×`)** |
| English Regressions (488 passages) | `0 / 488` | **`0 / 488`** | **Bit-exact EN** |
| Burmese Round-Trip Errors (NFC) | `0 / 488` | **`0 / 488`** | **100% lossless** |
| Spoken Yangon Chat (`60` triplets) | `1,371` (`1.613×` EN) | **`964` (`1.134×` EN)** | **`-29.7%`** |

## Usage

```python
from tokenizers import Tokenizer

tok = Tokenizer.from_file("tokenizer.json")
ids = tok.encode("မြန်မာနိုင်ငံတော်ဗဟိုဘဏ်သည် ညွှန်ကြားချက်အသစ် ထုတ်ပြန်ခဲ့သည်။").ids
print(len(ids))  # ~42% fewer tokens than vanilla Gemma 4!
```

> **Note:** This tokenizer modifies `<unused100>..<unused6226>`. To generate with an existing Gemma 4 checkpoint, initialize those 6,127 rows using compositional subword averaging (`src/burmese_tokopt/gemma4_comphangul.py`) and run continued pretraining / LoRA adaptation.

## Source & Full Benchmarks
- GitHub: https://github.com/max2o69/burmese-tokopt
- License: MIT

# Win 3: 40-Item Burmese Minimal-Pair Challenge Audit (`NLLB-200-distilled-600M`)

Executed on Google Colab CPU (`PyTorch 2.14.1+cpu`, `facebook/nllb-200-distilled-600M`, **0.01 compute units**, commit `c3bb3f7`).

## Aggregate Results — `o200k_base` (GPT-4o / GPT-5)

| Strategy | Orig Tok | Comp Tok | Savings | Entity Survival | Polarity Check | Shan/Mon Guard |
| :--- | ---: | ---: | ---: | ---: | :---: | :---: |
| `original` | 1,633 | 1,633 | 0.0% | 40/57 (70.2%)* | - | 2/2 |
| `exact_alias` | 1,633 | 1,620 | -0.8% | 40/57 (70.2%)* | - | 2/2 |
| `canonical_hygiene` | 1,633 | 1,608 | -1.5% | 57/57 (100.0%) | - | 2/2 |
| `canonical_alias` | 1,633 | 1,595 | -2.3% | 57/57 (100.0%) | - | 2/2 |
| `burglish_ascii` *(ref)* | 1,633 | 1,234 | -24.4% | 4/57 (7.0%) | - | 0/2 |
| `selective_hybrid` | 1,633 | 939 | **-42.5%** | **54/57 (94.7%)** | **7/7** | **2/2** |
| `selective_alias` | 1,633 | 933 | **-42.9%** | **54/57 (94.7%)** | **7/7** | **2/2** |
| `full_mt_pivot` | 1,633 | 631 | -61.4% | 6/57 (10.5%) | 7/7 | 2/2 |

*\*`must_preserve` uses canonical ASCII digits (e.g., `2026 ခုနှစ်`), which match post-canonicalization.*

## Aggregate Results — `cl100k_base` (GPT-4 / Llama-3-tier)

| Strategy | Orig Tok | Comp Tok | Savings | Entity Survival | Polarity Check | Shan/Mon Guard |
| :--- | ---: | ---: | ---: | ---: | :---: | :---: |
| `original` | 5,690 | 5,690 | 0.0% | 40/57 (70.2%) | - | 2/2 |
| `canonical_alias` | 5,690 | 5,373 | -5.6% | 57/57 (100.0%) | - | 2/2 |
| `selective_hybrid` | 5,690 | 2,108 | **-63.0%** | **54/57 (94.7%)** | **7/7** | **2/2** |
| `selective_alias` | 5,690 | 1,991 | **-65.0%** | **54/57 (94.7%)** | **7/7** | **2/2** |
| `full_mt_pivot` | 5,690 | 705 | -87.6% | 6/57 (10.5%) | 7/7 | 2/2 |

## Per-Category Savings on `o200k_base`

| Category | `canonical_alias` | `selective_hybrid` | `selective_alias` | `full_mt_pivot` |
| :--- | ---: | ---: | ---: | ---: |
| `zawgyi_noise` | -6.2% | -70.0% | -70.0% | -70.0% |
| `pali_stacked` | 0.0% | -58.3% | -58.3% | -68.9% |
| `diglossia_register` | 0.0% | -57.4% | -57.4% | -61.1% |
| `code_switched` | 0.0% | -56.5% | -56.5% | -56.5% |
| `negation` | -1.6% | -50.2% | -50.2% | -65.8% |
| `kinship` | 0.0% | -46.6% | -46.6% | -58.9% |
| `digits_currency` | -5.5% | -45.5% | -45.5% | -59.5% |
| `repeated_entity` | -6.3% | -40.5% | -43.0% | -70.0% |
| `quotes_ids` | 0.0% | -29.6% | -29.6% | -54.6% |
| `entity_honorific` | -0.7% | -28.6% | -28.6% | -67.7% |
| `cousin_script_guard` (Shan/Mon) | 0.0% | **0.0% (preserved)** | **0.0% (preserved)** | **0.0% (preserved)** |

## Real Hallucinations Caught by the Challenge Set
- `neg_01a` (`full_mt_pivot`): turned **`ဦးသိန်းဇော်`** into **"Aung San Suu Kyi"** (`The agreement was signed on 10 January 2026 by Aung San Suu Kyi.`).
- `neg_01b` (`full_mt_pivot`): completely deleted **`ဦးသိန်းဇော်`** (`The agreement was not signed on 10 January 2026.`).
- `ent_01a` (`full_mt_pivot`): turned **`မောင်အောင်`** into **"Mnangagwa"**.
- `num_01a`/`num_01b` (`full_mt_pivot`): turned **`ကိုကျော်ဇင်`** into **"Kwon Jin"**.

## Bugs Caught & Fixed Post-Audit
The audit caught 3/57 misses in `spans.py` (`ent_03b` `ကျန်းမာရေးဝန်ကြီးဌာန` and `num_01a/b` `ကိုကျော်ဇင်`) caused by bare single-consonant case marker `က` matching before medial `ျ` (`\u103b`). Fixed with negative lookahead `(?![\u102B-\u103E])`, verified at **57/57 (100.0%)** in `tests/test_challenge.py`.

---
language:
  - my
  - en
license: mit
task_categories:
  - text-classification
  - text-generation
tags:
  - burmese
  - myanmar
  - blimp
  - linguistic-benchmark
  - spoken-burmese
  - myanglish
pretty_name: BLiMP-Myanmar & Spoken Yangon Burmese Benchmark Suite
---

# `BLiMP-Myanmar` & Spoken Yangon Burmese Benchmark Suite

Open-source linguistic minimal-pair & diglossia benchmarks for evaluating whether an LLM truly understands **Burmese phonology, grammar, numeral classifiers, and natural spoken Yangon "soul"** — not just translated news prose.

## Included Datasets

| File | Examples | What It Tests |
|---|---:|---|
| `blimp_myanmar_240.jsonl` | `240` minimal pairs | Native-audited Burmese grammar & phonology across 4 equal 60-pair categories: `aspiration_causative` (e.g., `ကျ` vs `ချ`), `creaky_possessive_sandhi`, `classifier_semantics` (`အုပ်`/`ကောင်`/`စီး`/`ယောက်`), and `phonemic_orthographic_traps` |
| `blimp_myanmar_spoken_60.jsonl` | `60` minimal pairs | Spoken Yangon register & "soul" across 5 categories: `register_clash` (casual `ငါ/နင်` vs stiff `တွင်/ပါသည်`), `pronoun_consistency`, `spoken_mood_particles` (`နော်/လေ/စမ်း/လဲ/လား`), `spoken_tense_negation` (`မ...ဘူး/နဲ့`), and `natural_myanglish_idiom` |
| `blimp_myanmar_spoken_120.jsonl` | `120` minimal pairs | Expanded 6-category spoken benchmark adding `anti_ai_slop_concision` (20 pairs × 6 equal categories) |
| `myanmar_soul_dpo_120.jsonl` / `200` / `260` | `120` / `200` / `260` pairs | Contrastive spoken Yangon Burmese DPO pairs (`soul_101..120` held-out; `200` adds practical spoken Q&A + hard semantic-slip negatives; `260` adds `+30` kinship-role symmetry & `+30` Yangon idiom pairs with zero live-eval leak) |
| `spoken_burmese_chat_60.jsonl` | `60` parallel triplets | Parallel English, Formal Literary Burmese, and Natural Spoken Yangon Burmese (+ Myanglish) chat turns for measuring the **Diglossia Token Tax** (`-34.9%` chars, `-32%` to `-39%` frontier tokens) |

## Reference Baseline Scores on `BLiMP-Myanmar-240`

| Model | Params | FLORES MY / EN | `BLiMP-MY-240` | `asp` | `crk` | `clf` | `trp` |
|---|---:|---:|---:|---:|---:|---:|---:|
| Google `Gemma-4-E4B-it` (8B total) | `8,000M` | `2.416×` | `91.67%` | `90.0%` | `83.3%` | `95.0%` | `98.3%` |
| **Ours: `CompHangul-65k` (Monolingual)** | **`135M`** | **`1.019×`** | **`91.67%`** | `86.7%` | `93.3%` | `88.3%` | `98.3%` |
| **Ours: `SuperCompHangul-96k` (Bilingual EN+MY)** | **`158M`** | **`0.954×`** | **`86.25%`** | `91.7%` | `83.3%` | `71.7%` | `98.3%` |
| Bilingual UTF-8 BPE Control (`V = 98k`) | `158M` | `1.045×` | `77.50%` | `76.7%` | `80.0%` | `58.3%` | `95.0%` |

## Source & License
- Repository: https://github.com/max2o69/burmese-tokopt
- License: MIT (100% original pure-Unicode Myanmar data; zero Zawgyi)

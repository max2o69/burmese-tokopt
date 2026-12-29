"""v3 Stage 2b: Generate High-Signal Pure-Unicode Natural-Stop Qwen3-4B Rollouts.

Fixes all Stage 2 rollout flaws identified at p2=300:
  1. Filters ``clean_my_prose.jsonl`` with strict ``contains_zawgyi_residue`` (0% Zawgyi).
  2. Samples from fp16 Vanilla ``Qwen/Qwen3-4B`` using Qwen3's official recommended sampling
     (``temp=0.7, top_p=0.8, top_k=20`` for chat; ``temp=0.6, top_p=0.95, top_k=20`` for ``<think>``).
  3. **STRICT Natural-Stop Admission Gate (ZERO forced mid-list EOS truncation!)**:
     - Must emit genuine ``<|im_end|>`` or ``<|endoftext|>`` (``stopped=True``).
     - Must fit COMPLETELY inside ``S <= 448`` student tokens AND ``T <= 1856`` teacher tokens
       so tail ``</think>`` and ``<|im_end|>`` NEVER get clipped during Stage 3!
     - Must have 0% Zawgyi residue and low 4-gram repetition (``< 25%``).
  4. High-ROI 5-category curriculum targeting every Stage 3 benchmark:
     - ``my_chat`` (~150): Concise pure-Unicode Burmese chat, open Q&A, summaries, explanations.
     - ``my_qa`` (~100): Concise 1-sentence extractive Burmese QA (aligns Win 4 QA circuit).
     - ``my_mc`` (~90): Verified 4-way A/B/C/D Burmese passage MC from decontaminated prose
       (only kept when Vanilla Qwen3-4B predicts the ground-truth letter! Aligns Belebele-MY!).
     - ``my_think`` (~80): Concise 2-4 sentence ``<think>...</think>`` Burmese math/logic.
     - ``en_chat`` + ``en_think`` (~80): Complete EN chat/coding/``<think>`` anchors.

Runs in ~10-14 min on Colab T4 (~0.25 CU) and writes ``/content/v3_4b_work/rollouts_4b_v2.jsonl``.
"""

from __future__ import annotations

import gc
import importlib
import json
import random
import re
import subprocess
import sys
import tarfile
import time
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any


def _ensure_installed() -> Path:
    repo_dir = Path("/content/burmese-tokopt")
    if not repo_dir.exists():
        subprocess.run(
            ["git", "clone", "-q", "https://github.com/max2o69/burmese-tokopt.git", str(repo_dir)],
            check=True,
        )
    else:
        subprocess.run(["git", "-C", str(repo_dir), "fetch", "-q", "origin"], check=True)
        subprocess.run(["git", "-C", str(repo_dir), "reset", "--hard", "origin/main"], check=True)

    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", f"{repo_dir}[hf]", "accelerate", "jinja2"],
        check=True,
    )
    for p in (str(repo_dir / "src"), str(repo_dir / "scripts")):
        if p not in sys.path:
            sys.path.insert(0, p)
    importlib.invalidate_caches()
    return repo_dir


def _extract_bundle_if_needed(work_dir: Path) -> None:
    bundle = Path("/content/v3_stage2_bundle.tar.gz")
    if bundle.exists() and not (work_dir / "tokenizer_8k" / "tokenizer.json").exists():
        with tarfile.open(bundle, "r:gz") as tar:
            tar.extractall("/content")


def _extract_clean_sentences(doc: str, *, min_len: int = 35, max_len: int = 140) -> list[str]:
    parts = [s.strip() for s in re.split(r"[။\n]+", doc) if s.strip()]
    out: list[str] = []
    for p in parts:
        if min_len <= len(p) <= max_len and re.search(r"[\u1000-\u1021]", p):
            out.append(p + "။")
    return out


def _build_clean_prompt_suite(
    clean_my: list[str],
    en_docs: list[str],
    *,
    seed: int = 202612,
) -> list[dict[str, Any]]:
    """Build ~590 diverse pure-Unicode prompts with verified ground truth for MC items."""
    rng = random.Random(seed)
    prompts: list[dict[str, Any]] = []

    # 1. 45 diverse open-ended Burmese chat / general-knowledge prompts (distinct from eval prompts!)
    open_my_chat = [
        "ပုဂံရှေးဟောင်းယဉ်ကျေးမှုနယ်မြေအကြောင်း စာကြောင်း ၃ ကြောင်းဖြင့် အကျဉ်းချုပ် ရှင်းပြပါ။",
        "ဧရာဝတီမြစ်၏ အရေးပါပုံကို မြန်မာဘာသာဖြင့် တိုတိုရှင်းရှင်း ပြောပြပါ။",
        "မုန့်ဟင်းခါးချက်ပြုတ်ရာတွင် အဓိကပါဝင်ပစ္စည်း ၄ မျိုးကို ဖော်ပြပါ။",
        "သင်္ကြန်ပွဲတော်၏ အဓိပ္ပာယ်ကို စာကြောင်း ၃ ကြောင်းဖြင့် ရှင်းပြပါ။",
        "နေစွမ်းအင် (Solar Energy) အသုံးပြုခြင်း၏ အားသာချက် ၃ ချက်ကို ဖော်ပြပါ။",
        "ကွန်ပျူတာပရိုဂရမ်းမင်း (Programming) ဆိုသည်မှာ အဘယ်နည်း။ အတိုချုပ် ရှင်းပြပါ။",
        "အိပ်ရေးဝအောင် အိပ်စက်ခြင်း၏ ကျန်းမာရေးအကျိုးကျေးဇူး ၃ ချက်ကို ပြောပြပါ။",
        "မြန်မာနိုင်ငံ၏ အိမ်နီးချင်းနိုင်ငံများကို စာရင်းပြုစုဖော်ပြပါ။",
        "ငွေကြေးစုဆောင်းခြင်းအတွက် လက်တွေ့ကျသော နည်းလမ်း ၃ ခုကို အကြံပြုပါ။",
        "စာမေးပွဲအတွက် ထိရောက်စွာ လေ့လာပြင်ဆင်နည်း ၃ ချက်ကို ဖော်ပြပါ။",
        "အင်္ဂလိပ်ဘာသာစကား တိုးတက်စေရန် နေ့စဉ်လေ့ကျင့်နည်း ၃ ခုကို ရှင်းပြပါ။",
        "ပလတ်စတစ်အသုံးပြုမှု လျှော့ချခြင်းသည် ပတ်ဝန်းကျင်အတွက် အဘယ်ကြောင့် အရေးကြီးသနည်း။",
        "အစားအသောက် ဘေးကင်းလုံခြုံရေးအတွက် သတိပြုသင့်သော အချက် ၃ ချက်ကို ပြောပြပါ။",
        "မြန်မာ့ရိုးရာ ချင်းလုံးကစားနည်းအကြောင်း အတိုချုပ် မိတ်ဆက်ပေးပါ။",
        "အချိန်စီမံခန့်ခွဲမှု (Time Management) ကောင်းမွန်စေရန် အကြံပြုချက် ၃ ခု ပေးပါ။",
        "လက်ဖက်သုပ်ပြုလုပ်ရာတွင် ပါဝင်သော အဓိကပစ္စည်းများကို အတိုချုပ် ဖော်ပြပါ။",
        "ဉာဏ်ရည်တု (AI) နည်းပညာသည် နေ့စဉ်ဘဝကို မည်သို့ကူညီနေသနည်း။ စာကြောင်း ၃ ကြောင်းဖြင့် ဖြေပါ။",
        "သွားနှင့်ခံတွင်း ကျန်းမာရေးအတွက် နေ့စဉ်ဂရုစိုက်သင့်သော အချက် ၃ ချက်ကို ဖော်ပြပါ။",
        "အင်းလေးကန်၏ ထူးခြားချက်များကို စာကြောင်း ၃ ကြောင်းဖြင့် အကျဉ်းချုပ် ပြောပြပါ။",
        "မိုးကြိုးပစ်ချိန်တွင် ဘေးကင်းစေရန် လိုက်နာသင့်သော အချက် ၃ ချက်ကို ဖော်ပြပါ။",
        "ကော်ဖီနှင့် လက်ဖက်ရည်တို့၏ ကွာခြားချက်ကို အတိုချုပ် နှိုင်းယှဉ်ပြောပြပါ။",
        "ခရီးသွားရာတွင် ကြိုတင်ပြင်ဆင်သင့်သော အရေးကြီးပစ္စည်း ၄ မျိုးကို ဖော်ပြပါ။",
        "စိတ်ဖိစီးမှု လျှော့ချရန် လွယ်ကူသော နည်းလမ်း ၃ ခုကို မြန်မာဘာသာဖြင့် ပြောပြပါ။",
        "မီးဘေးအန္တရာယ် ကာကွယ်ရန် အိမ်တွင် သတိပြုသင့်သော အချက် ၃ ချက်ကို ဖော်ပြပါ။",
        "ကမ္ဘာကြီးပူနွေးလာမှု၏ အဓိကအကြောင်းရင်း ၂ ချက်ကို အတိုချုပ် ရှင်းပြပါ။",
        "လေ့ကျင့်ခန်း ပုံမှန်လုပ်ခြင်း၏ အကျိုးကျေးဇူး ၃ ချက်ကို စာကြောင်းတိုများဖြင့် ဖော်ပြပါ။",
        "မြန်မာ့ရိုးရာ သနပ်ခါး၏ အသုံးဝင်ပုံကို စာကြောင်း ၃ ကြောင်းဖြင့် ရှင်းပြပါ။",
        "အွန်လိုင်းမှ ဈေးဝယ်ရာတွင် လိမ်လည်မှုမခံရစေရန် သတိပြုရမည့် အချက် ၃ ချက်ကို ပြောပြပါ။",
        "စိုက်ပျိုးရေးတွင် သဘာဝမြေဩဇာ အသုံးပြုခြင်း၏ အကျိုးကျေးဇူးကို အတိုချုပ် ရှင်းပြပါ။",
        "ကလေးငယ်များ စာဖတ်ဝါသနာပါလာစေရန် မိဘများ မည်သို့ကူညီနိုင်သနည်း။",
        "သောက်ရေသန့် ရရှိရေးသည် လူ့ကျန်းမာရေးအတွက် အဘယ်ကြောင့် အရေးကြီးသနည်း။",
        "Python ပရိုဂရမ်းမင်းဘာသာစကား၏ အားသာချက် ၃ ချက်ကို မြန်မာဘာသာဖြင့် ရှင်းပြပါ။",
        "အစည်းအဝေးတစ်ခု ထိရောက်မှုရှိစေရန် လိုက်နာသင့်သော အချက် ၃ ချက်ကို ဖော်ပြပါ။",
        "မြန်မာနိုင်ငံရှိ ထင်ရှားသော တောင်တန်း ၃ ခုအကြောင်း အတိုချုပ် ပြောပြပါ။",
        "ရေကြီးရေလျှံမှု ဖြစ်ပွားချိန်တွင် သတိပြုလိုက်နာသင့်သော အချက် ၃ ချက်ကို ဖော်ပြပါ။",
        "အလုပ်အင်တာဗျူးအတွက် ပြင်ဆင်သင့်သော အချက် ၃ ချက်ကို တိုတိုရှင်းရှင်း ဖော်ပြပါ။",
        "ဗီတာမင် စီ (Vitamin C) ကြွယ်ဝသော သစ်သီး ၄ မျိုးနှင့် အကျိုးကျေးဇူးကို ပြောပြပါ။",
        "အိမ်တွင်းအပင်များ စိုက်ပျိုးခြင်း၏ အကျိုးကျေးဇူး ၃ ချက်ကို ဖော်ပြပါ။",
        "လမ်းဖြတ်ကူးရာတွင် ယာဉ်အန္တရာယ်ကင်းရှင်းစေရန် လိုက်နာရမည့် အချက် ၃ ချက်ကို ပြောပြပါ။",
        "ဒေတာဘေ့စ် (Database) ဆိုသည်မှာ အဘယ်နည်း။ ဥပမာတစ်ခုဖြင့် အတိုချုပ် ရှင်းပြပါ။",
        "စက်ဘီးစီးခြင်းသည် ကျန်းမာရေးနှင့် ပတ်ဝန်းကျင်အတွက် မည်သို့အကျိုးပြုသနည်း။",
        "မြန်မာ့လက်မှုပညာများထဲမှ ယွန်းထည်လုပ်ငန်းအကြောင်း စာကြောင်း ၃ ကြောင်းဖြင့် ရှင်းပြပါ။",
        "မိတ်ဆွေကောင်းတစ်ဦးတွင် ရှိသင့်သော အရည်အချင်း ၃ ချက်ကို ဖော်ပြပါ။",
        "ဖုန်းဘက်ထရီ သက်တမ်းရှည်စေရန် ဂရုစိုက်သင့်သော အချက် ၃ ချက်ကို ပြောပြပါ။",
        "ဂီတနားထောင်ခြင်းသည် စိတ်ကျန်းမာရေးကို မည်သို့အထောက်အကူပြုသနည်း။",
    ]
    for q in open_my_chat:
        prompts.append({"prompt": q, "think": False, "tag": "my_chat", "gold_letter": None})

    # 2. 135 grounded concise Burmese summaries / explanations / translations (short 240-340 char snippets!)
    chat_tpls = [
        "အောက်ပါစာပိုဒ်ကို မြန်မာဘာသာဖြင့် စာကြောင်း ၂ ကြောင်းဖြင့် အကျဉ်းချုပ် ရှင်းပြပါ။\n\n{s}",
        "အောက်ပါစာပိုဒ်မှ အရေးကြီးဆုံး အချက် ၂ ချက်ကို တိုတိုရှင်းရှင်း ဖော်ပြပါ။\n\n{s}",
        "အောက်ပါစာပိုဒ်၏ ဆိုလိုရင်းကို ရိုးရှင်းသော မြန်မာဘာသာဖြင့် ၁ ပိုဒ်တို ရှင်းပြပါ။\n\n{s}",
        "Translate the following Burmese paragraph into concise, accurate English (2 sentences max):\n\n{s}",
    ]
    for i in range(110):
        d = clean_my[(i * 19 + 7) % len(clean_my)]
        snip = d[:320].strip()
        cut = snip.rfind("။")
        if cut >= 120:
            snip = snip[: cut + 1]
        prompts.append({"prompt": chat_tpls[i % len(chat_tpls)].format(s=snip), "think": False, "tag": "my_chat", "gold_letter": None})
    for i in range(25):
        snip = en_docs[(i * 11 + 5) % len(en_docs)][:300].strip()
        prompts.append(
            {
                "prompt": f"Translate this short paragraph into natural, concise Burmese (2 sentences):\n\n{snip}",
                "think": False,
                "tag": "my_chat",
                "gold_letter": None,
            }
        )

    # 3. 130 Extractive 1-sentence Burmese QA prompts (directly matches Win 4 QA format!)
    qa_tpls = [
        "Context:\n{s}\n\nQuestion: ဤစာပိုဒ်တွင် အဓိကဖော်ပြထားသော အကြောင်းအရာ သို့မဟုတ် အဖြစ်အပျက်မှာ အဘယ်နည်း။\nAnswer concisely in 1 short Burmese sentence based strictly on the context.",
        "Context:\n{s}\n\nQuestion: စာပိုဒ်အရ အဓိကပါဝင်သူ၊ နေရာ သို့မဟုတ် အချိန်အချက်အလက်ကို ဖော်ပြပါ။\nAnswer concisely in 1 short Burmese sentence based strictly on the context.",
        "Context:\n{s}\n\nQuestion: အောက်ပါစာပိုဒ်အရ အဓိကအချက်တစ်ခုကို တိကျစွာ ထုတ်နုတ်ဖြေဆိုပါ။\nAnswer concisely in 1 short Burmese sentence based strictly on the context.",
    ]
    for i in range(130):
        d = clean_my[(i * 23 + 31) % len(clean_my)]
        snip = d[:340].strip()
        cut = snip.rfind("။")
        if cut >= 120:
            snip = snip[: cut + 1]
        prompts.append({"prompt": qa_tpls[i % len(qa_tpls)].format(s=snip), "think": False, "tag": "my_qa", "gold_letter": None})

    # 4. 130 Verified 4-way Burmese Passage MC items (directly aligns Belebele-MY reading-comprehension -> A/B/C/D!)
    # Extract clean sentences from unrelated decontaminated prose docs to build true-vs-3-distractors MC
    sent_pool: list[tuple[int, str]] = []
    for idx_d in range(0, min(len(clean_my), 4000), 3):
        sents = _extract_clean_sentences(clean_my[idx_d])
        if len(sents) >= 2:
            sent_pool.append((idx_d, sents[0]))
            if len(sent_pool) >= 600:
                break

    letters = ("A", "B", "C", "D")
    for i in range(130):
        d_idx = (i * 29 + 101) % len(clean_my)
        d = clean_my[d_idx]
        passage = d[:320].strip()
        cut = passage.rfind("။")
        if cut >= 120:
            passage = passage[: cut + 1]
        sents = _extract_clean_sentences(passage, min_len=24, max_len=110)
        if not sents:
            continue
        true_stmt = sents[rng.randrange(len(sents))]
        distractors: list[str] = []
        tries = 0
        while len(distractors) < 3 and tries < 30:
            tries += 1
            cand_idx, cand_s = sent_pool[rng.randrange(len(sent_pool))]
            if cand_idx != d_idx and cand_s not in distractors and cand_s != true_stmt:
                distractors.append(cand_s)
        if len(distractors) < 3:
            continue
        opts = [true_stmt] + distractors
        order = [0, 1, 2, 3]
        rng.shuffle(order)
        gold_letter = letters[order.index(0)]
        shuffled = [opts[k] for k in order]
        mc_prompt = (
            "Read the passage carefully and choose the single best option (A, B, C, or D) "
            "that is directly supported by the passage.\n\n"
            f"Passage: {passage}\n\n"
            "Question: အောက်ပါအဆိုပြုချက်များအနက် စာပိုဒ်တွင် တိုက်ရိုက်ပါဝင်သော အချက်မှာ မည်သည်နည်း။\n"
            f"A. {shuffled[0]}\nB. {shuffled[1]}\nC. {shuffled[2]}\nD. {shuffled[3]}\n\n"
            "Respond starting with 'The correct answer is <LETTER>.' followed by a 1-sentence Burmese explanation."
        )
        prompts.append({"prompt": mc_prompt, "think": False, "tag": "my_mc", "gold_letter": gold_letter})

    # 5. 110 concise Burmese <think> math/logic prompts (explicit brief reasoning so S<=448 & T<=1856!)
    for _ in range(110):
        a = rng.randint(12, 85)
        b = rng.randint(4, 28)
        c = rng.randint(2, 8)
        kind = rng.randint(0, 4)
        brief_hint = "Keep your <think> reasoning brief (2-4 short sentences), then give the final answer concisely in Burmese."
        if kind == 0:
            q = f"စာအုပ်တစ်အုပ်လျှင် {a * 100} ကျပ်ဖြစ်သည်။ စာအုပ် {c} အုပ်ဝယ်ပြီး {(a * c + b) * 100} ကျပ်ပေးလျှင် ပြန်အမ်းငွေ မည်မျှရမည်နည်း။ {brief_hint}"
        elif kind == 1:
            q = f"ကားတစ်စီးသည် တစ်နာရီ {a} ကီလိုမီတာနှုန်းဖြင့် {c} နာရီမောင်းပြီး နောက်ထပ် {b} ကီလိုမီတာ ဆက်မောင်းသည်။ စုစုပေါင်း ခရီးအကွာအဝေး မည်မျှနည်း။ {brief_hint}"
        elif kind == 2:
            q = f"အတန်းတစ်တန်းတွင် ကျောင်းသားစုစုပေါင်း {a + b} ဦးရှိပြီး ကျောင်းသူ {a} ဦးရှိသည်။ ကျောင်းသားယောက်ျားလေး မည်မျှရှိသနည်း။ {brief_hint}"
        elif kind == 3:
            q = f"သစ်သီးတောင်းတွင် ပန်းသီး {a} လုံးနှင့် လိမ္မော်သီး {b} လုံးရှိသည်။ ပန်းသီး {c} လုံးစားလိုက်လျှင် တောင်းထဲတွင် သစ်သီးစုစုပေါင်း မည်မျှကျန်မည်နည်း။ {brief_hint}"
        else:
            q = f"မောင်မောင်သည် တစ်နေ့လျှင် စာမျက်နှာ {b} မျက်နှာဖတ်သည်။ {c} ရက်အတွင်း စာမျက်နှာ စုစုပေါင်း မည်မျှဖတ်ပြီးမည်နည်း။ {brief_hint}"
        prompts.append({"prompt": q, "think": True, "tag": "my_think", "gold_letter": None})

    # 6. 95 concise English chat / coding / <think> anchors (S<=448, T<=1856)
    for i in range(55):
        snip = en_docs[(i * 7 + 13) % len(en_docs)][:360].strip()
        prompts.append(
            {
                "prompt": f"Summarize the key point of this paragraph in 2 concise sentences:\n\n{snip}",
                "think": False,
                "tag": "en_chat",
                "gold_letter": None,
            }
        )
    for _ in range(40):
        x, y, z = rng.randint(12, 85), rng.randint(4, 25), rng.randint(2, 9)
        prompts.append(
            {
                "prompt": (
                    f"A shop sells notebooks at ${x} each. Buying {z} notebooks gives a ${y} discount. "
                    "What is the total cost? Keep your <think> reasoning to 2-3 short lines, then answer concisely."
                ),
                "think": True,
                "tag": "en_think",
                "gold_letter": None,
            }
        )

    return prompts


def main() -> None:
    base_model_id = "Qwen/Qwen3-4B"
    work_dir = Path("/content/v3_4b_work")
    work_dir.mkdir(parents=True, exist_ok=True)
    _ensure_installed()
    _extract_bundle_if_needed(work_dir)

    import torch
    from huggingface_hub import hf_hub_download
    from run_v3_stage2_4b_rollouts import _format_qwen3_chat, _ngram_repetition_rate
    from tokenizers import Tokenizer
    from transformers import AutoModelForCausalLM

    from burmese_tokopt.corpus_cleaner import contains_zawgyi_residue

    assert torch.cuda.is_available(), "Requires CUDA GPU."
    cc_major, _ = torch.cuda.get_device_capability(0)
    eval_dtype = torch.bfloat16 if (cc_major >= 8 and torch.cuda.is_bf16_supported()) else torch.float16

    raw_my = [
        json.loads(line)["text"]
        for line in (work_dir / "clean_my_prose.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    clean_my = [d for d in raw_my if not contains_zawgyi_residue(d)]
    en_docs = [
        json.loads(line)["text"]
        for line in (work_dir / "clean_en_prose.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    print(f"Pure-Unicode MY prose: {len(clean_my)}/{len(raw_my)} | EN prose: {len(en_docs)}", flush=True)

    base_tok = Tokenizer.from_file(str(hf_hub_download(base_model_id, "tokenizer.json")))
    ext_tok = Tokenizer.from_file(str(work_dir / "tokenizer_8k" / "tokenizer.json"))
    eos_id = int(base_tok.token_to_id("<|endoftext|>"))
    im_end_id = int(base_tok.token_to_id("<|im_end|>"))

    prompts = _build_clean_prompt_suite(clean_my, en_docs)
    print(f"Prepared {len(prompts)} clean candidate prompts: {Counter(p['tag'] for p in prompts)}", flush=True)

    t0 = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(base_model_id, dtype=eval_dtype, device_map="cuda")
    model.eval()
    model.config.use_cache = True
    device = next(model.parameters()).device

    torch.manual_seed(202612)
    out_rows: list[dict[str, Any]] = []
    stats = Counter()
    batch_size = 12 if cc_major >= 8 else 10
    mc_letter_re = re.compile(r"The correct answer is\s+\*{0,2}([ABCD])\*{0,2}\b")

    for think_flag, max_new, temp, top_p in (
        (False, 360, 0.7, 0.8),
        (True, 420, 0.6, 0.95),
    ):
        group = [p for p in prompts if p["think"] == think_flag]
        for start in range(0, len(group), batch_size):
            batch = group[start : start + batch_size]
            formatted = [_format_qwen3_chat(it["prompt"], enable_thinking=think_flag) for it in batch]
            enc_list = [base_tok.encode(s, add_special_tokens=False).ids for s in formatted]
            max_len = max(len(x) for x in enc_list)

            in_ids = torch.full((len(batch), max_len), eos_id, dtype=torch.long, device=device)
            attn = torch.zeros((len(batch), max_len), dtype=torch.long, device=device)
            for r, ids in enumerate(enc_list):
                L = len(ids)
                in_ids[r, max_len - L :] = torch.tensor(ids, dtype=torch.long, device=device)
                attn[r, max_len - L :] = 1

            with torch.inference_mode():
                gen = model.generate(
                    input_ids=in_ids,
                    attention_mask=attn,
                    max_new_tokens=max_new,
                    do_sample=True,
                    temperature=temp,
                    top_p=top_p,
                    top_k=20,
                    pad_token_id=eos_id,
                    eos_token_id=[im_end_id, eos_id],
                )

            for r, (item, prefix_str) in enumerate(zip(batch, formatted, strict=True)):
                gen_ids = [int(x) for x in gen[r, max_len:].tolist()]
                stopped = False
                clean_ids: list[int] = []
                for gid in gen_ids:
                    if gid in (im_end_id, eos_id):
                        stopped = True
                        break
                    clean_ids.append(gid)
                if not stopped:
                    stats["drop_no_stop"] += 1
                    continue

                gen_txt = unicodedata.normalize("NFC", base_tok.decode(clean_ids, skip_special_tokens=False)).strip()
                if len(gen_txt) < 12:
                    stats["drop_short"] += 1
                    continue
                if contains_zawgyi_residue(gen_txt):
                    stats["drop_zawgyi"] += 1
                    continue
                if think_flag:
                    if "</think>" not in gen_txt:
                        stats["drop_no_close_think"] += 1
                        continue
                    final_ans = gen_txt.split("</think>", 1)[1].strip()
                    if len(final_ans) < 6:
                        stats["drop_empty_think_ans"] += 1
                        continue
                if item["tag"] == "my_mc" and item["gold_letter"]:
                    m = mc_letter_re.search(gen_txt)
                    if not m or m.group(1) != item["gold_letter"]:
                        stats["drop_wrong_mc"] += 1
                        continue
                if item["tag"].startswith("my_") and _ngram_repetition_rate(gen_txt, n=4) >= 25.0:
                    stats["drop_rep"] += 1
                    continue

                full_text = unicodedata.normalize("NFC", prefix_str + gen_txt + "<|im_end|>")
                s_len = len(ext_tok.encode(full_text, add_special_tokens=False).ids)
                t_len = len(base_tok.encode(full_text, add_special_tokens=False).ids)
                if s_len > 448 or t_len > 1856:
                    stats["drop_too_long"] += 1
                    continue

                stats[f"kept_{item['tag']}"] += 1
                out_rows.append(
                    {
                        "tag": item["tag"],
                        "text": full_text,
                        "s_len": s_len,
                        "t_len": t_len,
                    }
                )

            if (start // batch_size) % 8 == 0 or start + batch_size >= len(group):
                print(
                    f"  [Rollouts v2 think={think_flag}] {min(start + batch_size, len(group))}/{len(group)} | "
                    f"kept={len(out_rows)} | {time.perf_counter()-t0:.1f}s | {dict(stats)}",
                    flush=True,
                )

    out_path = work_dir / "rollouts_4b_v2.jsonl"
    out_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in out_rows),
        encoding="utf-8",
    )
    print(
        f"Saved {len(out_rows)} pure-Unicode natural-stop rollouts to {out_path} "
        f"in {time.perf_counter()-t0:.1f}s | breakdown={Counter(r['tag'] for r in out_rows)}",
        flush=True,
    )

    del model
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

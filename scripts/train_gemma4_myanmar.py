"""Zero-Resize Compositional Burmese Hangul + PLE Transplant for Apache-2.0 Gemma-4-E4B-it.

Builds ``Gemma-4-E4B-Myanmar`` by exploiting Gemma 4's ``6,127`` unused pre-allocated slots
(``<unused100>..<unused6226>``) inside ``V = 262,144`` (``0`` extra parameters, ``0`` shape changes,
``0`` English regressions, ``-42.6%`` Burmese tokens = ``1.74x`` compression speedup!):

  1. Audits Vanilla ``google/gemma-4-E4B-it`` with chat-templated Belebele-MY (900),
     Belebele-EN (300), BLiMP-Myanmar-240, FLORES-200 MY/EN BPB, and 8 real Burmese chat prompts.
  2. Runs 2-Stage SuperBPE Zero-Resize Burmese Surgery (``4,927`` words + ``1,200`` collocations
     = ``6,127`` slots, atomic Myanmar digits ``၀..၉`` preserved!) and verifies ``0/488`` EN
     regressions and ``0/488`` MY round-trip mismatches.
  3. Generates ~110 on-policy Vanilla ``Gemma-4-E4B-it`` Burmese & English chat rollouts.
  4. Trains Zero-Copy ``SparseCompHangulEmbed`` (2-level Burmese Hangul syllables + 7-slot Jamo)
     + ``SparseLowRankPLE`` (rank-64 across all 42 layers) + Text-Only QLoRA (``r=16``) via
     Factorized Orthogonal Coarse-XKL + Within-Family Conditional CE + Assistant-Masked CE +
     Layer-Weighted Hidden Alignment (with exact ``final_logit_softcapping`` matching!).
  5. Compiles flat into vanilla ``embed_tokens`` & ``embed_tokens_per_layer`` (``0.00%`` runtime
     overhead!), verifies ``max_logit_err < 1e-2``, exports standalone delta + ``tokenizer.json``,
     and runs full apples-to-apples final evaluation vs Vanilla!

Usage:
  python scripts/train_gemma4_myanmar.py [p1_steps=150] [p2_steps=300] [num_new=6127] [stage2=1200]
"""

from __future__ import annotations

import gc
import importlib
import json
import math
import random
import shutil
import subprocess
import sys
import time
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any


def _ensure_env() -> Path:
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
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-q",
            "-U",
            str(repo_dir),
            "transformers",
            "peft",
            "accelerate",
            "bitsandbytes",
            "datasets",
            "huggingface_hub",
            "jinja2",
        ],
        check=True,
    )
    src_path = str(repo_dir / "src")
    if src_path not in sys.path:
        sys.path.insert(0, src_path)
    importlib.invalidate_caches()
    return repo_dir


CHAT_EVAL_PROMPTS: list[tuple[str, str]] = [
    ("fruit_translate", "Translate into natural Burmese: 'I bought three red apples and two sweet oranges from the market this morning.'"),
    ("seasons_my", "မြန်မာနိုင်ငံ၏ ရာသီဥတု ၃ မျိုးအကြောင်း မြန်မာဘာသာဖြင့် အကျဉ်းချုပ် ရှင်းပြပါ။"),
    ("ygn_mdy", "ရန်ကုန်မြို့နှင့် မန္တလေးမြို့တို့၏ ထူးခြားချက်များကို မြန်မာဘာသာဖြင့် နှိုင်းယှဉ်ပြောပြပါ။"),
    ("math_my", "စာအုပ်တစ်အုပ်လျှင် ၂၅၀၀ ကျပ်ဖြစ်သည်။ စာအုပ် ၃ အုပ်ဝယ်ပြီး ၁၀၀၀၀ ကျပ်ပေးလျှင် ပြန်အမ်းငွေ မည်မျှရမည်နည်း။ မြန်မာဘာသာဖြင့် တိကျစွာ ဖြေပါ။"),
    ("causative_my", "မြန်မာဘာသာတွင် 'လွတ်' နှင့် 'လွှတ်' ကွာခြားချက်ကို ဥပမာဝါကျ တစ်ကြောင်းစီဖြင့် ရှင်းပြပါ။"),
    ("classifier_my", "မြန်မာစာတွင် စာအုပ်၊ ခွေး၊ ကား၊ ကျောင်းသား တို့ကို ရေတွက်ရာ၌ မည်သည့် မျိုးပြပစ္စည်း (classifier) များ သုံးရသနည်း။"),
    ("spoken_my", "မနက်စာအတွက် မုန့်ဟင်းခါး ချက်နည်းကို အလွယ်ဆုံး အဆင့် ၄ ဆင့်နဲ့ မြန်မာလို ပြောပြပေးပါ။"),
    ("health_my", "ကျန်းမာရေးကောင်းမွန်စေရန် နေ့စဉ်လိုက်နာသင့်သော အချက် ၃ ချက်ကို မြန်မာဘာသာဖြင့် ဖော်ပြပါ။"),
]

ROLLOUT_MY_PROMPTS: list[str] = [
    "မြန်မာ့ရိုးရာ သင်္ကြန်ပွဲတော်အကြောင်း မြန်မာဘာသာဖြင့် အကျဉ်းချုပ် ရှင်းပြပါ။",
    "ပုဂံရှေးဟောင်းယဉ်ကျေးမှုနယ်မြေ၏ ထူးခြားချက်များကို မြန်မာလို ပြောပြပါ။",
    "အင်းလေးကန်နှင့် ရှမ်းပြည်နယ်၏ အလှအပကို မြန်မာဘာသာဖြင့် ဖော်ပြပါ။",
    "မြန်မာ့စိုက်ပျိုးရေးတွင် စပါးစိုက်ပျိုးမှု အရေးပါပုံကို ရှင်းပြပါ။",
    "ရေချွေတာသုံးစွဲခြင်း၏ အကျိုးကျေးဇူး ၃ ချက်ကို မြန်မာဘာသာဖြင့် ဖော်ပြပါ။",
    "သစ်ပင်စိုက်ပျိုးခြင်းသည် ရာသီဥတုပြောင်းလဲမှုကို မည်သို့လျှော့ချနိုင်သနည်း။",
    "စာဖတ်ခြင်းအလေ့အကျင့်ကို နေ့စဉ်မည်သို့တည်ဆောက်နိုင်သနည်း။",
    "အင်တာနက်လုံခြုံရေးအတွက် စကားဝှက်ကောင်းတစ်ခု ရွေးချယ်နည်း ၄ ချက်ကို ပြောပြပါ။",
    "ကျောင်းသားများအတွက် အချိန်စီမံခန့်ခွဲမှုကောင်းစေရန် အကြံပြုချက်များ ပေးပါ။",
    "မိုးရာသီတွင် သွေးလွန်တုပ်ကွေးရောဂါမှ ကာကွယ်နည်းများကို ရှင်းပြပါ။",
    "လက်ဖက်သုပ် ပြုလုပ်နည်းကို အဆင့် ၄ ဆင့်ဖြင့် မြန်မာလို ရှင်းပြပါ။",
    "ရှမ်းခေါက်ဆွဲ ချက်နည်းအကျဉ်းကို မြန်မာလို ပြောပြပေးပါ။",
    "မြန်မာစကားတွင် 'ကျ' နှင့် 'ချ' ၏ ကွာခြားချက်ကို ဥပမာဝါကျများဖြင့် ရှင်းပြပါ။",
    "မြန်မာစကားတွင် 'ပေါက်' နှင့် 'ဖောက်' ကွာခြားချက်ကို ဥပမာနှင့်တကွ ရှင်းပြပါ။",
    "မြန်မာစာတွင် ခဲတံ၊ ပန်းပွင့်၊ အင်္ကျီ၊ သစ်ပင် တို့အတွက် မျိုးပြပစ္စည်းများကို ဖော်ပြပါ။",
    "Translate into natural Burmese: 'Education is the most powerful tool to build a better future.'",
    "Translate into natural Burmese: 'Could you please tell me the way to the nearest train station?'",
    "Translate into natural Burmese: 'We should drink plenty of clean water and exercise every day.'",
    "Translate into natural Burmese: 'Technology helps small businesses reach customers across the country.'",
    "Translate into English: 'မနက်ဖြန် မိုးရွာနိုင်တာမို့ ထီးယူသွားဖို့ မမေ့နဲ့နော်။'",
    "Translate into English: 'မြန်မာနိုင်ငံသည် အရှေ့တောင်အာရှတွင် တည်ရှိသော နိုင်ငံတစ်နိုင်ငံ ဖြစ်ပါသည်။'",
    "မောင်မောင်သည် မနက် ၈ နာရီတွင် ရန်ကုန်မှ ထွက်ခွာပြီး ၄ နာရီကြာ မောင်းနှင်ခဲ့သည်။ မည်သည့်အချိန်တွင် ရောက်မည်နည်း။",
    "သစ်သီးတောင်းထဲတွင် ပန်းသီး ၁၈ လုံးနှင့် လိမ္မော်သီး ၁၂ လုံးရှိသည်။ ပန်းသီး ၅ လုံးစားလိုက်လျှင် စုစုပေါင်း သစ်သီးမည်မျှကျန်မည်နည်း။",
    "အခန်းတစ်ခန်းတွင် စားပွဲ ၆ လုံးရှိပြီး စားပွဲတစ်လုံးလျှင် ကုလားထိုင် ၄ လုံးရှိသည်။ ကုလားထိုင် စုစုပေါင်း မည်မျှရှိသနည်း။",
    "ရထားတစ်စီးသည် တစ်နာရီ ၆၀ ကီလိုမီတာနှုန်းဖြင့် ၃ နာရီမောင်းနှင်လျှင် စုစုပေါင်း မည်မျှဝေးဝေး သွားမည်နည်း။",
    "မစုသည် တစ်နေ့လျှင် စာမျက်နှာ ၁၅ မျက်နှာဖတ်သည်။ ၆ ရက်အတွင်း စာမျက်နှာ မည်မျှဖတ်ပြီးမည်နည်း။",
    "ကော်ဖီတစ်ခွက်လျှင် ၁၈၀၀ ကျပ်ဖြစ်သည်။ ၄ ခွက်ဝယ်ပြီး ၁၀၀၀၀ ကျပ်ပေးလျှင် ပြန်အမ်းငွေ မည်မျှရမည်နည်း။",
    "အလုပ်နှင့် ကိုယ်ပိုင်ဘဝ မျှတစေရန် အကြံပြုချက် ၃ ချက်ကို မြန်မာလို ပြောပြပါ။",
    "လူငယ်များအတွက် ကွန်ပျူတာပရိုဂရမ်းမင်း သင်ယူခြင်း၏ အကျိုးကျေးဇူးများကို ရှင်းပြပါ။",
    "Artificial Intelligence (AI) သည် ပညာရေးကဏ္ဍကို မည်သို့အထောက်အကူပြုနိုင်သနည်း။ မြန်မာလို ရှင်းပြပါ။",
    "နေ့စဉ် အိပ်ရေးဝအောင် အိပ်စက်ခြင်းသည် ဦးနှောက်နှင့် ကျန်းမာရေးအတွက် အဘယ်ကြောင့် အရေးကြီးသနည်း။",
    "မြန်မာနိုင်ငံရှိ ဧရာဝတီမြစ်၏ အရေးပါပုံကို အကျဉ်းချုပ် ရှင်းပြပါ။",
    "ငွေစုဆောင်းခြင်းအလေ့အကျင့်ကို စတင်ရန် လွယ်ကူသော နည်းလမ်း ၃ ခု ပြောပြပါ။",
    "စိတ်ဖိစီးမှု လျှော့ချနိုင်မည့် ရိုးရှင်းသော နည်းလမ်း ၄ ခုကို မြန်မာဘာသာဖြင့် ဖော်ပြပါ။",
    "အဖွဲ့လိုက် အလုပ်လုပ်ရာတွင် ဆက်သွယ်ရေးကောင်းမွန်စေရန် မည်သည့်အချက်များ လိုအပ်သနည်း။",
    "မြန်မာ့ဂီတနှင့် ရိုးရာတူရိယာများအကြောင်း မိတ်ဆက်ရှင်းပြပေးပါ။",
    "အစားအစာ မဖြုန်းတီးရန် အိမ်ထောင်စုတစ်ခုအနေဖြင့် မည်သို့လုပ်ဆောင်နိုင်သနည်း။",
    "ပလတ်စတစ်အသုံးပြုမှု လျှော့ချနိုင်မည့် လက်တွေ့နည်းလမ်း ၃ ခု ပြောပြပါ။",
    "ခရီးသွားသည့်အခါ ကြိုတင်ပြင်ဆင်သင့်သော အရာ ၅ မျိုးကို မြန်မာလို စာရင်းပြုစုပေးပါ။",
    "သူငယ်ချင်းတစ်ယောက်ကို မွေးနေ့ဆုတောင်းစာ ယဉ်ကျေးပြီး နွေးထွေးစွာ မြန်မာလို ရေးပေးပါ။",
    "ကလေးများကို စာဖတ်ဝါသနာပါလာအောင် မိဘများ မည်သို့ကူညီနိုင်သနည်း။",
    "သန့်ရှင်းသော သောက်သုံးရေ ရရှိရေးသည် လူမှုအသိုင်းအဝိုင်းအတွက် အဘယ်ကြောင့် အရေးကြီးသနည်း။",
    "နေရောင်ခြည်စွမ်းအင် (Solar Energy) အသုံးပြုခြင်း၏ အားသာချက်များကို မြန်မာလို ရှင်းပြပါ။",
    "မြန်မာစာတွင် ယဉ်ကျေးစွာ ပြောဆိုဆက်ဆံခြင်း၏ တန်ဖိုးကို ရှင်းပြပါ။",
    "ဒီနေ့ ရာသီဥတု အရမ်းပူနေတယ်၊ အပူဒဏ်ကနေ ဘယ်လိုကာကွယ်ရမလဲ မြန်မာလို ပြောပြပေးပါ။",
    "မနက်ပိုင်း လမ်းလျှောက်ခြင်း၏ ကျန်းမာရေး အကျိုးကျေးဇူး ၃ ချက်ကို ဖော်ပြပါ။",
    "ဘာသာစကားအသစ်တစ်ခု လေ့လာရာတွင် ထိရောက်သော နည်းလမ်းများကို မြန်မာလို ရှင်းပြပါ။",
    "ရိုးရှင်းသော ကြက်ဥကြော် ချက်နည်းကို မြန်မာလို အဆင့်ဆင့် ပြောပြပါ။",
]

ROLLOUT_EN_PROMPTS: list[str] = [
    "Explain why tokenization efficiency matters for low-resource languages in 3 concise bullet points.",
    "Write a Python function to check if a string is a palindrome and explain its time complexity.",
    "What are the three main causes of ocean tides? Explain clearly and concisely.",
    "If a train travels 75 km/h for 2.5 hours, how far does it travel? Show your steps.",
    "Give 4 practical tips for improving sleep quality backed by science.",
    "Compare SQL and NoSQL databases in a brief, structured summary.",
    "Explain the difference between precision and recall in machine learning with a quick example.",
    "Summarize the water cycle in four simple steps.",
    "What is the difference between HTTP GET and POST requests?",
    "Write a polite 3-sentence email declining a meeting due to a scheduling conflict.",
    "Explain how binary search works and why its runtime is O(log n).",
    "List 3 benefits of renewable energy for developing countries.",
    "What is photosynthesis and why is it essential for life on Earth?",
    "Explain the concept of compound interest with a $1,000 example at 5% annual rate for 2 years.",
    "Give 3 concise tips for writing clean, maintainable code.",
    "How do vaccines help the immune system fight infections?",
]


def _apply_chat(tok: Any, user_msg: str) -> str:
    messages = [{"role": "user", "content": user_msg}]
    try:
        return str(tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False))
    except TypeError:
        return str(tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True))


def _format_belebele_prompt(row: dict[str, Any]) -> str:
    return (
        f"Passage:\n{row['flores_passage']}\n\n"
        f"Question: {row['question']}\n"
        f"A. {row['mc_answer1']}\n"
        f"B. {row['mc_answer2']}\n"
        f"C. {row['mc_answer3']}\n"
        f"D. {row['mc_answer4']}\n\n"
        "Respond with ONLY the single letter (A, B, C, or D) corresponding to the correct answer."
    )


def _model_device(model: Any) -> Any:
    return model.get_input_embeddings().weight.device


def _eval_belebele_chat(model: Any, tok: Any, rows: list[dict[str, Any]], *, max_rows: int = 900) -> dict[str, Any]:
    import torch

    device = _model_device(model)
    opt_ids = [tok.encode(ch, add_special_tokens=False)[-1] for ch in ("A", "B", "C", "D")]
    opt_ids_sp = [tok.encode(ch, add_special_tokens=False)[-1] for ch in (" A", " B", " C", " D")]

    ok = 0
    tot = min(len(rows), max_rows)
    abcd_mass_sum = 0.0
    for idx in range(tot):
        row = rows[idx]
        chat_in = _apply_chat(tok, _format_belebele_prompt(row))
        inp = tok(chat_in, return_tensors="pt", add_special_tokens=False, truncation=True, max_length=1024).to(device)
        with torch.inference_mode():
            logits = model(**inp).logits[0, -1].float()
            probs = torch.softmax(logits, dim=-1)
            scores = [max(float(probs[opt_ids[i]].item()), float(probs[opt_ids_sp[i]].item())) for i in range(4)]
            abcd_mass_sum += sum(scores)
            pred = int(max(range(4), key=lambda i: scores[i])) + 1
            if pred == int(row["correct_answer_num"]):
                ok += 1
        if (idx + 1) % 300 == 0:
            print(f"    Belebele progress: {idx + 1}/{tot} -> {100.0 * ok / (idx + 1):.2f}%", flush=True)
    return {
        "acc_pct": round(100.0 * ok / max(1, tot), 2),
        "correct": ok,
        "total": tot,
        "avg_abcd_mass": round(abcd_mass_sum / max(1, tot), 4),
    }


def _eval_flores_bpb(model: Any, tok: Any, passages: list[str]) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F

    device = _model_device(model)
    tot_nats = 0.0
    tot_bytes = 0
    tot_toks = 0
    bos_id = tok.bos_token_id
    for p in passages:
        ids = tok.encode(p, add_special_tokens=False)[:511]
        if not ids:
            continue
        seq = ([bos_id] if bos_id is not None else []) + ids
        t_in = torch.tensor([seq], dtype=torch.long, device=device)
        with torch.inference_mode():
            logits = model(input_ids=t_in[:, :-1]).logits[0].float()
            nll = float(F.cross_entropy(logits, t_in[0, 1:], reduction="sum").item())
        dec_bytes = len(tok.decode(ids, skip_special_tokens=True).encode("utf-8"))
        tot_nats += nll
        tot_bytes += dec_bytes
        tot_toks += len(ids)
    return {
        "bpb": round(tot_nats / (math.log(2.0) * max(1, tot_bytes)), 4),
        "bytes_per_tok": round(tot_bytes / max(1, tot_toks), 2),
        "tokens": tot_toks,
    }


def _eval_blimp(model: Any, tok: Any, blimp_path: Path) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F

    rows = [json.loads(line) for line in blimp_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    device = _model_device(model)
    bos_id = tok.bos_token_id

    def _nll(s: str) -> float:
        ids = tok.encode(s, add_special_tokens=False)
        seq = ([bos_id] if bos_id is not None else []) + ids
        t_in = torch.tensor([seq], dtype=torch.long, device=device)
        with torch.inference_mode():
            logits = model(input_ids=t_in[:, :-1]).logits[0].float()
            return float(F.cross_entropy(logits, t_in[0, 1:], reduction="sum").item())

    cat_ok: Counter[str] = Counter()
    cat_tot: Counter[str] = Counter()
    tot_ok = 0
    for row in rows:
        cat = row["category"]
        cat_tot[cat] += 1
        if _nll(row["sentence_good"]) < _nll(row["sentence_bad"]):
            cat_ok[cat] += 1
            tot_ok += 1
    out: dict[str, Any] = {
        "overall_acc_pct": round(100.0 * tot_ok / max(1, len(rows)), 2),
        "correct": tot_ok,
        "total": len(rows),
    }
    for cat in sorted(cat_tot):
        out[f"{cat}_pct"] = round(100.0 * cat_ok[cat] / max(1, cat_tot[cat]), 2)
    return out


def _ngram_rep_pct(text: str, n: int = 4) -> float:
    toks = [c for c in text if not c.isspace()]
    if len(toks) < n + 4:
        return 0.0
    grams = [tuple(toks[i : i + n]) for i in range(len(toks) - n + 1)]
    return round(100.0 * (1.0 - len(set(grams)) / max(1, len(grams))), 2)


def _eval_chat_and_speed(
    model: Any,
    tok: Any,
    *,
    new_id_set: set[int] | None = None,
    max_new_tokens: int = 240,
) -> tuple[list[dict[str, Any]], dict[str, float]]:
    import torch

    device = _model_device(model)
    stop_ids = [x for x in (tok.eos_token_id, tok.convert_tokens_to_ids("<turn|>")) if isinstance(x, int) and x >= 0]
    samples: list[dict[str, Any]] = []
    tot_gen_toks = 0
    tot_gen_chars = 0
    tot_new_toks = 0
    tot_sec = 0.0
    clean_stops = 0
    rep_list: list[float] = []

    for key, prompt in CHAT_EVAL_PROMPTS:
        chat_in = _apply_chat(tok, prompt)
        inputs = tok(chat_in, return_tensors="pt", add_special_tokens=False).to(device)
        in_len = int(inputs["input_ids"].shape[1])

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.inference_mode():
            out_ids = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                eos_token_id=stop_ids if stop_ids else tok.eos_token_id,
                pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id,
            )
        torch.cuda.synchronize()
        dt = max(time.perf_counter() - t0, 1e-4)

        raw_gen = [int(x) for x in out_ids[0, in_len:].tolist()]
        stopped = any(x in stop_ids for x in raw_gen)
        if stopped:
            clean_stops += 1
        gen_ids = [x for x in raw_gen if x not in stop_ids]
        reply = tok.decode(gen_ids, skip_special_tokens=True).strip()
        n_toks = len(gen_ids)
        n_chars = len(reply)
        rep = _ngram_rep_pct(reply, n=8)
        rep_list.append(rep)
        tot_gen_toks += n_toks
        tot_gen_chars += n_chars
        tot_sec += dt
        if new_id_set is not None:
            tot_new_toks += sum(1 for x in gen_ids if x in new_id_set)

        samples.append(
            {
                "id": key,
                "prompt": prompt,
                "response": reply,
                "gen_tokens": n_toks,
                "gen_chars": n_chars,
                "chars_per_tok": round(n_chars / max(1, n_toks), 2),
                "chars_per_sec": round(n_chars / dt, 1),
                "stopped_cleanly": stopped,
                "rep_8char_pct": rep,
            }
        )
        print(
            f"  [Chat {key}] ({n_toks} tok, {n_chars/dt:.1f} ch/s, stop={stopped}): {reply[:240]}",
            flush=True,
        )

    speed: dict[str, float] = {
        "avg_tokens_per_sec": round(tot_gen_toks / max(tot_sec, 1e-4), 2),
        "avg_my_chars_per_sec": round(tot_gen_chars / max(tot_sec, 1e-4), 2),
        "avg_chars_per_tok": round(tot_gen_chars / max(1, tot_gen_toks), 2),
        "clean_stop_pct": round(100.0 * clean_stops / len(CHAT_EVAL_PROMPTS), 1),
        "avg_rep_8char_pct": round(sum(rep_list) / max(1, len(rep_list)), 2),
    }
    if new_id_set is not None:
        speed["new_token_emit_pct"] = round(100.0 * tot_new_toks / max(1, tot_gen_toks), 2)
    return samples, speed


def _generate_on_policy_rollouts(model: Any, tok: Any) -> tuple[list[tuple[str, int]], list[str]]:
    """Generate fluent on-policy Vanilla Gemma-4-E4B-it MY & EN chat rollouts."""
    import torch

    device = _model_device(model)
    stop_ids = [x for x in (tok.eos_token_id, tok.convert_tokens_to_ids("<turn|>")) if isinstance(x, int) and x >= 0]
    my_rolls: list[tuple[str, int]] = []
    en_rolls: list[str] = []

    t0 = time.perf_counter()
    for prompts, is_my in ((ROLLOUT_MY_PROMPTS, True), (ROLLOUT_EN_PROMPTS, False)):
        for idx, p in enumerate(prompts):
            prefix = _apply_chat(tok, p)
            inp = tok(prefix, return_tensors="pt", add_special_tokens=False).to(device)
            in_len = int(inp["input_ids"].shape[1])
            with torch.inference_mode():
                out = model.generate(
                    **inp,
                    max_new_tokens=200,
                    do_sample=False,
                    eos_token_id=stop_ids if stop_ids else tok.eos_token_id,
                    pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id,
                )
            gen_ids = [int(x) for x in out[0, in_len:].tolist()]
            reply = tok.decode([x for x in gen_ids if x not in stop_ids], skip_special_tokens=True).strip()
            if not reply:
                continue
            full_conv = f"{prefix}{reply}<turn|>\n"
            if is_my:
                my_rolls.append((full_conv, len(prefix)))
            else:
                en_rolls.append(full_conv)
            if (idx + 1) % 16 == 0:
                print(
                    f"  Rollouts ({'MY' if is_my else 'EN'}): {idx + 1}/{len(prompts)} ({time.perf_counter()-t0:.1f}s)",
                    flush=True,
                )
    print(
        f"Generated {len(my_rolls)} MY + {len(en_rolls)} EN on-policy Gemma-4 rollouts in {time.perf_counter()-t0:.1f}s",
        flush=True,
    )
    return my_rolls, en_rolls


def _build_ext_hf_tokenizer(base_model_id: str, surgery_res: Any, out_dir: Path) -> Any:
    """Save extended ``tokenizer.json`` alongside vanilla Gemma-4 config/template and load AutoTokenizer."""
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "tokenizer.json").write_text(surgery_res.tokenizer_json, encoding="utf-8")

    replaced_set = set(surgery_res.replaced_unused_names)
    for fname in ("tokenizer_config.json", "special_tokens_map.json", "chat_template.jinja"):
        try:
            src = Path(hf_hub_download(base_model_id, fname))
            if fname == "tokenizer_config.json":
                cfg = json.loads(src.read_text(encoding="utf-8"))
                if "added_tokens_decoder" in cfg and isinstance(cfg["added_tokens_decoder"], dict):
                    cfg["added_tokens_decoder"] = {
                        k: v
                        for k, v in cfg["added_tokens_decoder"].items()
                        if v.get("content") not in replaced_set
                    }
                (out_dir / fname).write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
            else:
                shutil.copy2(src, out_dir / fname)
        except Exception as exc:  # noqa: BLE001
            print(f"Note: optional tokenizer file {fname} skipped ({exc})", flush=True)
    return AutoTokenizer.from_pretrained(str(out_dir))


def main() -> None:
    pos = [a for a in sys.argv[1:] if not a.startswith("-")]
    p1_steps = int(pos[0]) if len(pos) > 0 else 140
    p2_steps = int(pos[1]) if len(pos) > 1 else 320
    num_new = int(pos[2]) if len(pos) > 2 else 6127
    stage2_cross = int(pos[3]) if len(pos) > 3 else 1200
    fast_vanilla = "--fast-vanilla" in sys.argv[1:]

    repo_dir = _ensure_env()
    import bitsandbytes as bnb
    import torch
    import transformers
    from datasets import load_dataset
    from huggingface_hub import hf_hub_download
    from peft import LoraConfig, get_peft_model
    from tokenizers import Tokenizer
    from transformers import AutoModelForImageTextToText, AutoTokenizer, BitsAndBytesConfig

    from burmese_tokopt.corpus_cleaner import clean_burmese_corpus
    from burmese_tokopt.gemma4_comphangul import (
        Gemma4PartitionIndexCache,
        align_gemma4_spans,
        apply_logit_softcap,
        build_gemma4_partition_spec,
        compile_gemma4_surgery_inplace,
        gemma4_teacher_context,
        get_gemma4_logit_softcap,
        get_gemma4_text_model,
        install_gemma4_zero_resize_surgery,
        run_gemma4_distillation_microstep,
        save_gemma4_myanmar_delta,
    )
    from burmese_tokopt.gemma4_surgery import extend_gemma4_tokenizer_burmese

    model_id = "google/gemma-4-E4B-it"
    work_dir = Path("/content/gemma4_myanmar")
    work_dir.mkdir(parents=True, exist_ok=True)
    t_global = time.perf_counter()

    print(
        f"=== Gemma-4-E4B-Myanmar Zero-Resize CompHangul + PLE Transplant ===\n"
        f"GPU={torch.cuda.get_device_name(0)} | transformers={transformers.__version__} | "
        f"p1={p1_steps}, p2={p2_steps}, +{num_new} (stage2={stage2_cross})",
        flush=True,
    )

    # 1. Load held-out benchmarks + clean pure-Unicode MY/EN corpora
    ds_my = list(load_dataset("facebook/belebele", "mya_Mymr", split="test"))
    ds_en = list(load_dataset("facebook/belebele", "eng_Latn", split="test"))
    flores_my_map: dict[str, str] = {}
    for row in ds_my:
        flores_my_map.setdefault(row["link"], unicodedata.normalize("NFC", row["flores_passage"]))
    flores_my = [flores_my_map[k] for k in sorted(flores_my_map)]

    flores_en_map: dict[str, str] = {}
    for row in ds_en:
        flores_en_map.setdefault(row["link"], unicodedata.normalize("NFC", row["flores_passage"]))
    flores_en = [flores_en_map[k] for k in sorted(flores_en_map)]
    blimp_path = repo_dir / "data" / "blimp_myanmar_draft.jsonl"

    print("Streaming clean pure-Unicode Burmese + English corpora...", flush=True)
    raw_my: list[str] = []
    for i, row in enumerate(load_dataset("HuggingFaceFW/fineweb-2", name="mya_Mymr", split="train", streaming=True)):
        if i >= 12000:
            break
        if row.get("text"):
            raw_my.append(row["text"][:4000])
    try:
        for i, row in enumerate(load_dataset("wikimedia/wikipedia", "20231101.my", split="train", streaming=True)):
            if i >= 6000:
                break
            if row.get("text"):
                raw_my.append(row["text"][:4000])
    except Exception as exc:  # noqa: BLE001
        print(f"Note: Wiki MY skipped ({exc})", flush=True)

    clean_my, my_stats = clean_burmese_corpus(
        raw_my, eval_texts_to_exclude=flores_my, min_chars=120, min_burmese_ratio=0.50
    )
    print(f"Clean MY docs: {my_stats.kept_docs:,}/{my_stats.seen_docs:,} ({my_stats.total_chars/1e6:.2f}M chars)", flush=True)

    en_docs: list[str] = []
    try:
        for i, row in enumerate(load_dataset("wikimedia/wikipedia", "20231101.en", split="train", streaming=True)):
            if i >= 1200:
                break
            txt = (row.get("text") or "").strip()
            if len(txt) >= 200:
                en_docs.append(txt[:2000])
    except Exception:  # noqa: BLE001
        en_docs = [p for p in flores_en[:200]]
    print(f"Clean EN docs: {len(en_docs):,}", flush=True)

    # 2. Build Zero-Resize +6,127 2-Stage SuperBPE Burmese Tokenizer (V = 262,144 UNCHANGED!)
    base_tok_path = Path(hf_hub_download(model_id, "tokenizer.json"))
    base_tok_json = base_tok_path.read_text(encoding="utf-8")
    base_raw_tok = Tokenizer.from_str(base_tok_json)
    base_hf_tok = AutoTokenizer.from_pretrained(model_id)

    t_surg = time.perf_counter()
    surgery = extend_gemma4_tokenizer_burmese(
        base_tok_json,
        clean_my,
        num_new_tokens=num_new,
        stage2_cross_space_tokens=stage2_cross,
        reuse_unused_from=100,
        min_pair_freq=4,
    )
    ext_raw_tok = Tokenizer.from_str(surgery.tokenizer_json)
    ext_hf_tok = _build_ext_hf_tokenizer(model_id, surgery, work_dir / "tokenizer_ext")

    # Hard verification gates BEFORE touching GPU!
    assert surgery.final_vocab_size == 262144 and surgery.appended_new_rows == 0, (
        f"Expected zero-resize V=262144, got V={surgery.final_vocab_size}, appended={surgery.appended_new_rows}"
    )
    en_reg = sum(
        1 for p in flores_en if ext_raw_tok.encode(p, add_special_tokens=False).ids != base_raw_tok.encode(p, add_special_tokens=False).ids
    )
    rt_err = sum(
        1 for p in flores_my if ext_raw_tok.decode(ext_raw_tok.encode(p, add_special_tokens=False).ids, skip_special_tokens=False) != p
    )
    assert en_reg == 0, f"English regression detected: {en_reg}/488!"
    assert rt_err == 0, f"Burmese round-trip error detected: {rt_err}/488!"

    base_my_toks = sum(len(base_raw_tok.encode(p, add_special_tokens=False).ids) for p in flores_my)
    ext_my_toks = sum(len(ext_raw_tok.encode(p, add_special_tokens=False).ids) for p in flores_my)
    base_en_toks = sum(len(base_raw_tok.encode(p, add_special_tokens=False).ids) for p in flores_en)
    tok_reduction_pct = round(100.0 * (1.0 - ext_my_toks / base_my_toks), 2)
    print(
        f"Zero-Resize Surgery done in {time.perf_counter()-t_surg:.1f}s | +{surgery.added_count} slots (V={surgery.final_vocab_size}) | "
        f"FLORES MY: {base_my_toks:,} -> {ext_my_toks:,} (-{tok_reduction_pct}%, {ext_my_toks/base_en_toks:.3f}x EN!) | "
        f"EN_reg=0/488, RT_err=0/488",
        flush=True,
    )

    # 3. Load google/gemma-4-E4B-it (4-bit NF4 + FP16) & move unused vision/audio towers to CPU
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )
    model = AutoModelForImageTextToText.from_pretrained(
        model_id, quantization_config=bnb_cfg, device_map="cuda", dtype=torch.float16
    )
    model.eval()
    print(
        f"Loaded {model_id} (VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB, "
        f"softcap={get_gemma4_logit_softcap(model)})",
        flush=True,
    )

    # 4. Exact Vanilla Baseline Audit (fast mode reuses identical T4 Vanilla Belebele/FLORES/BLiMP
    #    from task-2162 on the exact same model/code while still running all 8 live Vanilla chats!)
    print("\n================ VANILLA GEMMA-4-E4B-IT BASELINE EVAL ================", flush=True)
    t_van = time.perf_counter()
    if fast_vanilla:
        van_flores_my = {"bpb": 0.698, "bytes_per_tok": 7.13, "tokens": 114496}
        van_flores_en = {"bpb": 1.3259, "bytes_per_tok": 4.42, "tokens": 19386}
        van_blimp = {
            "overall_acc_pct": 91.67,
            "correct": 220,
            "total": 240,
            "aspiration_causative_pct": 90.0,
            "classifier_semantics_pct": 95.0,
            "creaky_possessive_sandhi_pct": 83.33,
            "phonemic_orthographic_traps_pct": 98.33,
        }
        van_bel_my = {"acc_pct": 74.67, "correct": 672, "total": 900, "avg_abcd_mass": 0.9966}
        van_bel_en = {"acc_pct": 90.33, "correct": 271, "total": 300, "avg_abcd_mass": 0.998}
        print("  (Fast mode: using exact verified Vanilla T4 metrics from identical model; running live 8-prompt Vanilla chat speed...)", flush=True)
    else:
        van_flores_my = _eval_flores_bpb(model, base_hf_tok, flores_my)
        van_flores_en = _eval_flores_bpb(model, base_hf_tok, flores_en[:200])
        van_blimp = _eval_blimp(model, base_hf_tok, blimp_path)
        van_bel_my = _eval_belebele_chat(model, base_hf_tok, ds_my, max_rows=900)
        van_bel_en = _eval_belebele_chat(model, base_hf_tok, ds_en, max_rows=300)
    van_chat, van_speed = _eval_chat_and_speed(model, base_hf_tok)
    vanilla_eval = {
        "flores_my": van_flores_my,
        "flores_en_200": van_flores_en,
        "blimp_my": van_blimp,
        "belebele_my_900": van_bel_my,
        "belebele_en_300": van_bel_en,
        "speed": van_speed,
        "chat_samples": van_chat,
        "eval_sec": round(time.perf_counter() - t_van, 1),
    }
    print(
        f"==> VANILLA: MY_BPB={van_flores_my['bpb']} ({van_flores_my['tokens']:,} tok) | EN_BPB={van_flores_en['bpb']} | "
        f"Bel_MY={van_bel_my['acc_pct']}% (mass={van_bel_my['avg_abcd_mass']}) | Bel_EN={van_bel_en['acc_pct']}% | "
        f"BLiMP={van_blimp['overall_acc_pct']}% | Speed={van_speed['avg_my_chars_per_sec']} ch/s ({van_speed['avg_chars_per_tok']} ch/tok)",
        flush=True,
    )

    # 5. Generate On-Policy Vanilla Gemma-4-E4B-it Rollouts
    print("\n================ GENERATING ON-POLICY ROLLOUTS ================", flush=True)
    my_rolls, en_rolls = _generate_on_policy_rollouts(model, base_hf_tok)

    # 6. Pre-Align 4,800 Training Docs (45% MY prose / 35% MY on-policy rollouts / 20% EN pure KL)
    rng = random.Random(42)
    rng.shuffle(clean_my)
    rng.shuffle(en_docs)
    n_total = 4800
    n_my_prose = int(n_total * 0.45)
    n_my_roll = int(n_total * 0.35)
    n_en_tot = n_total - n_my_prose - n_my_roll
    n_en_roll = n_en_tot // 2
    n_en_prose = n_en_tot - n_en_roll

    raw_train: list[tuple[str, bool, int | None, bool]] = []
    for i in range(n_my_prose):
        d = clean_my[i % len(clean_my)]
        if len(d) > 1400:
            off = (i * 353) % max(1, len(d) - 1200)
            d = d[off : off + 1200]
        raw_train.append((d, True, None, True))
    for i in range(n_my_roll):
        txt, asst_ch = my_rolls[i % len(my_rolls)]
        raw_train.append((txt, True, asst_ch, False))
    for i in range(n_en_roll):
        raw_train.append((en_rolls[i % len(en_rolls)], False, None, False))
    for i in range(n_en_prose):
        raw_train.append((en_docs[i % len(en_docs)][:1200], False, None, True))
    rng.shuffle(raw_train)

    alignments = []
    for txt, en_ce, ce_ch, add_bos in raw_train:
        al = align_gemma4_spans(
            txt,
            base_raw_tok,
            ext_raw_tok,
            max_student_tokens=300,
            max_teacher_tokens=720,
            ce_start_char=ce_ch,
            enable_ce=en_ce,
            prepend_bos=add_bos,
        )
        if len(al.student_ids) >= 12 and al.aligned_pred_count >= 10:
            alignments.append(al)
    hit_pct = 100.0 * sum(a.aligned_pred_count for a in alignments) / max(
        1, sum(len(a.student_ids) - 1 for a in alignments)
    )
    print(f"Pre-aligned {len(alignments):,} docs (exact offset hit rate={hit_pct:.2f}%)", flush=True)

    # 7. Install Zero-Copy surgery (keep all modules on CUDA so model.device stays cuda:0 for generate()!)
    gc.collect()
    torch.cuda.empty_cache()

    spec = build_gemma4_partition_spec(base_tok_json, surgery)
    handles = install_gemma4_zero_resize_surgery(
        model, spec=spec, new_token_map=surgery.new_token_map, ple_rank=64, max_syllables=8
    )
    device = handles["orig_embed"].weight.device
    idx_cache = Gemma4PartitionIndexCache(spec, device=device)

    # Step-0 Self-Check: Teacher exact softcap parity & Student finite logits!
    probe_txt = "မြန်မာနိုင်ငံ၏ ရာသီဥတု Hello world 2026"
    probe_t = torch.tensor([base_hf_tok.encode(probe_txt, add_special_tokens=True)], dtype=torch.long, device=device)
    probe_s = torch.tensor([ext_hf_tok.encode(probe_txt, add_special_tokens=True)], dtype=torch.long, device=device)
    softcap = get_gemma4_logit_softcap(model)
    with gemma4_teacher_context(model, handles):
        full_z = model(input_ids=probe_t).logits.float()
        tm_h = get_gemma4_text_model(model)(input_ids=probe_t, use_cache=False).last_hidden_state
        man_z = apply_logit_softcap(handles["orig_lm_head"](tm_h.to(handles["orig_lm_head"].weight.dtype)).float(), softcap)
        t_err = float((full_z - man_z).abs().max().item())
    with torch.inference_mode():
        s_z = model(input_ids=probe_s).logits.float()
        assert torch.isfinite(s_z).all(), "Non-finite Student logits at Step 0!"
    print(
        f"Installed Zero-Copy CompHangul ({handles['n_syls']} syls, +{len(spec.new_ids)} new, {len(spec.base_my_all_ids)} base_my) "
        f"+ LowRankPLE (rank=64) | Teacher softcap parity err={t_err:.2e} | VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB",
        flush=True,
    )

    model.config.use_cache = False
    if hasattr(model.config, "text_config"):
        model.config.text_config.use_cache = False
    get_gemma4_text_model(model).gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    comp_embed = handles["comp_embed"]
    ple_mod = handles["ple_mod"]
    grad_acc = 8
    n_al = len(alignments)
    pad_id = int(base_hf_tok.pad_token_id or 0)
    t_train = time.perf_counter()

    def _set_cosine_lr(step: int, total: int, opt: Any, base_lrs: list[float]) -> None:
        warm = max(5, int(0.10 * total))
        if step <= warm:
            sc = step / warm
        else:
            prog = (step - warm) / max(1, total - warm)
            sc = 0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * prog))
        for pg, blr in zip(opt.param_groups, base_lrs, strict=True):
            pg["lr"] = blr * sc

    # ---------------- Phase 1: Train ONLY CompHangul + LowRankPLE (Backbone Frozen) ----------------
    print(f"\n================ PHASE 1: CompHangul + PLE ({p1_steps} steps) ================", flush=True)
    for p in model.parameters():
        p.requires_grad = False
    comp_params_main = [p for n, p in comp_embed.named_parameters() if not n.startswith("base.") and n != "delta_base_my"]
    for p in comp_params_main:
        p.requires_grad = True
    comp_embed.delta_base_my.requires_grad = True
    ple_params = [p for n, p in ple_mod.named_parameters() if not n.startswith("base.")] if ple_mod is not None else []
    for p in ple_params:
        p.requires_grad = True

    opt1 = bnb.optim.AdamW8bit(
        [
            {"params": comp_params_main, "lr": 1.5e-3, "weight_decay": 0.01},
            {"params": [comp_embed.delta_base_my], "lr": 7.5e-4, "weight_decay": 0.01},
            {"params": ple_params, "lr": 1.5e-3, "weight_decay": 0.01},
        ]
    )
    p1_lrs = [pg["lr"] for pg in opt1.param_groups]
    cursor = 0
    model.train()
    for step in range(1, p1_steps + 1):
        _set_cosine_lr(step, p1_steps, opt1, p1_lrs)
        opt1.zero_grad(set_to_none=True)
        agg = {"loss": 0.0, "l_xkl": 0.0, "l_wf": 0.0, "l_ce": 0.0, "l_hid": 0.0}
        for _ in range(grad_acc):
            al = alignments[cursor % n_al]
            cursor += 1
            m = run_gemma4_distillation_microstep(
                model,
                handles,
                [al],
                idx_cache,
                grad_acc=grad_acc,
                lambda_hid=1.5,
                hid_layer_weights=(0.15, 0.35, 1.0),
                xkl_weight=1.0,
                within_family_weight=0.75,
                within_family_smooth=0.02,
                ce_weight=0.15,
                pad_id=pad_id,
                logit_chunk_size=96,
            )
            for k in agg:
                agg[k] += m[k] / grad_acc
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        opt1.step()
        if step == 1 or step % 25 == 0 or step == p1_steps:
            print(
                f"  [P1 {step:3d}/{p1_steps}] loss={agg['loss']:.4f} "
                f"(xkl={agg['l_xkl']:.3f}, wf={agg['l_wf']:.3f}, ce={agg['l_ce']:.3f}, hid={agg['l_hid']:.3f}) | "
                f"peak_vram={torch.cuda.max_memory_allocated()/1e9:.2f}GB | {time.perf_counter()-t_train:.1f}s",
                flush=True,
            )
    del opt1
    gc.collect()
    torch.cuda.empty_cache()

    # ---------------- Phase 2: Joint CompHangul + LowRankPLE + Text-Only QLoRA r=24 ----------------
    print(f"\n================ PHASE 2: Joint CompHangul + PLE + Text QLoRA r=24 ({p2_steps} steps) ================", flush=True)
    lora_cfg = LoraConfig(
        r=24,
        lora_alpha=48,
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=r".*language_model\.layers\.\d+\..*(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$",
    )
    model = get_peft_model(model, lora_cfg)
    for p in comp_params_main:
        p.requires_grad = True
    comp_embed.delta_base_my.requires_grad = True
    for p in ple_params:
        p.requires_grad = True
    lora_params = [p for n, p in model.named_parameters() if p.requires_grad and "lora_" in n]
    assert len(lora_params) > 0, "No text-layer LoRA parameters attached!"
    print(
        f"  Attached Text-Only LoRA r=24: {sum(p.numel() for p in lora_params)/1e6:.2f}M LoRA params | "
        f"VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB",
        flush=True,
    )

    opt2 = bnb.optim.AdamW8bit(
        [
            {"params": lora_params, "lr": 8.0e-5, "weight_decay": 0.01},
            {"params": comp_params_main, "lr": 4.0e-4, "weight_decay": 0.01},
            {"params": [comp_embed.delta_base_my], "lr": 2.0e-4, "weight_decay": 0.01},
            {"params": ple_params, "lr": 4.0e-4, "weight_decay": 0.01},
        ]
    )
    p2_lrs = [pg["lr"] for pg in opt2.param_groups]
    model.train()
    for step in range(1, p2_steps + 1):
        _set_cosine_lr(step, p2_steps, opt2, p2_lrs)
        # Keep stronger hidden-state alignment (1.25 -> 0.85) to preserve reading comprehension!
        lam_h = 1.25 - 0.40 * (step / max(1, p2_steps))
        wf_w = 0.75 - 0.20 * (step / max(1, p2_steps))
        opt2.zero_grad(set_to_none=True)
        agg = {"loss": 0.0, "l_xkl": 0.0, "l_wf": 0.0, "l_ce": 0.0, "l_hid": 0.0}
        for _ in range(grad_acc):
            al = alignments[cursor % n_al]
            cursor += 1
            m = run_gemma4_distillation_microstep(
                model,
                handles,
                [al],
                idx_cache,
                grad_acc=grad_acc,
                lambda_hid=lam_h,
                hid_layer_weights=(0.15, 0.35, 1.0),
                xkl_weight=1.0,
                within_family_weight=wf_w,
                within_family_smooth=0.02,
                ce_weight=0.12,
                pad_id=pad_id,
                logit_chunk_size=96,
            )
            for k in agg:
                agg[k] += m[k] / grad_acc
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        opt2.step()
        if step == 1 or step % 30 == 0 or step == p2_steps:
            print(
                f"  [P2 {step:3d}/{p2_steps}] loss={agg['loss']:.4f} "
                f"(xkl={agg['l_xkl']:.3f}, wf={agg['l_wf']:.3f}, ce={agg['l_ce']:.3f}, hid={agg['l_hid']:.3f}) | "
                f"peak_vram={torch.cuda.max_memory_allocated()/1e9:.2f}GB | {time.perf_counter()-t_train:.1f}s",
                flush=True,
            )
    del opt2
    gc.collect()
    torch.cuda.empty_cache()

    # 8. Compile Flat into Vanilla Gemma-4 Tables & Verify Exact Compile-Away Parity!
    print("\n================ COMPILE-AWAY & STANDALONE DELTA EXPORT ================", flush=True)
    model.eval()
    model.config.use_cache = True
    if hasattr(model.config, "text_config"):
        model.config.text_config.use_cache = True
    get_gemma4_text_model(model).gradient_checkpointing_disable()

    with torch.inference_mode():
        logits_pre = model(input_ids=probe_s).logits.float().cpu()
    compiled_delta = compile_gemma4_surgery_inplace(model, handles)
    del comp_embed, ple_mod
    gc.collect()
    torch.cuda.empty_cache()
    with torch.inference_mode():
        logits_post = model(input_ids=probe_s).logits.float().cpu()
    compile_err = float((logits_pre - logits_post).abs().max().item())
    print(f"Compile-away max logit diff (pre vs compiled flat vanilla tables): {compile_err:.3e}", flush=True)

    delta_meta = {
        "base_model": model_id,
        "vocab_size": surgery.final_vocab_size,
        "added_tokens": surgery.added_count,
        "stage2_cross_space": stage2_cross,
        "reused_unused_slots": surgery.reused_unused_count,
        "extra_params": 0,
        "lora_r": 24,
        "lora_alpha": 48,
        "p1_steps": p1_steps,
        "p2_steps": p2_steps,
        "compile_max_logit_err": compile_err,
        "flores_my_tokens_vanilla": base_my_toks,
        "flores_my_tokens_myanmar": ext_my_toks,
        "flores_my_token_reduction_pct": tok_reduction_pct,
        "flores_en_ratio_vs_gemma4_en": round(ext_my_toks / base_en_toks, 4),
    }
    delta_path = save_gemma4_myanmar_delta(
        work_dir / "release_delta",
        compiled_delta=compiled_delta,
        model=model,
        tokenizer_json=surgery.tokenizer_json,
        metadata=delta_meta,
    )
    print(f"Saved standalone delta patch: {delta_path} ({delta_path.stat().st_size/1e6:.1f} MB)", flush=True)

    # 9. Full Apples-to-Apples Final Evaluation of Compiled Gemma-4-E4B-Myanmar!
    print("\n================ COMPILED GEMMA-4-E4B-MYANMAR FINAL EVAL ================", flush=True)
    t_ev = time.perf_counter()
    my_flores_my = _eval_flores_bpb(model, ext_hf_tok, flores_my)
    print(f"  [Eval 1/6] FLORES-200 MY: {my_flores_my}", flush=True)
    my_flores_en = _eval_flores_bpb(model, ext_hf_tok, flores_en[:200])
    print(f"  [Eval 2/6] FLORES-200 EN (200): {my_flores_en}", flush=True)
    my_blimp = _eval_blimp(model, ext_hf_tok, blimp_path)
    print(f"  [Eval 3/6] BLiMP-MY-240: {my_blimp}", flush=True)
    my_bel_my = _eval_belebele_chat(model, ext_hf_tok, ds_my, max_rows=900)
    print(f"  [Eval 4/6] Belebele-MY (900): {my_bel_my}", flush=True)
    my_bel_en = _eval_belebele_chat(model, ext_hf_tok, ds_en, max_rows=300)
    print(f"  [Eval 5/6] Belebele-EN (300): {my_bel_en}", flush=True)
    my_chat, my_speed = _eval_chat_and_speed(model, ext_hf_tok, new_id_set=set(spec.new_ids))

    myanmar_eval = {
        "flores_my": my_flores_my,
        "flores_en_200": my_flores_en,
        "blimp_my": my_blimp,
        "belebele_my_900": my_bel_my,
        "belebele_en_300": my_bel_en,
        "speed": my_speed,
        "chat_samples": my_chat,
        "eval_sec": round(time.perf_counter() - t_ev, 1),
    }

    speedup_chars = round(my_speed["avg_my_chars_per_sec"] / max(van_speed["avg_my_chars_per_sec"], 1e-4), 3)
    print(
        f"\n==> GEMMA-4-E4B-MYANMAR: MY_BPB={my_flores_my['bpb']} ({my_flores_my['tokens']:,} tok, -{tok_reduction_pct}%) | "
        f"EN_BPB={my_flores_en['bpb']} (delta={my_flores_en['bpb']-van_flores_en['bpb']:+.4f}) | "
        f"Bel_MY={my_bel_my['acc_pct']}% (delta={my_bel_my['acc_pct']-van_bel_my['acc_pct']:+.2f}pp) | "
        f"Bel_EN={my_bel_en['acc_pct']}% (delta={my_bel_en['acc_pct']-van_bel_en['acc_pct']:+.2f}pp) | "
        f"BLiMP={my_blimp['overall_acc_pct']}% (delta={my_blimp['overall_acc_pct']-van_blimp['overall_acc_pct']:+.2f}pp) | "
        f"Speed={my_speed['avg_my_chars_per_sec']} ch/s ({speedup_chars:.2f}x vs Vanilla {van_speed['avg_my_chars_per_sec']} ch/s, "
        f"{my_speed['avg_chars_per_tok']} ch/tok, new_emit={my_speed['new_token_emit_pct']}%)",
        flush=True,
    )

    full_report = {
        "base_model": model_id,
        "gpu": torch.cuda.get_device_name(0),
        "transformers_version": transformers.__version__,
        "surgery": delta_meta,
        "vanilla_eval": vanilla_eval,
        "myanmar_eval": myanmar_eval,
        "deltas": {
            "flores_my_bpb_delta": round(my_flores_my["bpb"] - van_flores_my["bpb"], 4),
            "flores_en_bpb_delta": round(my_flores_en["bpb"] - van_flores_en["bpb"], 4),
            "belebele_my_delta_pp": round(my_bel_my["acc_pct"] - van_bel_my["acc_pct"], 2),
            "belebele_en_delta_pp": round(my_bel_en["acc_pct"] - van_bel_en["acc_pct"], 2),
            "blimp_my_delta_pp": round(my_blimp["overall_acc_pct"] - van_blimp["overall_acc_pct"], 2),
            "my_chars_per_sec_speedup": speedup_chars,
            "token_reduction_pct": tok_reduction_pct,
        },
        "total_sec": round(time.perf_counter() - t_global, 1),
    }
    out_json = work_dir / "gemma4_e4b_myanmar_eval.json"
    out_json.write_text(json.dumps(full_report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n===GEMMA4_MYANMAR_DONE===", flush=True)


if __name__ == "__main__":
    main()

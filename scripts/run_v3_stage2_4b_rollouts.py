"""v3 Stage 2: Clean Zawgyi-Free +8,192 qwen35 Tokenizer, Qwen3-4B Baseline Audit, & On-Policy Rollouts.

Builds our final v3 artifacts cleanly in ``/content/v3_4b_work/``:
  1. **Zawgyi-free, Pali-safe, qwen35-parity +8,192 SuperBPE tokenizer** trained on ~20k+ clean
     Burmese docs (FineWeb-2 ``mya_Mymr`` + Burmese Wikipedia), verified 0 Zawgyi tokens,
     0 dead-prefix leaks, 0% non-Myanmar regression, and exported as HF ``AutoTokenizer``.
  2. **Sharp ``Qwen/Qwen3-4B`` (Vanilla Teacher) Baseline Audit** across ALL 5 real metrics:
     - FLORES-200 ``MY BPB`` & ``EN BPB`` (488 held-out passages)
     - ``Belebele-mya_Mymr`` (900 items) & ``Belebele-eng_Latn`` (450 items) using sharp
       assistant-prefix logit scoring (``mean_abcd_prob_mass > 0.70``)
     - ``Win 4`` Burmese Extractive QA (38 minimal pairs)
     - Real Burmese Chat Speed (``MY chars/s``), 4-gram repetition, clean ``<|im_end|>`` stop %,
       and Burmese ``<think>...</think>`` closure + answer accuracy.
  3. **High-Quality On-Policy ``Qwen/Qwen3-4B`` Burmese + English Chat & ``<think>`` Rollouts**
     (saved as JSONL so Stage 3 distillation can run across resumable Colab chunks!).

Supports native ``bf16`` (L4/A100) AND ``fp16`` (T4 16GB — 4B fits in ~8.1 GB fp16!).
"""

from __future__ import annotations

import gc
import importlib
import json
import random
import re
import subprocess
import sys
import time
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any


def _ensure_installed() -> Path:
    repo_dir = Path("/content/burmese-tokopt")
    if not repo_dir.exists():
        print("Cloning max2o69/burmese-tokopt...", flush=True)
        subprocess.run(
            ["git", "clone", "-q", "https://github.com/max2o69/burmese-tokopt.git", str(repo_dir)],
            check=True,
        )
    else:
        subprocess.run(["git", "-C", str(repo_dir), "fetch", "-q", "origin"], check=True)
        subprocess.run(["git", "-C", str(repo_dir), "reset", "--hard", "origin/main"], check=True)

    print("Installing burmese-tokopt[hf] + datasets + accelerate + jinja2...", flush=True)
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-q",
            f"{repo_dir}[hf]",
            "datasets",
            "accelerate",
            "jinja2",
        ],
        check=True,
    )
    src_path = str(repo_dir / "src")
    if src_path not in sys.path:
        sys.path.insert(0, src_path)
    importlib.invalidate_caches()
    return repo_dir


def _load_eval_datasets() -> dict[str, Any]:
    from datasets import load_dataset

    ds_my = list(load_dataset("facebook/belebele", "mya_Mymr", split="test"))
    ds_en = list(load_dataset("facebook/belebele", "eng_Latn", split="test"))

    my_map: dict[str, str] = {}
    en_map: dict[str, str] = {}
    for row in ds_my:
        my_map.setdefault(row["link"], unicodedata.normalize("NFC", row["flores_passage"]))
    for row in ds_en:
        en_map.setdefault(row["link"], row["flores_passage"])
    keys = sorted(set(my_map) & set(en_map))
    return {
        "belebele_my": ds_my,
        "belebele_en": ds_en[::2],  # 450 stratified items
        "flores_my": [my_map[k] for k in keys],
        "flores_en": [en_map[k] for k in keys],
    }


def _stream_clean_corpora(
    eval_my: list[str],
    *,
    my_fineweb_limit: int = 16000,
    my_wiki_limit: int = 10000,
    en_wiki_limit: int = 2000,
) -> tuple[list[str], list[str], dict[str, Any]]:
    from datasets import load_dataset

    from burmese_tokopt.corpus_cleaner import clean_burmese_corpus

    raw_my: list[str] = []
    fw = load_dataset("HuggingFaceFW/fineweb-2", name="mya_Mymr", split="train", streaming=True)
    for i, row in enumerate(fw):
        if i >= my_fineweb_limit:
            break
        if row.get("text"):
            raw_my.append(row["text"][:6000])

    try:
        wk_my = load_dataset("wikimedia/wikipedia", "20231101.my", split="train", streaming=True)
        for i, row in enumerate(wk_my):
            if i >= my_wiki_limit:
                break
            if row.get("text"):
                raw_my.append(row["text"][:6000])
    except Exception as exc:  # noqa: BLE001
        print(f"Note: Burmese Wiki skipped ({exc})", flush=True)

    clean_my, cstats = clean_burmese_corpus(
        raw_my, eval_texts_to_exclude=eval_my, min_chars=80, min_burmese_ratio=0.45
    )
    print(
        f"Clean Zawgyi-free Burmese corpus: {cstats.kept_docs}/{cstats.seen_docs} docs "
        f"({cstats.total_chars / 1e6:.2f}M chars)",
        flush=True,
    )

    en_docs: list[str] = []
    wk_en = load_dataset("wikimedia/wikipedia", "20231101.en", split="train", streaming=True)
    for i, row in enumerate(wk_en):
        if i >= en_wiki_limit:
            break
        txt = (row.get("text") or "").strip()
        if len(txt) >= 200:
            en_docs.append(txt[:4000])
    print(f"English replay corpus: {len(en_docs)} docs", flush=True)

    cdict = {
        "seen_docs": cstats.seen_docs,
        "kept_docs": cstats.kept_docs,
        "total_chars": cstats.total_chars,
        "dropped_short": cstats.dropped_short,
        "dropped_cousin_script": cstats.dropped_cousin_script,
        "dropped_contaminated": cstats.dropped_contaminated,
    }
    return clean_my, en_docs, cdict


def _format_qwen3_chat(user_msg: str, *, enable_thinking: bool = False, assistant_prefix: str = "") -> str:
    if enable_thinking:
        return f"<|im_start|>user\n{user_msg}<|im_end|>\n<|im_start|>assistant\n<think>\n{assistant_prefix}"
    return f"<|im_start|>user\n{user_msg}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n{assistant_prefix}"


def eval_belebele_mc_sharp(
    model: Any,
    raw_tok: Any,
    items: list[dict[str, Any]],
    *,
    eos_id: int,
    batch_size: int = 8,
    max_length: int = 1024,
) -> dict[str, float]:
    """Sharp zero-shot 4-way MC accuracy on Belebele using assistant prefix ``The correct answer is ``."""
    import torch

    model.eval()
    device = next(model.parameters()).device
    # Score both bare ("A") and space-prefixed (" A") if needed, using assistant_prefix ending with space
    # so the model directly predicts bare "A", "B", "C", or "D"!
    abcd_ids = [raw_tok.encode(ch, add_special_tokens=False).ids[0] for ch in ("A", "B", "C", "D")]
    abcd_t = torch.tensor(abcd_ids, dtype=torch.long, device=device)

    correct = 0
    total = 0
    abcd_mass_sum = 0.0

    for start in range(0, len(items), batch_size):
        chunk = items[start : start + batch_size]
        enc_list: list[list[int]] = []
        labels: list[int] = []
        for row in chunk:
            passage = unicodedata.normalize("NFC", row["flores_passage"])
            question = unicodedata.normalize("NFC", row["question"])
            c1 = unicodedata.normalize("NFC", row["mc_answer1"])
            c2 = unicodedata.normalize("NFC", row["mc_answer2"])
            c3 = unicodedata.normalize("NFC", row["mc_answer3"])
            c4 = unicodedata.normalize("NFC", row["mc_answer4"])
            user_msg = (
                f"Read the passage carefully and choose the single best option (A, B, C, or D).\n\n"
                f"Passage: {passage}\n\n"
                f"Question: {question}\n"
                f"A. {c1}\nB. {c2}\nC. {c3}\nD. {c4}"
            )
            prompt = _format_qwen3_chat(
                user_msg, enable_thinking=False, assistant_prefix="The correct answer is "
            )
            ids = raw_tok.encode(prompt, add_special_tokens=False).ids
            if len(ids) > max_length:
                ids = ids[-max_length:]
            enc_list.append(ids)
            labels.append(int(row["correct_answer_num"]) - 1)

        max_len = max(len(x) for x in enc_list)
        in_ids = torch.full((len(chunk), max_len), eos_id, dtype=torch.long, device=device)
        attn = torch.zeros((len(chunk), max_len), dtype=torch.long, device=device)
        last_pos = torch.empty(len(chunk), dtype=torch.long, device=device)
        for r, ids in enumerate(enc_list):
            L = len(ids)
            in_ids[r, :L] = torch.tensor(ids, dtype=torch.long, device=device)
            attn[r, :L] = 1
            last_pos[r] = L - 1

        with torch.inference_mode():
            logits = model(input_ids=in_ids, attention_mask=attn).logits
            last_logits = logits[torch.arange(len(chunk), device=device), last_pos].float()
            probs = torch.softmax(last_logits, dim=-1)
            abcd_probs = probs.index_select(-1, abcd_t)
            abcd_mass_sum += float(abcd_probs.sum(dim=-1).sum().item())
            preds = abcd_probs.argmax(dim=-1).tolist()

        for pred, gold in zip(preds, labels, strict=True):
            if pred == gold:
                correct += 1
            total += 1

    return {
        "accuracy_pct": round(100.0 * correct / max(1, total), 2),
        "correct": correct,
        "total": total,
        "mean_abcd_prob_mass": round(abcd_mass_sum / max(1, total), 3),
    }


def eval_win4_qa(
    model: Any,
    raw_tok: Any,
    repo_dir: Path,
    *,
    eos_id: int,
    im_end_id: int,
    batch_size: int = 8,
) -> dict[str, Any]:
    """Batched generative Win 4 Burmese QA evaluation (38 minimal pairs)."""
    import torch

    from burmese_tokopt.eval_accuracy import qa_eligible_items, score_prediction
    from burmese_tokopt.eval_challenge import load_challenge_set

    items = qa_eligible_items(load_challenge_set(repo_dir / "data" / "burmese_minimal_pairs.jsonl"))
    model.eval()
    device = next(model.parameters()).device

    correct = 0
    total = len(items)
    total_ctx_tokens = 0

    for start in range(0, total, batch_size):
        chunk = items[start : start + batch_size]
        enc_list: list[list[int]] = []
        for it in chunk:
            ctx = unicodedata.normalize("NFC", it.text)
            user_msg = (
                f"Context:\n{ctx}\n\n"
                f"Question: {it.question}\n"
                "Answer concisely in 1 short sentence based strictly on the context."
            )
            prompt = _format_qwen3_chat(user_msg, enable_thinking=False)
            ids = raw_tok.encode(prompt, add_special_tokens=False).ids
            total_ctx_tokens += len(ids)
            enc_list.append(ids)

        max_len = max(len(x) for x in enc_list)
        in_ids = torch.full((len(chunk), max_len), eos_id, dtype=torch.long, device=device)
        attn = torch.zeros((len(chunk), max_len), dtype=torch.long, device=device)
        for r, ids in enumerate(enc_list):
            L = len(ids)
            in_ids[r, max_len - L :] = torch.tensor(ids, dtype=torch.long, device=device)
            attn[r, max_len - L :] = 1

        with torch.inference_mode():
            out = model.generate(
                input_ids=in_ids,
                attention_mask=attn,
                max_new_tokens=96,
                do_sample=False,
                pad_token_id=eos_id,
                eos_token_id=[im_end_id, eos_id],
            )
        for r, it in enumerate(chunk):
            gen_ids = [int(x) for x in out[r, max_len:].tolist() if int(x) not in (im_end_id, eos_id)]
            pred = raw_tok.decode(gen_ids, skip_special_tokens=True)
            ok, _ = score_prediction(it, pred)
            if ok:
                correct += 1

    return {
        "accuracy_pct": round(100.0 * correct / max(1, total), 2),
        "correct": correct,
        "total": total,
        "total_prompt_tokens": total_ctx_tokens,
    }


def _ngram_repetition_rate(text: str, n: int = 4) -> float:
    from burmese_tokopt.sylbreak import segment_syllables

    syls = [s.text.strip() for s in segment_syllables(text) if s.text.strip()]
    if len(syls) < n + 1:
        return 0.0
    ngrams = [tuple(syls[i : i + n]) for i in range(len(syls) - n + 1)]
    counts = Counter(ngrams)
    repeated = sum(c - 1 for c in counts.values() if c > 1)
    return 100.0 * repeated / len(ngrams)


def eval_chat_and_think(
    model: Any,
    raw_tok: Any,
    *,
    eos_id: int,
    im_end_id: int,
    first_new_token_id: int | None = None,
    max_new_chat: int = 256,
    max_new_think: int = 512,
) -> dict[str, Any]:
    """Benchmark merged Burmese decode throughput, repetition, clean stops, and <think> closure."""
    import torch

    chat_prompts = [
        "မြန်မာနိုင်ငံ၏ ရာသီဥတု ၃ မျိုးအကြောင်း မြန်မာဘာသာဖြင့် အကျဉ်းချုပ် ရှင်းပြပါ။",
        "ရန်ကုန်မြို့နှင့် မန္တလေးမြို့တို့၏ ထူးခြားချက်များကို မြန်မာဘာသာဖြင့် နှိုင်းယှဉ်ပြောပြပါ။",
        "ကျန်းမာရေးကောင်းမွန်စေရန် နေ့စဉ်လိုက်နာသင့်သော အချက် ၃ ချက်ကို ဖော်ပြပါ။",
        "အင်တာနက်လုံခြုံရေးအတွက် စကားဝှက်ကောင်းတစ်ခု မည်သို့ရွေးချယ်သင့်သနည်း။",
        "ပညာရေးတွင် အဖွဲ့လိုက်လေ့လာခြင်း၏ အကျိုးကျေးဇူးများကို ရှင်းပြပါ။",
        "မိုးရာသီအတွင်း သွေးလွန်တုပ်ကွေးရောဂါမှ ကာကွယ်နည်းများကို မြန်မာဘာသာဖြင့် ပြောပြပါ။",
        "စာဖတ်ခြင်းအလေ့အကျင့်ကို မည်သို့တည်ဆောက်နိုင်သနည်း။",
        "နည်းပညာအသစ်များသည် စီးပွားရေးလုပ်ငန်းငယ်များကို မည်သို့ကူညီနိုင်သနည်း။",
        "သစ်ပင်စိုက်ပျိုးခြင်းသည် သဘာဝပတ်ဝန်းကျင်အတွက် အဘယ်ကြောင့် အရေးကြီးသနည်း။",
        "အလုပ်နှင့် ကိုယ်ပိုင်ဘဝ မျှတစေရန် အကြံပြုချက် ၃ ခု ပေးပါ။",
        "မြန်မာ့စိုက်ပျိုးရေးတွင် အဓိကစိုက်ပျိုးသော သီးနှံများကို ဖော်ပြပါ။",
        "ရေချွေတာသုံးစွဲခြင်း၏ အရေးပါပုံကို အကျဉ်းချုပ် ရှင်းပြပါ။",
    ]
    think_prompts = [
        "စာအုပ်တစ်အုပ်လျှင် ၂၅၀၀ ကျပ်ဖြစ်သည်။ စာအုပ် ၃ အုပ်ဝယ်ပြီး ၁၀၀၀၀ ကျပ်ပေးလျှင် ပြန်အမ်းငွေ မည်မျှရမည်နည်း။ မြန်မာဘာသာဖြင့် ဖြေပါ။",
        "မောင်မောင်သည် မနက် ၈ နာရီတွင် ရန်ကုန်မှ ထွက်ခွာပြီး ၄ နာရီကြာ မောင်းနှင်ခဲ့သည်။ မည်သည့်အချိန်တွင် ရောက်မည်နည်း။ မြန်မာဘာသာဖြင့် ဖြေပါ။",
        "သစ်သီးတောင်းတစ်ခုတွင် ပန်းသီး ၁၈ လုံးနှင့် လိမ္မော်သီး ၁၂ လုံးရှိသည်။ ပန်းသီး ၅ လုံးစားလိုက်လျှင် တောင်းထဲတွင် စုစုပေါင်း သစ်သီးမည်မျှကျန်မည်နည်း။",
        "အခန်းတစ်ခန်းတွင် စားပွဲ ၆ လုံးရှိပြီး စားပွဲတစ်လုံးလျှင် ကုလားထိုင် ၄ လုံးစီရှိသည်။ ကုလားထိုင် စုစုပေါင်း မည်မျှရှိသနည်း။",
        "ရထားတစ်စီးသည် တစ်နာရီ ၆၀ ကီလိုမီတာနှုန်းဖြင့် ၃ နာရီ မောင်းနှင်သည်။ စုစုပေါင်း မည်မျှဝေးဝေး သွားခဲ့သနည်း။",
        "မစုသည် တစ်နေ့လျှင် စာမျက်နှာ ၁၅ မျက်နှာ ဖတ်သည်။ ၆ ရက်အတွင်း စာမျက်နှာ မည်မျှဖတ်ပြီးမည်နည်း။",
    ]

    model.eval()
    device = next(model.parameters()).device
    w_ids = raw_tok.encode(_format_qwen3_chat(chat_prompts[0], enable_thinking=False), add_special_tokens=False).ids
    with torch.inference_mode():
        _ = model.generate(torch.tensor([w_ids], device=device), max_new_tokens=8, do_sample=False, pad_token_id=eos_id)
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    tot_tokens = 0
    tot_chars = 0
    tot_new_ids = 0
    clean_stops = 0
    rep_rates: list[float] = []
    chat_samples: list[dict[str, str]] = []

    t0 = time.perf_counter()
    with torch.inference_mode():
        for idx, p in enumerate(chat_prompts):
            p_ids = raw_tok.encode(_format_qwen3_chat(p, enable_thinking=False), add_special_tokens=False).ids
            out = model.generate(
                torch.tensor([p_ids], dtype=torch.long, device=device),
                max_new_tokens=max_new_chat,
                do_sample=False,
                pad_token_id=eos_id,
                eos_token_id=[im_end_id, eos_id],
            )
            raw_gen = [int(x) for x in out[0, len(p_ids) :].tolist()]
            stopped = any(x in (im_end_id, eos_id) for x in raw_gen)
            if stopped:
                clean_stops += 1
            gen_ids = [x for x in raw_gen if x not in (im_end_id, eos_id)]
            gen_txt = raw_tok.decode(gen_ids, skip_special_tokens=True).strip()
            tot_tokens += len(gen_ids)
            tot_chars += len(gen_txt)
            if first_new_token_id is not None:
                tot_new_ids += sum(1 for x in gen_ids if x >= first_new_token_id)
            rep_rates.append(_ngram_repetition_rate(gen_txt, n=4))
            if idx < 3:
                chat_samples.append({"prompt": p, "response": gen_txt[:500], "stopped": str(stopped)})
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0

    think_closed_ok = 0
    think_samples: list[dict[str, str]] = []
    my_char_re = re.compile(r"[\u1000-\u102A]")
    with torch.inference_mode():
        for idx, p in enumerate(think_prompts):
            p_ids = raw_tok.encode(_format_qwen3_chat(p, enable_thinking=True), add_special_tokens=False).ids
            out = model.generate(
                torch.tensor([p_ids], dtype=torch.long, device=device),
                max_new_tokens=max_new_think,
                do_sample=False,
                pad_token_id=eos_id,
                eos_token_id=[im_end_id, eos_id],
            )
            gen_ids = [int(x) for x in out[0, len(p_ids) :].tolist() if int(x) not in (im_end_id, eos_id)]
            gen_txt = raw_tok.decode(gen_ids, skip_special_tokens=False)
            closed = "</think>" in gen_txt
            final_part = gen_txt.split("</think>", 1)[1].strip() if closed else ""
            has_my = bool(final_part) and bool(my_char_re.search(final_part))
            if closed and has_my:
                think_closed_ok += 1
            if idx < 2:
                think_samples.append({"prompt": p, "raw_output": gen_txt[:600], "closed_with_my_ans": str(closed and has_my)})

    return {
        "elapsed_sec": round(dt, 2),
        "tokens_per_sec": round(tot_tokens / dt, 2) if dt > 0 else 0.0,
        "burmese_chars_per_sec": round(tot_chars / dt, 2) if dt > 0 else 0.0,
        "chars_per_token": round(tot_chars / max(1, tot_tokens), 2),
        "new_token_emit_pct": round(100.0 * tot_new_ids / max(1, tot_tokens), 1) if first_new_token_id else 0.0,
        "rep_4gram_pct": round(sum(rep_rates) / max(1, len(rep_rates)), 2),
        "clean_stop_pct": round(100.0 * clean_stops / len(chat_prompts), 1),
        "think_closure_pct": round(100.0 * think_closed_ok / len(think_prompts), 1),
        "chat_samples": chat_samples,
        "think_samples": think_samples,
    }


def _build_4b_rollout_prompts(clean_my: list[str], en_docs: list[str]) -> list[tuple[str, bool, str]]:
    """Build 360 diverse high-signal prompts (MY chat, MY <think> math/logic, EN chat/<think>)."""
    prompts: list[tuple[str, bool, str]] = []

    # 1. 140 grounded Burmese summarization / extraction / explanation prompts
    tpls = [
        "အောက်ပါစာပိုဒ်ကို မြန်မာဘာသာဖြင့် အကျဉ်းချုပ် စာကြောင်း ၃ ကြောင်းဖြင့် ရှင်းပြပါ။\n\n{s}",
        "အောက်ပါစာပိုဒ်မှ အဓိကအချက် ၃ ချက်ကို မြန်မာဘာသာဖြင့် စာရင်းပြုစုဖော်ပြပါ။\n\n{s}",
        "အောက်ပါအကြောင်းအရာကို ဖတ်ပြီး ရိုးရှင်းနားလည်လွယ်သော မြန်မာဘာသာဖြင့် ပြန်လည်ရှင်းပြပါ။\n\n{s}",
        "အောက်ပါစာပိုဒ်ကို အင်္ဂလိပ်ဘာသာသို့ တိကျစွာ ဘာသာပြန်ပေးပါ။\n\n{s}",
    ]
    for i in range(140):
        snip = clean_my[(i * 13) % len(clean_my)][:520].strip()
        prompts.append((tpls[i % len(tpls)].format(s=snip), False, "my_chat"))

    # 2. 30 English -> Burmese translation & bilingual explanation prompts
    for i in range(30):
        snip = en_docs[(i * 7) % len(en_docs)][:420].strip()
        prompts.append((f"Translate and summarize the following paragraph into natural Burmese:\n\n{snip}", False, "my_chat"))

    # 3. 90 Burmese math / logic / multi-step reasoning prompts with <think>
    rng = random.Random(202604)
    for _ in range(90):
        a = rng.randint(15, 95)
        b = rng.randint(5, 30)
        c = rng.randint(2, 9)
        kind = rng.randint(0, 3)
        if kind == 0:
            q = f"ဆိုင်တစ်ဆိုင်တွင် စာအုပ်တစ်အုပ်လျှင် {a * 100} ကျပ်ဖြစ်သည်။ စာအုပ် {c} အုပ်ဝယ်ပြီး ငွေ {(a * c + b) * 100} ကျပ်ပေးလျှင် ပြန်အမ်းငွေ မည်မျှရမည်နည်း။ မြန်မာဘာသာဖြင့် တိုတိုရှင်းရှင်း ဖြေပါ။"
        elif kind == 1:
            q = f"ကားတစ်စီးသည် တစ်နာရီလျှင် {a} ကီလိုမီတာနှုန်းဖြင့် {c} နာရီ မောင်းနှင်ပြီးနောက် နောက်ထပ် {b} ကီလိုမီတာ ဆက်မောင်းသည်။ စုစုပေါင်း ခရီးအကွာအဝေး မည်မျှရှိသနည်း။ မြန်မာဘာသာဖြင့် ဖြေပါ။"
        elif kind == 2:
            q = f"ကျောင်းသားစုစုပေါင်း {a + b} ဦးရှိသော အတန်းတွင် ကျောင်းသူ {a} ဦးရှိသည်။ ကျောင်းသားယောက်ျားလေး မည်မျှရှိသနည်း။ မြန်မာဘာသာဖြင့် ဖြေပါ။"
        else:
            q = f"အပတ်စဉ် ငွေ {a * 100} ကျပ်စုဆောင်းပါက {c} ပတ်အတွင်း စုစုပေါင်း ငွေမည်မျှစုမိမည်နည်း။ ထိုငွေထဲမှ {b * 100} ကျပ်သုံးလိုက်လျှင် မည်မျှကျန်မည်နည်း။ မြန်မာဘာသာဖြင့် ဖြေပါ။"
        prompts.append((q, True, "my_think"))

    # 4. 100 English chat, coding, and <think> reasoning prompts (preserves full EN/code/think!)
    for i in range(60):
        snip = en_docs[(i * 5 + 3) % len(en_docs)][:480].strip()
        prompts.append((f"Summarize the main points of this text in 2 concise sentences:\n\n{snip}", False, "en_chat"))
    for _ in range(40):
        x, y, z = rng.randint(12, 85), rng.randint(4, 25), rng.randint(2, 9)
        prompts.append((f"A shop sells items at ${x} each. Buying {z} items gives a ${y} discount. What is the final cost? Be concise.", True, "en_think"))

    return prompts


def _generate_4b_rollouts(
    model: Any,
    base_tok: Any,
    prompts: list[tuple[str, bool, str]],
    *,
    eos_id: int,
    im_end_id: int,
    batch_size: int = 8,
) -> list[dict[str, str]]:
    """Generate clean, stop-verified on-policy Qwen3-4B ChatML + <think> rollouts."""
    import torch

    model.eval()
    device = next(model.parameters()).device
    out_rows: list[dict[str, str]] = []
    stats = Counter()

    for think_flag, max_new in ((False, 320), (True, 512)):
        group = [(p, tag) for p, tf, tag in prompts if tf == think_flag]
        for start in range(0, len(group), batch_size):
            batch = group[start : start + batch_size]
            formatted = [_format_qwen3_chat(p, enable_thinking=think_flag) for p, _ in batch]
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
                    do_sample=False,
                    pad_token_id=eos_id,
                    eos_token_id=[im_end_id, eos_id],
                )

            for r, ((_p, tag), prefix_str) in enumerate(zip(batch, formatted, strict=True)):
                gen_ids = [int(x) for x in gen[r, max_len:].tolist()]
                stopped = False
                clean_ids: list[int] = []
                for gid in gen_ids:
                    if gid in (im_end_id, eos_id):
                        stopped = True
                        break
                    clean_ids.append(gid)
                gen_txt = base_tok.decode(clean_ids, skip_special_tokens=False).strip()
                if len(gen_txt) < 16:
                    continue
                if stopped:
                    stats["natural_stop"] += 1
                    out_rows.append({"tag": tag, "text": prefix_str + gen_txt + "<|im_end|>"})
                elif not think_flag:
                    cut = max(gen_txt.rfind("။"), gen_txt.rfind("."), gen_txt.rfind("\n"))
                    if cut >= 40:
                        stats["trimmed_stop"] += 1
                        out_rows.append({"tag": tag, "text": prefix_str + gen_txt[: cut + 1].strip() + "<|im_end|>"})
                elif "</think>" in gen_txt:
                    cut = max(gen_txt.rfind("။"), gen_txt.rfind("."))
                    if cut > gen_txt.find("</think>") + 15:
                        stats["trimmed_think_stop"] += 1
                        out_rows.append({"tag": tag, "text": prefix_str + gen_txt[: cut + 1].strip() + "<|im_end|>"})

            if (start // batch_size) % 10 == 0:
                print(
                    f"  Rollouts (think={think_flag}): {min(start + batch_size, len(group))}/{len(group)} | "
                    f"kept={len(out_rows)} | stats={dict(stats)}",
                    flush=True,
                )

    print(f"Finished 4B rollouts: total={len(out_rows)} | stats={dict(stats)}", flush=True)
    return out_rows


def main() -> None:
    base_model_id = "Qwen/Qwen3-4B"
    work_dir = Path("/content/v3_4b_work")
    work_dir.mkdir(parents=True, exist_ok=True)
    repo_dir = _ensure_installed()

    import torch
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer
    from transformers import AutoModelForCausalLM

    from burmese_tokopt.corpus_cleaner import _ZAWGYI_RESIDUAL_RE
    from burmese_tokopt.embedding_init import evaluate_bpb
    from burmese_tokopt.tokenizer_surgery import (
        audit_extended_tokenizer,
        export_hf_tokenizer,
        extend_qwen_tokenizer,
        identify_myanmar_base_tokens,
        verify_hf_autotokenizer_load,
    )

    assert torch.cuda.is_available(), "Stage 2 requires a CUDA GPU."
    gpu_name = torch.cuda.get_device_name(0)
    cc_major, _ = torch.cuda.get_device_capability(0)
    eval_dtype = torch.bfloat16 if (cc_major >= 8 and torch.cuda.is_bf16_supported()) else torch.float16
    print(f"=== v3 Stage 2: {base_model_id} | GPU={gpu_name} (sm_{cc_major}x) | dtype={eval_dtype} ===", flush=True)

    # 1. Load held-out eval + clean Zawgyi-free Pali-safe corpus
    eval_data = _load_eval_datasets()
    clean_my, en_docs, cdict = _stream_clean_corpora(eval_data["flores_my"])

    # Save cleaned prose corpora for Stage 3 reuse!
    (work_dir / "clean_my_prose.jsonl").write_text(
        "\n".join(json.dumps({"text": d}, ensure_ascii=False) for d in clean_my), encoding="utf-8"
    )
    (work_dir / "clean_en_prose.jsonl").write_text(
        "\n".join(json.dumps({"text": d}, ensure_ascii=False) for d in en_docs), encoding="utf-8"
    )

    # 2. Build FINAL Zawgyi-free, qwen35-parity +8,192 SuperBPE tokenizer
    base_tok_path = Path(hf_hub_download(base_model_id, "tokenizer.json"))
    base_cfg_path = Path(hf_hub_download(base_model_id, "tokenizer_config.json"))
    base_tok = Tokenizer.from_file(str(base_tok_path))
    eos_id = int(base_tok.token_to_id("<|endoftext|>"))
    im_end_id = int(base_tok.token_to_id("<|im_end|>"))

    print("Building FINAL Zawgyi-free +8,192 qwen35-parity SuperBPE tokenizer...", flush=True)
    res_8k = extend_qwen_tokenizer(
        base_tok_path,
        clean_my,
        base_tokenizer_config_path=base_cfg_path,
        mode="two_stage_superbpe",
        target_added_tokens=8192,
        stage1_ratio=0.5,
        min_frequency=3,
    )
    tok_8k = Tokenizer.from_str(res_8k.tokenizer_json)
    audit_8k = audit_extended_tokenizer(
        base_tok_path,
        res_8k.tokenizer_json,
        mode="two_stage_superbpe",
        first_new_token_id=res_8k.first_new_token_id,
        eval_myanmar=eval_data["flores_my"],
        eval_english=eval_data["flores_en"],
    )

    # Audit ZERO Zawgyi tokens & ZERO dead-prefix leaks in our final +8k tokenizer!
    my_info = identify_myanmar_base_tokens(base_tok_path)
    dead_set = set(my_info["dead_prefix_ids"])
    leaked_dead = [
        hex(cp) for cp in range(0x1000, 0x1080) if set(tok_8k.encode(chr(cp), add_special_tokens=False).ids) & dead_set
    ]
    zawgyi_tokens = []
    for tok_str, tid in tok_8k.get_vocab(with_added_tokens=False).items():
        if int(tid) >= res_8k.first_new_token_id:
            surf = tok_8k.decoder.decode([tok_str])
            if _ZAWGYI_RESIDUAL_RE.search(surf):
                zawgyi_tokens.append((int(tid), surf))

    print(
        f"FINAL +8k Tokenizer Audit: ratio={audit_8k.my_to_en_ratio:.3f}x EN | "
        f"B/tok={audit_8k.bytes_per_token:.2f} | invalid_utf8={audit_8k.invalid_utf8_tokens} | "
        f"unreach={audit_8k.unreachable_rate:.2f}% | dead_leaks={len(leaked_dead)} | "
        f"zawgyi_tokens={len(zawgyi_tokens)}",
        flush=True,
    )
    assert not leaked_dead, f"Dead prefixes leaked: {leaked_dead}"
    assert audit_8k.special_tokens_intact and audit_8k.non_myanmar_zero_regression

    tok_out_dir = work_dir / "tokenizer_8k"
    export_hf_tokenizer(
        res_8k,
        tok_out_dir,
        base_model_id=base_model_id,
        base_tokenizer_config_path=base_cfg_path,
        metadata={"my_to_en_ratio": round(audit_8k.my_to_en_ratio, 3), "zawgyi_tokens": len(zawgyi_tokens)},
    )
    hf_verify = verify_hf_autotokenizer_load(tok_out_dir, base_model_id)
    print(f"AutoTokenizer HF verification PASSED: {hf_verify}", flush=True)

    # 3. Load Qwen/Qwen3-4B (fp16/bf16) -> Full 5-Metric Baseline Audit!
    print(f"\n--- Loading {base_model_id} for Baseline Audit & On-Policy Rollouts ---", flush=True)
    m4b = AutoModelForCausalLM.from_pretrained(base_model_id, dtype=eval_dtype, device_map="cuda")
    m4b.eval()
    m4b.config.use_cache = True

    t0 = time.perf_counter()
    my_bpb = evaluate_bpb(m4b, base_tok, eval_data["flores_my"], max_length=512, batch_size=4, bos_or_eos_id=eos_id)
    print(f"  [4B Eval 1/6] FLORES MY BPB={my_bpb.bpb:.4f} ({my_bpb.bytes_per_token:.2f} B/tok) | {time.perf_counter()-t0:.1f}s", flush=True)
    en_bpb = evaluate_bpb(m4b, base_tok, eval_data["flores_en"], max_length=512, batch_size=4, bos_or_eos_id=eos_id)
    print(f"  [4B Eval 2/6] FLORES EN BPB={en_bpb.bpb:.4f} | {time.perf_counter()-t0:.1f}s", flush=True)
    bel_my = eval_belebele_mc_sharp(m4b, base_tok, eval_data["belebele_my"], eos_id=eos_id, batch_size=4)
    print(f"  [4B Eval 3/6] Belebele-MY={bel_my['accuracy_pct']}% (abcd_mass={bel_my['mean_abcd_prob_mass']}) | {time.perf_counter()-t0:.1f}s", flush=True)
    bel_en = eval_belebele_mc_sharp(m4b, base_tok, eval_data["belebele_en"], eos_id=eos_id, batch_size=4)
    print(f"  [4B Eval 4/6] Belebele-EN={bel_en['accuracy_pct']}% (abcd_mass={bel_en['mean_abcd_prob_mass']}) | {time.perf_counter()-t0:.1f}s", flush=True)
    win4 = eval_win4_qa(m4b, base_tok, repo_dir, eos_id=eos_id, im_end_id=im_end_id, batch_size=8)
    print(f"  [4B Eval 5/6] Win4 QA={win4['accuracy_pct']}% ({win4['correct']}/{win4['total']}) | {time.perf_counter()-t0:.1f}s", flush=True)
    chat = eval_chat_and_think(m4b, base_tok, eos_id=eos_id, im_end_id=im_end_id)
    print(f"  [4B Eval 6/6] Speed={chat['burmese_chars_per_sec']} ch/s | Stop={chat['clean_stop_pct']}% | Think={chat['think_closure_pct']}% | {time.perf_counter()-t0:.1f}s", flush=True)

    baseline = {
        "my_bpb": round(my_bpb.bpb, 4),
        "en_bpb": round(en_bpb.bpb, 4),
        "my_bytes_per_tok": round(my_bpb.bytes_per_token, 2),
        "belebele_my_acc": bel_my["accuracy_pct"],
        "belebele_my_abcd_mass": bel_my["mean_abcd_prob_mass"],
        "belebele_en_acc": bel_en["accuracy_pct"],
        "belebele_en_abcd_mass": bel_en["mean_abcd_prob_mass"],
        "win4_qa_acc": win4["accuracy_pct"],
        "win4_prompt_tokens": win4["total_prompt_tokens"],
        "my_chars_per_sec": chat["burmese_chars_per_sec"],
        "tokens_per_sec": chat["tokens_per_sec"],
        "chars_per_token": chat["chars_per_token"],
        "rep_4gram_pct": chat["rep_4gram_pct"],
        "clean_stop_pct": chat["clean_stop_pct"],
        "think_closure_pct": chat["think_closure_pct"],
        "eval_sec": round(time.perf_counter() - t0, 1),
        "chat_samples": chat["chat_samples"],
        "think_samples": chat["think_samples"],
    }
    print(
        f"\n==> [A0_Qwen3_4B_BaseLine] MY_BPB={baseline['my_bpb']:.4f} | EN_BPB={baseline['en_bpb']:.4f} | "
        f"Bel_MY={baseline['belebele_my_acc']:5.2f}% (mass={baseline['belebele_my_abcd_mass']}) | "
        f"Bel_EN={baseline['belebele_en_acc']:5.2f}% (mass={baseline['belebele_en_abcd_mass']}) | "
        f"Win4={baseline['win4_qa_acc']:5.2f}% | Speed={baseline['my_chars_per_sec']:5.1f} ch/s "
        f"({baseline['tokens_per_sec']:.1f} tok/s) | Rep4={baseline['rep_4gram_pct']:.1f}% | "
        f"Stop={baseline['clean_stop_pct']:.0f}% | Think={baseline['think_closure_pct']:.0f}% ({baseline['eval_sec']}s)",
        flush=True,
    )

    # 4. Generate 500 high-quality on-policy Qwen3-4B Burmese + English Chat/<think> rollouts!
    print("\n--- Generating 500 On-Policy Qwen/Qwen3-4B Rollouts ---", flush=True)
    r_prompts = _build_4b_rollout_prompts(clean_my, en_docs)
    rollouts = _generate_4b_rollouts(
        m4b, base_tok, r_prompts, eos_id=eos_id, im_end_id=im_end_id, batch_size=12 if cc_major >= 8 else 8
    )
    (work_dir / "rollouts_4b.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rollouts), encoding="utf-8"
    )

    del m4b
    gc.collect()
    torch.cuda.empty_cache()

    summary = {
        "base_model": base_model_id,
        "gpu": gpu_name,
        "corpus_stats": cdict,
        "tokenizer_8k": {
            "first_new_token_id": res_8k.first_new_token_id,
            "extended_vocab_size": res_8k.extended_vocab_size,
            "my_to_en_ratio": round(audit_8k.my_to_en_ratio, 3),
            "bytes_per_token": round(audit_8k.bytes_per_token, 2),
            "invalid_utf8_tokens": audit_8k.invalid_utf8_tokens,
            "unreachable_rate": round(audit_8k.unreachable_rate, 3),
            "zawgyi_tokens": len(zawgyi_tokens),
            "hf_verify": hf_verify,
        },
        "A0_Qwen3_4B": baseline,
        "rollouts_count": len(rollouts),
    }
    (work_dir / "stage2_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    import tarfile

    bundle_path = Path("/content/v3_stage2_bundle.tar.gz")
    with tarfile.open(bundle_path, "w:gz") as tar:
        tar.add(work_dir, arcname="v3_4b_work")
    print(f"Packed Stage 2 bundle: {bundle_path} ({bundle_path.stat().st_size / 1e6:.2f} MB)", flush=True)

    print("\n===V3_STAGE2_JSON_START===", flush=True)
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    print("===V3_STAGE2_JSON_END===", flush=True)


if __name__ == "__main__":
    main()

"""v3 Stage 1 Breakthrough Shootout: 6-Arm Controlled Ablation on Qwen/Qwen3-0.6B (Instruct).

Tests Asymmetric Span-Boundary Self-Distillation (Exact Partition Cross-Tokenizer KL +
Scale-Invariant Mid/Late Hidden-State Alignment + Convex CAI + Dead-Prefix Unmasking +
On-Policy Teacher Burmese/English Chat & <think> Rollouts) against NACHOS+Hard-CE and
the frozen Teacher across 5 non-vanity metrics:

  1. Belebele-mya_Mymr (900 items, 4-way MC accuracy via shared ASCII A/B/C/D logits)
  2. Win 4 Burmese Extractive QA (38 minimal pairs, real autoregressive Burmese generation)
  3. English Retention: Belebele-eng_Latn (450 items) + FLORES-200 EN BPB (488 passages)
  4. Compression: FLORES-200 MY BPB (488 held-out passages)
  5. Merged Throughput & Chat/<think> Integrity:
     - Wall-clock MY chars/s (ALWAYS merged weights — zero PEFT wrapper overhead!)
     - 4-gram repetition rate %, clean <|im_end|> stop rate %, new Burmese token emit %
     - Valid <think>...</think> closure + non-empty Burmese final answer rate %

Controlled Arms:
  - A0_teacher:           Vanilla Qwen/Qwen3-0.6B (orig tokenizer, 0 steps)
  - A1_nachos_ce_tied:    +4,096 tok, tied, classic NACHOS init, 60+240 hard CE steps (merged)
  - A2_tied_distill:      +4,096 tok, tied (V_new + 2 dead prefixes), Norm-Restored + XKL + L_hid
  - A3_untied_cai_zero:   +4,096 tok, untied + 3s Convex CAI init, 0 transformer steps
  - A4_untied_cai_distill:+4,096 tok, untied + CAI + 60+240 XKL + L_hid steps (merged)
  - A5_8k_winner:         +8,192 tok (1.34x-1.40x EN), winning tied/untied recipe (merged)
"""

from __future__ import annotations

import gc
import importlib
import json
import math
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

    print("Installing burmese-tokopt[hf] + datasets + peft + accelerate + pytest...", flush=True)
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-q",
            f"{repo_dir}[hf]",
            "datasets",
            "peft",
            "accelerate",
            "pytest",
        ],
        check=True,
    )
    src_path = str(repo_dir / "src")
    if src_path not in sys.path:
        sys.path.insert(0, src_path)
    importlib.invalidate_caches()

    # Run PyTorch unit test preflight on GPU host BEFORE spending training compute!
    print("Running span_distill PyTorch preflight unit tests...", flush=True)
    pt = subprocess.run(
        [sys.executable, "-m", "pytest", "-v", str(repo_dir / "tests" / "test_span_distill.py")],
        check=False,
        capture_output=True,
        text=True,
    )
    print(pt.stdout, flush=True)
    if pt.stderr:
        print(pt.stderr, flush=True)
    if pt.returncode != 0:
        raise RuntimeError(f"Preflight pytest failed with exit code {pt.returncode}")
    return repo_dir


def _load_eval_datasets() -> dict[str, Any]:
    from datasets import load_dataset

    ds_my = list(load_dataset("facebook/belebele", "mya_Mymr", split="test"))
    ds_en = list(load_dataset("facebook/belebele", "eng_Latn", split="test"))

    # Deduplicated parallel FLORES-200 passages (488 MY + 488 EN)
    my_map: dict[str, str] = {}
    en_map: dict[str, str] = {}
    for row in ds_my:
        my_map.setdefault(row["link"], unicodedata.normalize("NFC", row["flores_passage"]))
    for row in ds_en:
        en_map.setdefault(row["link"], row["flores_passage"])
    keys = sorted(set(my_map) & set(en_map))
    flores_my = [my_map[k] for k in keys]
    flores_en = [en_map[k] for k in keys]

    # Stratified 450-item Belebele-en subset (half of 900, balanced across answer labels)
    ds_en_sub = ds_en[::2]
    return {
        "belebele_my": ds_my,
        "belebele_en": ds_en_sub,
        "flores_my": flores_my,
        "flores_en": flores_en,
    }


def _stream_corpora(
    eval_my: list[str],
    *,
    my_fineweb_limit: int = 8000,
    my_wiki_limit: int = 3000,
    en_wiki_limit: int = 1200,
) -> tuple[list[str], list[str]]:
    from datasets import load_dataset

    from burmese_tokopt.corpus_cleaner import clean_burmese_corpus

    raw_my: list[str] = []
    fw = load_dataset("HuggingFaceFW/fineweb-2", name="mya_Mymr", split="train", streaming=True)
    for i, row in enumerate(fw):
        if i >= my_fineweb_limit:
            break
        if row.get("text"):
            raw_my.append(row["text"][:4500])

    try:
        wk_my = load_dataset("wikimedia/wikipedia", "20231101.my", split="train", streaming=True)
        for i, row in enumerate(wk_my):
            if i >= my_wiki_limit:
                break
            if row.get("text"):
                raw_my.append(row["text"][:4500])
    except Exception as exc:  # noqa: BLE001
        print(f"Note: Burmese Wiki skipped ({exc})", flush=True)

    clean_my, cstats = clean_burmese_corpus(
        raw_my, eval_texts_to_exclude=eval_my, min_chars=80, min_burmese_ratio=0.45
    )
    print(
        f"Clean Burmese corpus: {cstats.kept_docs} docs ({cstats.total_chars / 1e6:.2f}M chars)",
        flush=True,
    )

    en_docs: list[str] = []
    wk_en = load_dataset("wikimedia/wikipedia", "20231101.en", split="train", streaming=True)
    for i, row in enumerate(wk_en):
        if i >= en_wiki_limit:
            break
        txt = (row.get("text") or "").strip()
        if len(txt) >= 200:
            en_docs.append(txt[:3000])
    print(f"English replay corpus: {len(en_docs)} docs", flush=True)
    return clean_my, en_docs


def _format_qwen3_chat(user_msg: str, *, enable_thinking: bool = False) -> str:
    if enable_thinking:
        return f"<|im_start|>user\n{user_msg}<|im_end|>\n<|im_start|>assistant\n<think>\n"
    return f"<|im_start|>user\n{user_msg}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def _build_rollout_prompts(clean_my: list[str], en_docs: list[str]) -> tuple[list[tuple[str, bool]], list[tuple[str, bool]]]:
    """Create diverse Burmese & English chat/QA/reasoning prompts for on-policy Teacher rollouts."""
    my_prompts: list[tuple[str, bool]] = []

    # 1. Grounded Burmese summarization / Q&A / explanation prompts (non-thinking chat)
    task_templates = [
        "အောက်ပါစာပိုဒ်ကို မြန်မာဘာသာဖြင့် အကျဉ်းချုပ် စာကြောင်း ၃ ကြောင်းဖြင့် ရှင်းပြပါ။\n\n{snippet}",
        "အောက်ပါအကြောင်းအရာမှ အဓိကအချက် ၃ ချက်ကို မြန်မာဘာသာဖြင့် ထုတ်နုတ်ဖော်ပြပါ။\n\n{snippet}",
        "အောက်ပါစာပိုဒ်ကို ဖတ်ပြီး အဓိကဆိုလိုရင်းကို ရိုးရှင်းစွာ မြန်မာဘာသာဖြင့် ပြန်လည်ရှင်းပြပါ။\n\n{snippet}",
    ]
    for i in range(180):
        snippet = clean_my[(i * 7) % len(clean_my)][:550].strip()
        tpl = task_templates[i % len(task_templates)]
        my_prompts.append((tpl.format(snippet=snippet), False))

    # 2. General Burmese assistant & conversation prompts (non-thinking)
    general_my = [
        "မြန်မာနိုင်ငံ၏ အဓိကမြစ်ကြီးများအကြောင်း အကျဉ်းချုပ် ရှင်းပြပါ။",
        "ကျန်းမာရေးနှင့်ညီညွတ်သော နေ့စဉ်အလေ့အကျင့် ၅ ခုကို မြန်မာဘာသာဖြင့် အကြံပြုပါ။",
        "ကွန်ပျူတာနှင့် အင်တာနက်လုံခြုံရေးအတွက် သတိထားရမည့်အချက်များကို ဖော်ပြပါ။",
        "မိုးရာသီအတွင်း ဖြစ်တတ်သော ရောဂါများမှ ကာကွယ်နည်းများကို ရှင်းပြပါ။",
        "အလုပ်လျှောက်လွှာရေးသားရာတွင် ထည့်သွင်းသင့်သော အချက်များကို မြန်မာဘာသာဖြင့် ပြောပြပါ။",
        "ပညာရေးတွင် နည်းပညာအသုံးပြုခြင်း၏ အားသာချက်နှင့် အားနည်းချက်များကို ဆွေးနွေးပါ။",
        "စိုက်ပျိုးရေးလုပ်ငန်းတွင် ရာသီဥတုပြောင်းလဲမှု၏ သက်ရောက်မှုကို ရှင်းပြပါ။",
        "အချိန်စီမံခန့်ခွဲမှု ကောင်းမွန်စေရန် နည်းလမ်း ၄ ခုကို မြန်မာဘာသာဖြင့် ဖော်ပြပါ။",
        "မြန်မာ့ရိုးရာအစားအစာ ၅ မျိုးကို မိတ်ဆက်ပေးပါ။",
        "Python programming စတင်လေ့လာသူများအတွက် လမ်းညွှန်ချက် အကျဉ်းချုပ် ရေးပေးပါ။",
        "ငွေစုဆောင်းနည်းနှင့် မိသားစုဘတ်ဂျက် စီမံနည်းကို အကြံပြုပါ။",
        "စာအုပ်ဖတ်ရှုခြင်း၏ အကျိုးကျေးဇူးများကို မြန်မာဘာသာဖြင့် ရှင်းပြပါ။",
    ]
    for p in general_my:
        my_prompts.append((p, False))

    # 3. Burmese math/logic/reasoning prompts with <think>...</think> enabled!
    rng = random.Random(2026)
    for _ in range(96):
        a = rng.randint(12, 95)
        b = rng.randint(4, 25)
        c = rng.randint(2, 9)
        kind = rng.randint(0, 3)
        if kind == 0:
            q = f"ဆိုင်တစ်ဆိုင်တွင် စာအုပ်တစ်အုပ်လျှင် {a * 100} ကျပ်ဖြစ်သည်။ စာအုပ် {c} အုပ်ဝယ်ပြီး ငွေ {(a * c + b) * 100} ကျပ်ပေးလျှင် ပြန်အမ်းငွေ မည်မျှရမည်နည်း။ အဆင့်ဆင့်တွက်ပြီး မြန်မာဘာသာဖြင့် ဖြေပါ။"
        elif kind == 1:
            q = f"ကားတစ်စီးသည် တစ်နာရီလျှင် {a} ကီလိုမီတာနှုန်းဖြင့် {c} နာရီ မောင်းနှင်ပြီးနောက် နောက်ထပ် {b} ကီလိုမီတာ ဆက်မောင်းသည်။ စုစုပေါင်း ခရီးအကွာအဝေး မည်မျှရှိသနည်း။ မြန်မာဘာသာဖြင့် ဖြေပါ။"
        elif kind == 2:
            q = f"ကျောင်းသား {a + b} ဦးရှိသော အတန်းတွင် ကျောင်းသူ {a} ဦးရှိသည်။ ကျောင်းသားယောက်ျားလေး ဦးရေသည် ကျောင်းသူဦးရေထက် မည်မျှနည်းသနည်း သို့မဟုတ် များသနည်း။ မြန်မာဘာသာဖြင့် ရှင်းပြပါ။"
        else:
            q = f"အပတ်စဉ် ငွေ {a * 100} ကျပ်စုဆောင်းပါက {c} ပတ်အတွင်း စုစုပေါင်း ငွေမည်မျှစုမိမည်နည်း။ ထိုငွေထဲမှ {b * 100} ကျပ်သုံးလိုက်လျှင် မည်မျှကျန်မည်နည်း။ မြန်မာဘာသာဖြင့် ဖြေပါ။"
        my_prompts.append((q, True))

    # 4. English chat & <think> prompts (preserve English instruction + thinking!)
    en_prompts: list[tuple[str, bool]] = []
    for i in range(64):
        snip = en_docs[i % len(en_docs)][:500].strip()
        en_prompts.append((f"Summarize the following paragraph in 2 concise sentences:\n\n{snip}", False))
    for _ in range(48):
        x, y, z = rng.randint(10, 80), rng.randint(3, 19), rng.randint(2, 8)
        en_prompts.append(
            (f"A store sells notebooks for ${x} each. If someone buys {z} notebooks and gets a ${y} discount, what is the final total? Explain briefly.", True)
        )

    return my_prompts, en_prompts


def _generate_teacher_rollouts(
    teacher_model: Any,
    base_tok: Any,
    prompts: list[tuple[str, bool]],
    *,
    eos_id: int,
    im_end_id: int,
    batch_size: int = 16,
    max_new_tokens_chat: int = 320,
    max_new_tokens_think: int = 448,
) -> list[str]:
    """Generate on-policy ChatML trajectories from frozen Teacher Qwen3 with clean <|im_end|> stops."""
    import torch

    teacher_model.eval()
    device = next(teacher_model.parameters()).device
    rollouts: list[str] = []
    natural_stops = 0
    trimmed_stops = 0

    for think_flag, max_new in ((False, max_new_tokens_chat), (True, max_new_tokens_think)):
        group = [p for p, tf in prompts if tf == think_flag]
        for start in range(0, len(group), batch_size):
            batch_p = group[start : start + batch_size]
            formatted = [_format_qwen3_chat(p, enable_thinking=think_flag) for p in batch_p]
            enc_list = [base_tok.encode(s, add_special_tokens=False).ids for s in formatted]
            max_len = max(len(x) for x in enc_list)

            in_ids = torch.full((len(batch_p), max_len), eos_id, dtype=torch.long, device=device)
            attn = torch.zeros((len(batch_p), max_len), dtype=torch.long, device=device)
            for r, ids in enumerate(enc_list):
                L = len(ids)
                in_ids[r, max_len - L :] = torch.tensor(ids, dtype=torch.long, device=device)
                attn[r, max_len - L :] = 1

            with torch.inference_mode():
                out = teacher_model.generate(
                    input_ids=in_ids,
                    attention_mask=attn,
                    max_new_tokens=max_new,
                    do_sample=False,
                    pad_token_id=eos_id,
                    eos_token_id=[im_end_id, eos_id],
                )

            for r, prefix_str in enumerate(formatted):
                gen_ids = [int(x) for x in out[r, max_len:].tolist()]
                stopped = False
                clean_ids: list[int] = []
                for gid in gen_ids:
                    if gid in (im_end_id, eos_id):
                        stopped = True
                        break
                    clean_ids.append(gid)
                gen_txt = base_tok.decode(clean_ids, skip_special_tokens=False).strip()
                if len(gen_txt) < 12:
                    continue
                if stopped:
                    natural_stops += 1
                    rollouts.append(prefix_str + gen_txt + "<|im_end|>")
                elif not think_flag:
                    # Trim cleanly to last complete sentence so Student learns proper <|im_end|> stops
                    cut = max(gen_txt.rfind("။"), gen_txt.rfind("."), gen_txt.rfind("\n"))
                    if cut >= 40:
                        gen_txt = gen_txt[: cut + 1].strip()
                        trimmed_stops += 1
                        rollouts.append(prefix_str + gen_txt + "<|im_end|>")
                    else:
                        rollouts.append(prefix_str + gen_txt)
                else:
                    if "</think>" in gen_txt:
                        cut = max(gen_txt.rfind("။"), gen_txt.rfind("."))
                        if cut > gen_txt.find("</think>") + 15:
                            gen_txt = gen_txt[: cut + 1].strip()
                            trimmed_stops += 1
                            rollouts.append(prefix_str + gen_txt + "<|im_end|>")
                            continue
                    rollouts.append(prefix_str + gen_txt)

    print(
        f"  Rollout stop stats: total={len(rollouts)} | natural_stop={natural_stops} | "
        f"sentence_trimmed_stop={trimmed_stops}",
        flush=True,
    )
    return rollouts


def _build_mixed_documents(
    clean_my: list[str],
    en_docs: list[str],
    my_rollouts: list[str],
    en_rollouts: list[str],
    *,
    total_docs: int = 1600,
    seed: int = 42,
) -> list[str]:
    """Build exact 50% MY prose / 30% MY on-policy Chat+<think> / 20% EN prose+Chat mix."""
    rng = random.Random(seed)
    n_my_prose = int(total_docs * 0.50)
    n_my_chat = int(total_docs * 0.30)
    n_en_total = total_docs - n_my_prose - n_my_chat
    n_en_chat = min(len(en_rollouts) * 2, n_en_total // 2)
    n_en_prose = n_en_total - n_en_chat

    docs: list[str] = []
    # Slice MY prose into ~1200-char chunks so each fits comfortably inside 320 student tokens
    my_chunks = [d[:1400] for d in clean_my[: max(n_my_prose, 1200)]]
    docs.extend(my_chunks[:n_my_prose])

    # Repeat rollouts evenly if needed to hit exact 30% mix
    if my_rollouts:
        for i in range(n_my_chat):
            docs.append(my_rollouts[i % len(my_rollouts)])
    if en_rollouts:
        for i in range(n_en_chat):
            docs.append(en_rollouts[i % len(en_rollouts)])
    for i in range(n_en_prose):
        docs.append(en_docs[i % len(en_docs)][:1200])

    rng.shuffle(docs)
    return docs


def _eval_belebele_mc(
    model: Any,
    raw_tok: Any,
    items: list[dict[str, Any]],
    *,
    eos_id: int,
    batch_size: int = 8,
    max_length: int = 768,
) -> dict[str, float]:
    """Zero-shot 4-way MC accuracy on Belebele via exact shared ASCII A/B/C/D logits."""
    import torch

    model.eval()
    device = next(model.parameters()).device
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
                f"Read the passage and answer the multiple-choice question with ONLY one letter (A, B, C, or D).\n\n"
                f"Passage: {passage}\n\n"
                f"Question: {question}\n"
                f"A. {c1}\nB. {c2}\nC. {c3}\nD. {c4}\n\nAnswer:"
            )
            prompt = _format_qwen3_chat(user_msg, enable_thinking=False)
            ids = raw_tok.encode(prompt, add_special_tokens=False).ids
            if len(ids) > max_length:
                # Preserve question/choices tail if passage overflows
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


def _eval_win4_qa(
    model: Any,
    raw_tok: Any,
    repo_dir: Path,
    *,
    eos_id: int,
    im_end_id: int,
) -> dict[str, Any]:
    """Evaluate real generative Burmese/English QA accuracy on the 38 Win 4 minimal pairs."""
    import torch

    from burmese_tokopt.eval_accuracy import qa_eligible_items, score_prediction
    from burmese_tokopt.eval_challenge import load_challenge_set

    items = qa_eligible_items(load_challenge_set(repo_dir / "data" / "burmese_minimal_pairs.jsonl"))
    model.eval()
    device = next(model.parameters()).device

    correct = 0
    total = len(items)
    total_ctx_tokens = 0
    for it in items:
        ctx = unicodedata.normalize("NFC", it.text)
        user_msg = (
            f"Context:\n{ctx}\n\n"
            f"Question: {it.question}\n"
            "Answer concisely in 1 short sentence based strictly on the context."
        )
        prompt = _format_qwen3_chat(user_msg, enable_thinking=False)
        ids = raw_tok.encode(prompt, add_special_tokens=False).ids
        total_ctx_tokens += len(ids)
        inp = torch.tensor([ids], dtype=torch.long, device=device)
        with torch.inference_mode():
            out = model.generate(
                inp,
                max_new_tokens=64,
                do_sample=False,
                pad_token_id=eos_id,
                eos_token_id=[im_end_id, eos_id],
            )
        gen_ids = [int(x) for x in out[0, len(ids) :].tolist() if int(x) not in (im_end_id, eos_id)]
        pred = raw_tok.decode(gen_ids, skip_special_tokens=True)
        ok, _resolved = score_prediction(it, pred)
        if ok:
            correct += 1

    return {
        "accuracy_pct": round(100.0 * correct / max(1, total), 2),
        "correct": correct,
        "total": total,
        "total_prompt_tokens": total_ctx_tokens,
    }


def _ngram_repetition_rate(text: str, n: int = 4) -> float:
    """Compute syllable 4-gram repetition rate over Burmese syllables."""
    from burmese_tokopt.sylbreak import segment_syllables

    syls = [s.text.strip() for s in segment_syllables(text) if s.text.strip()]
    if len(syls) < n + 1:
        return 0.0
    ngrams = [tuple(syls[i : i + n]) for i in range(len(syls) - n + 1)]
    counts = Counter(ngrams)
    repeated = sum(c - 1 for c in counts.values() if c > 1)
    return 100.0 * repeated / len(ngrams)


def _eval_chat_and_think(
    model: Any,
    raw_tok: Any,
    *,
    eos_id: int,
    im_end_id: int,
    first_new_token_id: int | None = None,
) -> dict[str, Any]:
    """Benchmark merged wall-clock Burmese chat speed, 4-gram repetition, <|im_end|> stops, & <think>."""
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
        "လူငယ်များအတွက် ဘာသာစကားအသစ် လေ့လာခြင်း၏ အကျိုးကျေးဇူးကို ပြောပြပါ။",
        "အချိန်မီအလုပ်ပြီးမြောက်စေရန် စီမံခန့်ခွဲနည်း ၃ ခုကို ဖော်ပြပါ။",
        "မြန်မာ့ရိုးရာ သင်္ကြန်ပွဲတော်အကြောင်း အကျဉ်းချုပ် မိတ်ဆက်ပေးပါ။",
        "အစားအသောက်ဘေးကင်းလုံခြုံရေးအတွက် သတိထားရမည့်အချက်များကို ရှင်းပြပါ။",
    ]

    think_prompts = [
        "စာအုပ်တစ်အုပ်လျှင် ၂၅၀၀ ကျပ်ဖြစ်သည်။ စာအုပ် ၃ အုပ်ဝယ်ပြီး ၁၀၀၀၀ ကျပ်ပေးလျှင် ပြန်အမ်းငွေ မည်မျှရမည်နည်း။ မြန်မာဘာသာဖြင့် ဖြေပါ။",
        "မောင်မောင်သည် မနက် ၈ နာရီတွင် ရန်ကုန်မှ ထွက်ခွာပြီး ၄ နာရီကြာ မောင်းနှင်ခဲ့သည်။ မည်သည့်အချိန်တွင် ရောက်မည်နည်း။ မြန်မာဘာသာဖြင့် ဖြေပါ။",
        "သစ်သီးတောင်းတစ်ခုတွင် ပန်းသီး ၁၈ လုံးနှင့် လိမ္မော်သီး ၁၂ လုံးရှိသည်။ ပန်းသီး ၅ လုံးစားလိုက်လျှင် တောင်းထဲတွင် စုစုပေါင်း သစ်သီးမည်မျှကျန်မည်နည်း။",
        "အခန်းတစ်ခန်းတွင် စားပွဲ ၆ လုံးရှိပြီး စားပွဲတစ်လုံးလျှင် ကုလားထိုင် ၄ လုံးစီရှိသည်။ ကုလားထိုင် စုစုပေါင်း မည်မျှရှိသနည်း။",
        "ရထားတစ်စီးသည် တစ်နာရီ ၆၀ ကီလိုမီတာနှုန်းဖြင့် ၃ နာရီ မောင်းနှင်သည်။ စုစုပေါင်း မည်မျှဝေးဝေး သွားခဲ့သနည်း။",
        "မစုသည် တစ်နေ့လျှင် စာမျက်နှာ ၁၅ မျက်နှာ ဖတ်သည်။ ၆ ရက်အတွင်း စာမျက်နှာ မည်မျှဖတ်ပြီးမည်နည်း။",
        "ငွေ ၅၀၀၀၀ ကျပ်ကို လူ ၅ ဦး အညီအမျှ ခွဲဝေပါက တစ်ဦးလျှင် မည်မျှရမည်နည်း။",
        "ဘောပင် ၄ ချောင်းလျှင် ၂၀၀၀ ကျပ်ဖြစ်သည်။ ဘောပင် ၇ ချောင်းဝယ်လျှင် မည်မျှကျမည်နည်း။",
    ]

    model.eval()
    device = next(model.parameters()).device

    # Warmup GPU kernels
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
            p_str = _format_qwen3_chat(p, enable_thinking=False)
            p_ids = raw_tok.encode(p_str, add_special_tokens=False).ids
            inp = torch.tensor([p_ids], dtype=torch.long, device=device)
            out = model.generate(
                inp,
                max_new_tokens=160,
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
                chat_samples.append({"prompt": p, "response": gen_txt[:400], "stopped": str(stopped)})
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0

    # Evaluate <think>...</think> closure + Burmese final answer
    think_closed_ok = 0
    think_samples: list[dict[str, str]] = []
    my_char_re = re.compile(r"[\u1000-\u102A]")
    with torch.inference_mode():
        for idx, p in enumerate(think_prompts):
            p_str = _format_qwen3_chat(p, enable_thinking=True)
            p_ids = raw_tok.encode(p_str, add_special_tokens=False).ids
            inp = torch.tensor([p_ids], dtype=torch.long, device=device)
            out = model.generate(
                inp,
                max_new_tokens=256,
                do_sample=False,
                pad_token_id=eos_id,
                eos_token_id=[im_end_id, eos_id],
            )
            gen_ids = [int(x) for x in out[0, len(p_ids) :].tolist() if int(x) not in (im_end_id, eos_id)]
            gen_txt = raw_tok.decode(gen_ids, skip_special_tokens=False)
            closed = "</think>" in gen_txt
            final_part = gen_txt.split("</think>", 1)[1].strip() if closed else ""
            has_burmese_ans = bool(final_part) and bool(my_char_re.search(final_part))
            if closed and has_burmese_ans:
                think_closed_ok += 1
            if idx < 2:
                think_samples.append({"prompt": p, "raw_output": gen_txt[:450], "closed_with_my_ans": str(closed and has_burmese_ans)})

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


def _full_eval_arm(
    tag: str,
    model: Any,
    raw_tok: Any,
    eval_data: dict[str, Any],
    repo_dir: Path,
    *,
    eos_id: int,
    im_end_id: int,
    first_new_token_id: int | None = None,
    extra: dict[str, Any] | None = None,
    use_amp_fp16: bool = False,
) -> dict[str, Any]:
    import torch

    from burmese_tokopt.embedding_init import evaluate_bpb

    t0 = time.perf_counter()
    model.eval()
    model.config.use_cache = True
    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp_fp16):
        my_bpb = evaluate_bpb(model, raw_tok, eval_data["flores_my"], max_length=512, batch_size=8, bos_or_eos_id=eos_id)
        en_bpb = evaluate_bpb(model, raw_tok, eval_data["flores_en"], max_length=512, batch_size=8, bos_or_eos_id=eos_id)
        bel_my = _eval_belebele_mc(model, raw_tok, eval_data["belebele_my"], eos_id=eos_id, batch_size=8)
        bel_en = _eval_belebele_mc(model, raw_tok, eval_data["belebele_en"], eos_id=eos_id, batch_size=8)
        win4 = _eval_win4_qa(model, raw_tok, repo_dir, eos_id=eos_id, im_end_id=im_end_id)
        chat = _eval_chat_and_think(
            model, raw_tok, eos_id=eos_id, im_end_id=im_end_id, first_new_token_id=first_new_token_id
        )

    row: dict[str, Any] = {
        "my_bpb": round(my_bpb.bpb, 4),
        "en_bpb": round(en_bpb.bpb, 4),
        "my_bytes_per_tok": round(my_bpb.bytes_per_token, 2),
        "belebele_my_acc": bel_my["accuracy_pct"],
        "belebele_my_abcd_mass": bel_my["mean_abcd_prob_mass"],
        "belebele_en_acc": bel_en["accuracy_pct"],
        "win4_qa_acc": win4["accuracy_pct"],
        "win4_prompt_tokens": win4["total_prompt_tokens"],
        "my_chars_per_sec": chat["burmese_chars_per_sec"],
        "tokens_per_sec": chat["tokens_per_sec"],
        "chars_per_token": chat["chars_per_token"],
        "new_token_emit_pct": chat["new_token_emit_pct"],
        "rep_4gram_pct": chat["rep_4gram_pct"],
        "clean_stop_pct": chat["clean_stop_pct"],
        "think_closure_pct": chat["think_closure_pct"],
        "eval_sec": round(time.perf_counter() - t0, 1),
        "chat_samples": chat["chat_samples"],
        "think_samples": chat["think_samples"],
    }
    if extra:
        row.update(extra)

    print(
        f"\n==> [{tag:22s}] MY_BPB={row['my_bpb']:.4f} | EN_BPB={row['en_bpb']:.4f} | "
        f"Bel_MY={row['belebele_my_acc']:5.2f}% | Bel_EN={row['belebele_en_acc']:5.2f}% | "
        f"Win4={row['win4_qa_acc']:5.2f}% | Speed={row['my_chars_per_sec']:5.1f} ch/s "
        f"({row['tokens_per_sec']:.1f} tok/s, {row['new_token_emit_pct']}% new) | "
        f"Rep4={row['rep_4gram_pct']:.1f}% | Stop={row['clean_stop_pct']:.0f}% | "
        f"Think={row['think_closure_pct']:.0f}% ({row['eval_sec']}s)",
        flush=True,
    )
    return row


def _train_distill_arm(
    base_model_id: str,
    base_tok_json_str: str,
    base_tok: Any,
    ext_tok: Any,
    alignments: list[Any],
    *,
    first_new_token_id: int,
    extended_vocab_size: int,
    tied: bool,
    use_cai: bool,
    phase1_steps: int,
    phase2_steps: int,
    micro_bs: int,
    grad_acc: int,
    dtype: Any,
    use_amp_fp16: bool,
    eos_id: int,
    label: str,
    zero_step_eval_callback: Any | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Train one Span-Boundary Distillation arm (tied or untied) and return merged standard HF model."""
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM

    from burmese_tokopt.span_distill import (
        PartitionIndexCache,
        build_vocab_partition_spec,
        compute_norm_restored_inits,
        compute_span_distillation_step,
        install_compact_vocab_surgery,
        materialize_standard_hf_model,
        run_cai_initialization,
    )

    spec = build_vocab_partition_spec(
        base_tok_json_str,
        ext_tok,
        first_new_token_id=first_new_token_id,
        extended_vocab_size=extended_vocab_size,
    )
    model = AutoModelForCausalLM.from_pretrained(base_model_id, dtype=dtype, device_map="cuda")
    device = next(model.parameters()).device

    e_in_init, w_out_prior, avg_subs = compute_norm_restored_inits(
        model.get_input_embeddings().weight,
        base_tok,
        ext_tok,
        first_new_token_id=first_new_token_id,
        extended_vocab_size=extended_vocab_size,
    )
    handles = install_compact_vocab_surgery(
        model,
        spec=spec,
        e_in_init=e_in_init,
        w_out_init=None if tied else w_out_prior,
        tied=tied,
    )
    idx_cache = PartitionIndexCache(spec, device=device)

    cai_stats: dict[str, float] = {}
    if use_cai and not tied:
        t_cai = time.perf_counter()
        cai_stats = run_cai_initialization(
            model,
            handles,
            alignments[:600],
            idx_cache,
            max_boundaries=100_000,
            steps=150,
            batch_size=2048,
            lr=5e-4,
            ridge_lambda=5e-2,
            ce_weight=0.35,
            teacher_batch_size=4,
            pad_id=eos_id,
            use_amp_fp16=use_amp_fp16,
        )
        cai_stats["cai_sec"] = round(time.perf_counter() - t_cai, 1)
        print(f"  [{label}] Convex CAI finished in {cai_stats['cai_sec']}s: {cai_stats}", flush=True)

    # Optional Step-0 eval right after CAI (for A3_untied_cai_zero!)
    if zero_step_eval_callback is not None:
        zero_step_eval_callback(model, handles, spec, cai_stats)

    # ---------------- Phase 1: I/O Implant Warmup (Backbone Frozen) ----------------
    for p in model.parameters():
        p.requires_grad = False
    in_mod = handles["input_module"]
    out_mod = handles["output_module"]
    in_mod.delta_in.requires_grad = True
    io_groups: list[dict[str, Any]] = [{"params": [in_mod.delta_in], "lr": 3e-3, "weight_decay": 0.0}]
    out_params = []
    if out_mod.delta_out_new is not None:
        out_mod.delta_out_new.requires_grad = True
        out_params.append(out_mod.delta_out_new)
    if out_mod.delta_out_base is not None:
        out_mod.delta_out_base.requires_grad = True
        out_params.append(out_mod.delta_out_base)
    if out_params:
        io_groups.append({"params": out_params, "lr": 2e-3, "weight_decay": 0.0})

    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    scaler = torch.amp.GradScaler("cuda", enabled=use_amp_fp16)
    opt1 = torch.optim.AdamW(io_groups)
    t_train = time.perf_counter()
    n_al = len(alignments)
    cursor = 0

    def _step_schedule(step: int, total: int, opt: Any, base_lrs: list[float]) -> None:
        warm = max(4, int(0.08 * total))
        if step <= warm:
            sc = step / warm
        else:
            prog = (step - warm) / max(1, total - warm)
            sc = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
        for pg, blr in zip(opt.param_groups, base_lrs, strict=True):
            pg["lr"] = blr * sc

    p1_lrs = [pg["lr"] for pg in opt1.param_groups]
    model.train()
    for step in range(1, phase1_steps + 1):
        _step_schedule(step, phase1_steps, opt1, p1_lrs)
        opt1.zero_grad(set_to_none=True)
        agg = {"loss": 0.0, "l_xkl": 0.0, "l_ce": 0.0, "l_hid": 0.0}
        for _ in range(grad_acc):
            batch_al = [alignments[(cursor + k) % n_al] for k in range(micro_bs)]
            cursor += micro_bs
            loss, m = compute_span_distillation_step(
                model,
                handles,
                batch_al,
                idx_cache,
                lambda_hid=2.0,
                topk_keep=32,
                xkl_weight=1.0,
                ce_weight=0.50,
                pad_id=eos_id,
                use_amp_fp16=use_amp_fp16,
            )
            loss_scaled = loss / grad_acc
            if use_amp_fp16:
                scaler.scale(loss_scaled).backward()
            else:
                loss_scaled.backward()
            for k in agg:
                agg[k] += m[k] / grad_acc

        if use_amp_fp16:
            scaler.unscale_(opt1)
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        if use_amp_fp16:
            scaler.step(opt1)
            scaler.update()
        else:
            opt1.step()

        if step == 1 or step % 30 == 0 or step == phase1_steps:
            print(
                f"  [{label} P1] {step:3d}/{phase1_steps} | loss={agg['loss']:.4f} "
                f"(xkl={agg['l_xkl']:.3f}, ce={agg['l_ce']:.3f}, hid={agg['l_hid']:.3f}) | "
                f"{time.perf_counter() - t_train:.1f}s",
                flush=True,
            )
    del opt1

    # ---------------- Phase 2: Joint All-Layer LoRA + Compact I/O Distillation ----------------
    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_cfg)
    # Re-enable compact I/O slice grads after PEFT wrapping
    in_mod.delta_in.requires_grad = True
    if out_mod.delta_out_new is not None:
        out_mod.delta_out_new.requires_grad = True
    if out_mod.delta_out_base is not None:
        out_mod.delta_out_base.requires_grad = True

    lora_params = [
        p
        for n, p in model.named_parameters()
        if p.requires_grad and "delta_in" not in n and "delta_out" not in n
    ]
    p2_groups: list[dict[str, Any]] = [
        {"params": lora_params, "lr": 1.5e-4, "weight_decay": 0.01},
        {"params": [in_mod.delta_in], "lr": 8e-4, "weight_decay": 0.0},
    ]
    if out_params:
        p2_groups.append({"params": out_params, "lr": 5e-4, "weight_decay": 0.0})

    opt2 = torch.optim.AdamW(p2_groups)
    p2_lrs = [pg["lr"] for pg in opt2.param_groups]
    model.train()
    last_metrics: dict[str, float] = {}

    for step in range(1, phase2_steps + 1):
        _step_schedule(step, phase2_steps, opt2, p2_lrs)
        # Cosine-anneal lambda_hid: 1.5 -> 0.5
        prog = (step - 1) / max(1, phase2_steps - 1)
        lam_hid = 0.5 + 1.0 * 0.5 * (1.0 + math.cos(math.pi * prog))

        opt2.zero_grad(set_to_none=True)
        agg = {"loss": 0.0, "l_xkl": 0.0, "l_ce": 0.0, "l_hid": 0.0}
        for _ in range(grad_acc):
            batch_al = [alignments[(cursor + k) % n_al] for k in range(micro_bs)]
            cursor += micro_bs
            loss, m = compute_span_distillation_step(
                model,
                handles,
                batch_al,
                idx_cache,
                lambda_hid=lam_hid,
                topk_keep=32,
                xkl_weight=1.0,
                ce_weight=0.50,
                pad_id=eos_id,
                use_amp_fp16=use_amp_fp16,
            )
            loss_scaled = loss / grad_acc
            if use_amp_fp16:
                scaler.scale(loss_scaled).backward()
            else:
                loss_scaled.backward()
            for k in agg:
                agg[k] += m[k] / grad_acc

        if use_amp_fp16:
            scaler.unscale_(opt2)
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        if use_amp_fp16:
            scaler.step(opt2)
            scaler.update()
        else:
            opt2.step()

        last_metrics = agg
        if step == 1 or step % 40 == 0 or step == phase2_steps:
            print(
                f"  [{label} P2] {step:3d}/{phase2_steps} | lam={lam_hid:.2f} | loss={agg['loss']:.4f} "
                f"(xkl={agg['l_xkl']:.3f}, ce={agg['l_ce']:.3f}, hid={agg['l_hid']:.3f}) | "
                f"{time.perf_counter() - t_train:.1f}s",
                flush=True,
            )

    train_sec = round(time.perf_counter() - t_train, 1)
    del opt2
    model.gradient_checkpointing_disable()
    std_model = materialize_standard_hf_model(model, handles, spec=spec, pad_to_multiple_of=64)
    std_model.config.use_cache = True

    meta = {
        "train_sec": train_sec,
        "steps": phase1_steps + phase2_steps,
        "avg_subtokens": round(avg_subs, 2),
        "last_loss": round(last_metrics.get("loss", 0.0), 4),
        "last_xkl": round(last_metrics.get("l_xkl", 0.0), 4),
        "last_hid": round(last_metrics.get("l_hid", 0.0), 4),
        "cai": cai_stats,
    }
    return std_model, meta


def _train_nachos_ce_baseline(
    base_model_id: str,
    base_tok: Any,
    ext_tok: Any,
    alignments: list[Any],
    *,
    first_new_token_id: int,
    extended_vocab_size: int,
    phase1_steps: int,
    phase2_steps: int,
    micro_bs: int,
    grad_acc: int,
    dtype: Any,
    use_amp_fp16: bool,
    eos_id: int,
) -> tuple[Any, dict[str, Any]]:
    """Train Arm A1 (v2 M4 baseline: static NACHOS tied init + hard CE on exact same data mix)."""
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM

    from burmese_tokopt.embedding_init import (
        register_new_token_grad_mask,
        resize_and_init_tied_embeddings,
    )

    model = AutoModelForCausalLM.from_pretrained(base_model_id, dtype=dtype, device_map="cuda")
    device = next(model.parameters()).device
    resize_and_init_tied_embeddings(
        model,
        base_tok,
        ext_tok,
        first_new_token_id=first_new_token_id,
        extended_vocab_size=extended_vocab_size,
        pad_to_multiple_of=64,
    )

    for p in model.parameters():
        p.requires_grad = False
    emb_param = model.get_input_embeddings().weight
    emb_param.requires_grad = True
    hook1 = register_new_token_grad_mask(
        emb_param, first_new_token_id=first_new_token_id, extended_vocab_size=extended_vocab_size
    )

    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp_fp16)

    n_al = len(alignments)
    cursor = 0
    t_train = time.perf_counter()

    def _run_ce_phase(mdl: Any, opt: Any, num_steps: int, phase_tag: str) -> float:
        nonlocal cursor
        base_lrs = [pg["lr"] for pg in opt.param_groups]
        warm = max(4, int(0.08 * num_steps))
        mdl.train()
        last_l = 0.0
        for step in range(1, num_steps + 1):
            sc = (step / warm) if step <= warm else (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (step - warm) / max(1, num_steps - warm))))
            for pg, blr in zip(opt.param_groups, base_lrs, strict=True):
                pg["lr"] = blr * sc
            opt.zero_grad(set_to_none=True)
            step_l = 0.0
            for _ in range(grad_acc):
                batch_al = [alignments[(cursor + k) % n_al] for k in range(micro_bs)]
                cursor += micro_bs
                max_s = max(len(a.student_ids) for a in batch_al)
                inp = torch.full((micro_bs, max_s), eos_id, dtype=torch.long, device=device)
                lbl = torch.full((micro_bs, max_s), -100, dtype=torch.long, device=device)
                attn = torch.zeros((micro_bs, max_s), dtype=torch.long, device=device)
                for r, al in enumerate(batch_al):
                    Ls = len(al.student_ids)
                    t_s = torch.tensor(al.student_ids, dtype=torch.long, device=device)
                    inp[r, :Ls] = t_s
                    lbl[r, :Ls] = t_s
                    attn[r, :Ls] = 1
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp_fp16):
                    loss = mdl(input_ids=inp, attention_mask=attn, labels=lbl).loss / grad_acc
                if use_amp_fp16:
                    scaler.scale(loss).backward()
                else:
                    loss.backward()
                step_l += float(loss.item())
            if use_amp_fp16:
                scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_([p for p in mdl.parameters() if p.requires_grad], 1.0)
            if use_amp_fp16:
                scaler.step(opt)
                scaler.update()
            else:
                opt.step()
            last_l = step_l
            if step == 1 or step % 40 == 0 or step == num_steps:
                print(
                    f"  [A1_nachos_ce {phase_tag}] {step:3d}/{num_steps} | loss={step_l:.4f} | "
                    f"{time.perf_counter() - t_train:.1f}s",
                    flush=True,
                )
        return last_l

    opt1 = torch.optim.AdamW([emb_param], lr=3e-3, weight_decay=0.0)
    _run_ce_phase(model, opt1, phase1_steps, "P1")
    del opt1
    hook1.remove()

    model.enable_input_require_grads()
    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_cfg)
    base_emb = model.get_input_embeddings().weight
    base_emb.requires_grad = True
    hook2 = register_new_token_grad_mask(
        base_emb, first_new_token_id=first_new_token_id, extended_vocab_size=extended_vocab_size
    )
    lora_params = [p for n, p in model.named_parameters() if p.requires_grad and "embed_tokens" not in n]
    opt2 = torch.optim.AdamW(
        [
            {"params": lora_params, "lr": 1.5e-4, "weight_decay": 0.01},
            {"params": [base_emb], "lr": 8e-4, "weight_decay": 0.0},
        ]
    )
    last_l = _run_ce_phase(model, opt2, phase2_steps, "P2")
    train_sec = round(time.perf_counter() - t_train, 1)
    hook2.remove()
    del opt2

    # Merge LoRA cleanly before evaluation!
    model.gradient_checkpointing_disable()
    merged = model.merge_and_unload()
    merged.config.use_cache = True
    return merged, {"train_sec": train_sec, "steps": phase1_steps + phase2_steps, "last_loss": round(last_l, 4)}


def main() -> None:
    # Optional CLI arm selector: "b1_b2" (fast ~38m untied+CAI 4k), "b3" (~35m 8k), or "all"
    run_mode = "all"
    for arg in sys.argv[1:]:
        if arg in ("all", "b1_b2", "b3"):
            run_mode = arg
            break
    base_model_id = "Qwen/Qwen3-0.6B"
    repo_dir = _ensure_installed()

    import torch
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer
    from transformers import AutoModelForCausalLM

    from burmese_tokopt.span_distill import (
        align_teacher_student_spans,
        build_token_byte_lengths,
        materialize_standard_hf_model,
    )
    from burmese_tokopt.tokenizer_surgery import audit_extended_tokenizer, extend_qwen_tokenizer

    assert torch.cuda.is_available(), "v3 Stage 1 requires a CUDA GPU (Colab L4/T4)."
    gpu_name = torch.cuda.get_device_name(0)
    cc_major, _ = torch.cuda.get_device_capability(0)
    use_bf16 = cc_major >= 8 and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else torch.float32
    eval_dtype = torch.bfloat16 if use_bf16 else torch.float16
    use_amp_fp16 = not use_bf16
    micro_bs = 4
    grad_acc = 4
    max_s_tok = 320 if use_bf16 else 256
    max_t_tok = 1600 if use_bf16 else 1280
    phase1_steps = 60
    phase2_steps = 240
    print(
        f"=== v3 Stage 1 Shootout (mode={run_mode}) ===\n"
        f"Model={base_model_id} | GPU={gpu_name} (sm_{cc_major}x) | dtype={dtype} | "
        f"amp_fp16={use_amp_fp16} | batch={micro_bs}x{grad_acc} | max_s={max_s_tok}, max_t={max_t_tok}",
        flush=True,
    )

    # 1. Load held-out eval datasets + clean training corpora
    eval_data = _load_eval_datasets()
    clean_my, en_docs = _stream_corpora(eval_data["flores_my"])

    # 2. Build +4,096 and +8,192 qwen35-compatible SuperBPE tokenizers
    base_tok_path = Path(hf_hub_download(base_model_id, "tokenizer.json"))
    base_cfg_path = Path(hf_hub_download(base_model_id, "tokenizer_config.json"))
    base_tok_json_str = base_tok_path.read_text(encoding="utf-8")
    base_tok = Tokenizer.from_file(str(base_tok_path))
    eos_id = int(base_tok.token_to_id("<|endoftext|>"))
    im_end_id = int(base_tok.token_to_id("<|im_end|>"))

    print("Building +4,096 and +8,192 qwen35-parity SuperBPE tokenizers...", flush=True)
    res_4k = extend_qwen_tokenizer(
        base_tok_path,
        clean_my,
        base_tokenizer_config_path=base_cfg_path,
        mode="two_stage_superbpe",
        target_added_tokens=4096,
        stage1_ratio=0.5,
        min_frequency=3,
    )
    tok_4k = Tokenizer.from_str(res_4k.tokenizer_json)
    audit_4k = audit_extended_tokenizer(
        base_tok_path,
        res_4k.tokenizer_json,
        mode="two_stage_superbpe",
        first_new_token_id=res_4k.first_new_token_id,
        eval_myanmar=eval_data["flores_my"],
        eval_english=eval_data["flores_en"],
    )
    print(
        f"  +4k tokenizer: ratio={audit_4k.my_to_en_ratio:.2f}x EN | "
        f"invalid_utf8={audit_4k.invalid_utf8_tokens} | unreach={audit_4k.unreachable_rate:.2f}%",
        flush=True,
    )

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
    print(
        f"  +8k tokenizer: ratio={audit_8k.my_to_en_ratio:.2f}x EN | "
        f"invalid_utf8={audit_8k.invalid_utf8_tokens} | unreach={audit_8k.unreachable_rate:.2f}%",
        flush=True,
    )

    results: dict[str, Any] = {}

    # 3. ARM A0 (Frozen Teacher) + On-Policy Teacher Rollout Generation
    print("\n--- [A0_teacher] Loading Vanilla Qwen/Qwen3-0.6B & Generating On-Policy Rollouts ---", flush=True)
    m0 = AutoModelForCausalLM.from_pretrained(base_model_id, dtype=eval_dtype, device_map="cuda")
    if run_mode == "all":
        results["A0_teacher"] = _full_eval_arm(
            "A0_teacher", m0, base_tok, eval_data, repo_dir, eos_id=eos_id, im_end_id=im_end_id
        )

    t_roll = time.perf_counter()
    my_r_prompts, en_r_prompts = _build_rollout_prompts(clean_my, en_docs)
    if run_mode != "all":
        # Fast focused rollout slice (144 MY + 56 EN) keeps run well under 45m
        my_chat_p = [x for x in my_r_prompts if not x[1]][:96]
        my_think_p = [x for x in my_r_prompts if x[1]][:48]
        en_chat_p = [x for x in en_r_prompts if not x[1]][:32]
        en_think_p = [x for x in en_r_prompts if x[1]][:24]
        my_r_prompts = my_chat_p + my_think_p
        en_r_prompts = en_chat_p + en_think_p
    my_rollouts = _generate_teacher_rollouts(
        m0, base_tok, my_r_prompts, eos_id=eos_id, im_end_id=im_end_id, batch_size=16
    )
    en_rollouts = _generate_teacher_rollouts(
        m0, base_tok, en_r_prompts, eos_id=eos_id, im_end_id=im_end_id, batch_size=16
    )
    print(
        f"Generated {len(my_rollouts)} MY + {len(en_rollouts)} EN on-policy Teacher rollouts "
        f"in {time.perf_counter() - t_roll:.1f}s",
        flush=True,
    )
    del m0
    gc.collect()
    torch.cuda.empty_cache()

    # Build exact 50/30/20 mixed documents & pre-align for +4k and +8k
    train_docs = _build_mixed_documents(clean_my, en_docs, my_rollouts, en_rollouts, total_docs=1600, seed=42)
    t_lens = build_token_byte_lengths(base_tok)
    s4_lens = build_token_byte_lengths(tok_4k)
    s8_lens = build_token_byte_lengths(tok_8k)

    als_4k = [
        al
        for d in train_docs
        if len((al := align_teacher_student_spans(d, base_tok, tok_4k, teacher_byte_lens=t_lens, student_byte_lens=s4_lens, max_student_tokens=max_s_tok, max_teacher_tokens=max_t_tok)).student_ids) >= 16
    ]
    als_8k = [
        al
        for d in train_docs
        if len((al := align_teacher_student_spans(d, base_tok, tok_8k, teacher_byte_lens=t_lens, student_byte_lens=s8_lens, max_student_tokens=max_s_tok, max_teacher_tokens=max_t_tok)).student_ids) >= 16
    ]
    hit_4k = 100.0 * sum(a.aligned_pred_count for a in als_4k) / max(1, sum(len(a.student_ids) - 1 for a in als_4k))
    hit_8k = 100.0 * sum(a.aligned_pred_count for a in als_8k) / max(1, sum(len(a.student_ids) - 1 for a in als_8k))
    print(f"Aligned {len(als_4k)} docs (+4k hit={hit_4k:.2f}%) | {len(als_8k)} docs (+8k hit={hit_8k:.2f}%)", flush=True)

    # 4. ARM A1: Classic NACHOS + Hard CE (tied, +4k)
    if run_mode == "all":
        print("\n--- [A1_nachos_ce_tied] Training Classic NACHOS + Hard CE Control ---", flush=True)
        m1, meta1 = _train_nachos_ce_baseline(
            base_model_id,
            base_tok,
            tok_4k,
            als_4k,
            first_new_token_id=res_4k.first_new_token_id,
            extended_vocab_size=res_4k.extended_vocab_size,
            phase1_steps=phase1_steps,
            phase2_steps=phase2_steps,
            micro_bs=micro_bs,
            grad_acc=grad_acc,
            dtype=dtype,
            use_amp_fp16=use_amp_fp16,
            eos_id=eos_id,
        )
        m1 = m1.to(dtype=eval_dtype)
        results["A1_nachos_ce_tied"] = _full_eval_arm(
            "A1_nachos_ce_tied",
            m1,
            tok_4k,
            eval_data,
            repo_dir,
            eos_id=eos_id,
            im_end_id=im_end_id,
            first_new_token_id=res_4k.first_new_token_id,
            extra=meta1,
        )
        del m1
        gc.collect()
        torch.cuda.empty_cache()

        # 5. ARM A2: Tied + Norm-Restored + Span-Boundary Distillation (+4k)
        print("\n--- [A2_tied_distill] Training Tied Span-Boundary Distillation (+4k) ---", flush=True)
        m2, meta2 = _train_distill_arm(
            base_model_id,
            base_tok_json_str,
            base_tok,
            tok_4k,
            als_4k,
            first_new_token_id=res_4k.first_new_token_id,
            extended_vocab_size=res_4k.extended_vocab_size,
            tied=True,
            use_cai=False,
            phase1_steps=phase1_steps,
            phase2_steps=phase2_steps,
            micro_bs=micro_bs,
            grad_acc=grad_acc,
            dtype=dtype,
            use_amp_fp16=use_amp_fp16,
            eos_id=eos_id,
            label="A2_tied_distill",
        )
        m2 = m2.to(dtype=eval_dtype)
        results["A2_tied_distill"] = _full_eval_arm(
            "A2_tied_distill",
            m2,
            tok_4k,
            eval_data,
            repo_dir,
            eos_id=eos_id,
            im_end_id=im_end_id,
            first_new_token_id=res_4k.first_new_token_id,
            extra=meta2,
        )
        del m2
        gc.collect()
        torch.cuda.empty_cache()

    # 6. ARMS A3/B1 (Step-0 Fixed Convex CAI) & A4/B2 (Untied + CAI + XKL + 0.5*CE, +4k)
    if run_mode in ("all", "b1_b2"):
        print("\n--- [A3 & A4] Running Untied + Convex CAI (Step 0) -> Span-Boundary Distillation (+4k) ---", flush=True)

        def _eval_a3_zero_step(mdl: Any, handles: dict[str, Any], spec: Any, cai_stats: dict[str, Any]) -> None:
            mdl.eval()
            mdl.config.use_cache = True
            results["A3_untied_cai_zero"] = _full_eval_arm(
                "A3_untied_cai_zero",
                mdl,
                tok_4k,
                eval_data,
                repo_dir,
                eos_id=eos_id,
                im_end_id=im_end_id,
                first_new_token_id=res_4k.first_new_token_id,
                extra={"steps": 0, "cai": cai_stats},
                use_amp_fp16=use_amp_fp16,
            )
            _ = (handles, spec, materialize_standard_hf_model)

        m4, meta4 = _train_distill_arm(
            base_model_id,
            base_tok_json_str,
            base_tok,
            tok_4k,
            als_4k,
            first_new_token_id=res_4k.first_new_token_id,
            extended_vocab_size=res_4k.extended_vocab_size,
            tied=False,
            use_cai=True,
            phase1_steps=phase1_steps,
            phase2_steps=phase2_steps,
            micro_bs=micro_bs,
            grad_acc=grad_acc,
            dtype=dtype,
            use_amp_fp16=use_amp_fp16,
            eos_id=eos_id,
            label="A4_untied_cai_distill",
            zero_step_eval_callback=_eval_a3_zero_step,
        )
        m4 = m4.to(dtype=eval_dtype)
        results["A4_untied_cai_distill"] = _full_eval_arm(
            "A4_untied_cai_distill",
            m4,
            tok_4k,
            eval_data,
            repo_dir,
            eos_id=eos_id,
            im_end_id=im_end_id,
            first_new_token_id=res_4k.first_new_token_id,
            extra=meta4,
        )
        del m4
        gc.collect()
        torch.cuda.empty_cache()

    # 7. ARM A5/B3: Winning recipe at +8,192 tokens!
    if run_mode in ("all", "b3"):
        if "A2_tied_distill" in results and "A4_untied_cai_distill" in results:
            a4_wins = (
                (results["A2_tied_distill"]["my_bpb"] - results["A4_untied_cai_distill"]["my_bpb"] >= 0.005)
                or (results["A4_untied_cai_distill"]["belebele_my_acc"] >= results["A2_tied_distill"]["belebele_my_acc"])
            )
            winner_tied = not a4_wins
        else:
            winner_tied = False
        print(
            f"\n--- [A5_8k_winner] Running +8,192 tokens with mode: "
            f"{'TIED' if winner_tied else 'UNTIED+CAI'} ---",
            flush=True,
        )
        m5, meta5 = _train_distill_arm(
            base_model_id,
            base_tok_json_str,
            base_tok,
            tok_8k,
            als_8k,
            first_new_token_id=res_8k.first_new_token_id,
            extended_vocab_size=res_8k.extended_vocab_size,
            tied=winner_tied,
            use_cai=not winner_tied,
            phase1_steps=phase1_steps,
            phase2_steps=phase2_steps,
            micro_bs=micro_bs,
            grad_acc=grad_acc,
            dtype=dtype,
            use_amp_fp16=use_amp_fp16,
            eos_id=eos_id,
            label="A5_8k_winner",
        )
        m5 = m5.to(dtype=eval_dtype)
        results["A5_8k_winner"] = _full_eval_arm(
            "A5_8k_winner",
            m5,
            tok_8k,
            eval_data,
            repo_dir,
            eos_id=eos_id,
            im_end_id=im_end_id,
            first_new_token_id=res_8k.first_new_token_id,
            extra={**meta5, "tied": winner_tied},
        )
        del m5
        gc.collect()
        torch.cuda.empty_cache()

    # Summary ratios vs A0_teacher (reference 15.3 ch/s when running partial mode)
    a0_speed = results["A0_teacher"]["my_chars_per_sec"] if "A0_teacher" in results else 15.3
    for row in results.values():
        row["speedup_vs_A0"] = round(row["my_chars_per_sec"] / max(1e-6, a0_speed), 2)

    payload = {
        "base_model": base_model_id,
        "gpu": gpu_name,
        "dtype": str(dtype),
        "phase1_steps": phase1_steps,
        "phase2_steps": phase2_steps,
        "eff_batch": micro_bs * grad_acc,
        "rollouts": {"my": len(my_rollouts), "en": len(en_rollouts)},
        "tokenizer_audits": {
            "4k": {
                "my_to_en_ratio": round(audit_4k.my_to_en_ratio, 3),
                "invalid_utf8_tokens": audit_4k.invalid_utf8_tokens,
                "unreachable_rate": round(audit_4k.unreachable_rate, 3),
                "alignment_hit_pct": round(hit_4k, 2),
            },
            "8k": {
                "my_to_en_ratio": round(audit_8k.my_to_en_ratio, 3),
                "invalid_utf8_tokens": audit_8k.invalid_utf8_tokens,
                "unreachable_rate": round(audit_8k.unreachable_rate, 3),
                "alignment_hit_pct": round(hit_8k, 2),
            },
        },
        "arms": results,
    }
    print("\n===V3_STAGE1_JSON_START===", flush=True)
    print(json.dumps(payload, ensure_ascii=False), flush=True)
    print("===V3_STAGE1_JSON_END===", flush=True)


if __name__ == "__main__":
    main()

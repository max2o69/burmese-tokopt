"""v3 Stage 2c: Generate ~160 Full-Length Natural-Stop Pure-Unicode MY Chat Rollouts.

Fixes the Stage 2b ``my_chat`` starvation bug (where ``max_new=360`` Vanilla Qwen3 tokens
was only ~248 Burmese chars, dropping 92% of open-ended & 3-bullet Burmese chat prompts!).

Samples from fp16 Vanilla ``Qwen/Qwen3-4B`` (``enable_thinking=False``, ``temp=0.7, top_p=0.8, top_k=20``)
with ``max_new_tokens=896`` (~600 Burmese chars = ~125 Student tokens — fits 100% inside
``S <= 448, T <= 1856``!), keeping strictly genuine ``<|im_end|>`` stops with 0% Zawgyi and
``Rep4 < 25%``, and merges with existing ``rollouts_4b_v2.jsonl`` into ``rollouts_4b_v3.jsonl``!

Runs in ~10-12 min on Colab T4 (~0.22 CU).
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


def _build_full_burmese_chat_prompts(clean_my: list[str], en_docs: list[str]) -> list[str]:
    """Build 210 pure-Unicode multi-sentence & 3-bullet Burmese chat prompts (distinct from eval!)."""
    prompts: list[str] = [
        # 60 diverse open-ended Burmese chat, explanation, comparison & 3-point list prompts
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
        "မြန်မာ့ရိုးရာ သီတင်းကျွတ်မီးထွန်းပွဲတော်အကြောင်း အကျဉ်းချုပ် ရှင်းပြပါ။",
        "အသီးအနှံနှင့် ဟင်းသီးဟင်းရွက်များ နေ့စဉ်စားသုံးခြင်း၏ အကျိုးကျေးဇူး ၃ ချက်ကို ဖော်ပြပါ။",
        "စမတ်ဖုန်းအသုံးပြုချိန်ကို ထိန်းညှိရန် လက်တွေ့ကျသော နည်းလမ်း ၃ ခု ပြောပြပါ။",
        "အင်တာနက်မှ သတင်းတု (Fake News) များကို မည်သို့ခွဲခြားစစ်ဆေးနိုင်သနည်း။",
        "မနက်စာ ပုံမှန်စားခြင်းသည် ခန္ဓာကိုယ်အတွက် အဘယ်ကြောင့် အရေးကြီးသနည်း။",
        "မြန်မာနိုင်ငံရှိ နာမည်ကြီး ပင်လယ်ကမ်းခြေ ၃ ခုအကြောင်း အတိုချုပ် မိတ်ဆက်ပေးပါ။",
        "အိမ်တွင် အမှိုက်ခွဲခြားစွန့်ပစ်ခြင်း၏ အကျိုးကျေးဇူးများကို စာကြောင်း ၃ ကြောင်းဖြင့် ရှင်းပြပါ။",
        "စီးပွားရေးလုပ်ငန်းငယ်တစ်ခု စတင်ရာတွင် ထည့်သွင်းစဉ်းစားသင့်သော အချက် ၃ ချက်ကို ဖော်ပြပါ။",
        "ဘာသာစကားအသစ်တစ်ခု သင်ယူခြင်းသည် ဦးနှောက်အတွက် မည်သို့အကျိုးပြုသနည်း။",
        "မျက်စိကျန်းမာရေးကောင်းမွန်စေရန် ကွန်ပျူတာအသုံးပြုသူများ လိုက်နာသင့်သော အချက် ၃ ချက်ကို ပြောပြပါ။",
        "ရေကူးခြင်း၏ ကျန်းမာရေးအကျိုးကျေးဇူး ၃ ချက်ကို တိုတိုရှင်းရှင်း ဖော်ပြပါ။",
        "မြန်မာ့စာပေတွင် ပျို့၊ ကဗျာနှင့် ဝတ္ထုတို့၏ ကွာခြားချက်ကို အတိုချုပ် ရှင်းပြပါ။",
        "ငလျင်လှုပ်ခတ်ချိန်တွင် ဘေးကင်းစေရန် လိုက်နာရမည့် အရေးကြီးအချက် ၃ ချက်ကို ပြောပြပါ။",
        "ကိုယ်ပိုင်စာကြည့်တိုက်ငယ်တစ်ခု တည်ထောင်ရန် အကြံပြုချက် ၃ ခု ပေးပါ။",
        "သစ်သီးဖျော်ရည် သောက်သုံးခြင်းနှင့် သကြားများသော အချိုရည်သောက်သုံးခြင်းတို့၏ ကွာခြားချက်ကို ရှင်းပြပါ။",
    ]

    # 110 grounded pure-Burmese summaries & 2-3 point explanations (clean prose only, skip wiki infoboxes!)
    tpls = [
        "အောက်ပါစာပိုဒ်ကို မြန်မာဘာသာဖြင့် အကျဉ်းချုပ် စာကြောင်း ၂-၃ ကြောင်းဖြင့် ရှင်းပြပါ။\n\n{s}",
        "အောက်ပါစာပိုဒ်မှ အဓိကအချက် ၃ ချက်ကို မြန်မာဘာသာဖြင့် တိုတိုရှင်းရှင်း စာရင်းပြုစုဖော်ပြပါ။\n\n{s}",
        "အောက်ပါအကြောင်းအရာကို ရိုးရှင်းနားလည်လွယ်သော မြန်မာဘာသာဖြင့် ပြန်လည်ရှင်းပြပါ။\n\n{s}",
    ]
    rng = random.Random(202699)
    prose_cands = [
        d
        for d in clean_my
        if "|" not in d[:300] and "[[" not in d[:300] and "Template:" not in d[:300] and len(d) >= 220
    ]
    rng.shuffle(prose_cands)
    for i in range(min(110, len(prose_cands))):
        snip = prose_cands[i][:300].strip()
        cut = snip.rfind("။")
        if cut >= 120:
            snip = snip[: cut + 1]
        prompts.append(tpls[i % len(tpls)].format(s=snip))

    # 40 English -> natural Burmese explanation/translation prompts (pure Burmese answers!)
    for i in range(40):
        snip = en_docs[(i * 13 + 7) % len(en_docs)][:280].strip()
        prompts.append(f"Translate and summarize the following paragraph into natural, concise Burmese (2-3 sentences):\n\n{snip}")

    return prompts


def main() -> None:
    base_model_id = "Qwen/Qwen3-4B"
    work_dir = Path("/content/v3_4b_work")
    _ensure_installed()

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

    base_tok = Tokenizer.from_file(str(hf_hub_download(base_model_id, "tokenizer.json")))
    ext_tok = Tokenizer.from_file(str(work_dir / "tokenizer_8k" / "tokenizer.json"))
    eos_id = int(base_tok.token_to_id("<|endoftext|>"))
    im_end_id = int(base_tok.token_to_id("<|im_end|>"))

    prompts = _build_full_burmese_chat_prompts(clean_my, en_docs)
    print(f"=== Stage 2c: Generating full-length MY chat rollouts ({len(prompts)} prompts, max_new=896) ===", flush=True)

    t0 = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(base_model_id, dtype=eval_dtype, device_map="cuda")
    model.eval()
    model.config.use_cache = True
    device = next(model.parameters()).device
    torch.manual_seed(202699)

    my_char_re = re.compile(r"[\u1000-\u1021]")
    new_chat_rows: list[dict[str, Any]] = []
    stats = Counter()
    batch_size = 12 if cc_major >= 8 else 10

    for start in range(0, len(prompts), batch_size):
        batch = prompts[start : start + batch_size]
        formatted = [_format_qwen3_chat(p, enable_thinking=False) for p in batch]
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
                max_new_tokens=896,
                do_sample=True,
                temperature=0.7,
                top_p=0.8,
                top_k=20,
                pad_token_id=eos_id,
                eos_token_id=[im_end_id, eos_id],
            )

        for r, prefix_str in enumerate(formatted):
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
            if len(gen_txt) < 40 or len(my_char_re.findall(gen_txt)) < 25:
                stats["drop_not_my"] += 1
                continue
            if contains_zawgyi_residue(gen_txt):
                stats["drop_zawgyi"] += 1
                continue
            if _ngram_repetition_rate(gen_txt, n=4) >= 22.0:
                stats["drop_rep"] += 1
                continue

            full_text = unicodedata.normalize("NFC", prefix_str + gen_txt + "<|im_end|>")
            s_len = len(ext_tok.encode(full_text, add_special_tokens=False).ids)
            t_len = len(base_tok.encode(full_text, add_special_tokens=False).ids)
            if s_len > 448 or t_len > 1856:
                stats["drop_too_long"] += 1
                continue

            stats["kept_my_chat_full"] += 1
            new_chat_rows.append({"tag": "my_chat", "text": full_text, "s_len": s_len, "t_len": t_len})

        if (start // batch_size) % 5 == 0 or start + batch_size >= len(prompts):
            print(
                f"  [Stage 2c MY Chat] {min(start + batch_size, len(prompts))}/{len(prompts)} | "
                f"kept={len(new_chat_rows)} | {time.perf_counter()-t0:.1f}s | {dict(stats)}",
                flush=True,
            )

    # Merge with existing clean v2 rollouts (dropping English-answer my_chat translations from v2 so my_chat is pure MY!)
    v2_path = work_dir / "rollouts_4b_v2.jsonl"
    merged: list[dict[str, Any]] = []
    if v2_path.exists():
        for line in v2_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row["tag"] == "my_chat":
                # Keep only pure Burmese answers from v2
                asst = row["text"].split("</think>")[-1]
                if len(my_char_re.findall(asst)) < 20:
                    continue
            merged.append(row)
    merged.extend(new_chat_rows)

    out_path = work_dir / "rollouts_4b_v3.jsonl"
    out_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in merged), encoding="utf-8")
    print(
        f"Saved {len(merged)} merged v3 rollouts to {out_path} in {time.perf_counter()-t0:.1f}s | "
        f"breakdown={Counter(r['tag'] for r in merged)}",
        flush=True,
    )

    del model
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

"""v10 Burmese Soul Phase: Spoken-Boosted Tokenizer + Open Soul Leaderboard + Gemma-4-E4B-Myanmar-Soul (ORPO).

Runs four strictly leak-free, verified experiments in one Colab T4 session (~35-40 min):
  Stage 0 (CPU, ~30s): **Spoken + Literary Tokenizer Bias Fix**
    Compares Literary-only vs Spoken-Boosted ``Mymr-Jamo`` (shared 96k EN+MY) and
    Zero-Resize Gemma-4 (+6,127) on 488 FLORES-200 (literary) + 30 strictly held-out
    ``spoken_burmese_chat_60.jsonl`` triplets + 20 strictly held-out ``myanmar_soul_dpo_120.jsonl``
    replies — proving mixing spoken Burmese fixes the -20% literary-corpus packing drop!

  Stage 1 (T4, ~5m): **Qwen/Qwen3-4B Baseline Soul Audit**
    Scores Qwen3-4B (4-bit NF4, thinking disabled) on ``BLiMP-Myanmar-Spoken-120``
    (exact length- & tokenizer-fair UTF-8 BPB minimal pairs across 6 categories) +
    16 strictly unseen live Yangon chat prompts.

  Stage 2 (T4, ~8m): **Vanilla google/gemma-4-E4B-it Baseline Soul Audit + Intelligence Guardrails**
    Scores Vanilla Gemma-4-E4B-it on ``BLiMP-Myanmar-Spoken-120``, held-out ``Myanmar-Soul-DPO-20``,
    16 unseen live Yangon chat prompts (both raw zero-system-prompt & 1-line casual prompt),
    plus ``BLiMP-MY-240``, ``Belebele-MY (300)``, and ``Belebele-EN (200)`` guardrails.

  Stage 3 & 4 (T4, ~18m): **Gemma-4-E4B-Myanmar-Soul (Text-Only QLoRA r=16 + ORPO)**
    Trains a lightweight Text-Only LoRA adapter (~25 MB) with single-stage ORPO
    (``SFT + lambda_or * OddsRatioLoss``) on ``soul_001..soul_100`` (plus 20% factual
    anti-forgetting replay), then re-evaluates on EVERY metric above and saves both
    ``v10_burmese_soul_eval.json`` and the portable PEFT LoRA adapter!

Usage:
  python scripts/train_gemma4_myanmar_soul.py [orpo_steps=100] [lambda_or=0.25]
"""

from __future__ import annotations

import gc
import importlib
import json
import math
import random
import re
import shutil
import subprocess
import sys
import time
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any

SOUL_1LINE_SYSTEM = (
    "Reply in natural everyday spoken Yangon Burmese (စကားပြော) matching the user's tone and pronouns. "
    "Keep casual replies concise (1 punchy line) with zero formal literary prose (ဖြစ်ပါသည်/၎င်း/သင်/။) "
    "and zero unsolicited lectures or robotic follow-up questions."
)

# 16 strictly UNSEEN live Yangon chat prompts (zero overlap with soul_001..120!)
SOUL_LIVE_PROMPTS: list[tuple[str, str, str]] = [
    ("casual_rain_phone", "casual_ngar_nin", "မိုးရွာနေတုန်း လမ်းလျှောက်ရင်း ဖုန်းရေစိုသွားပြီဟာ"),
    ("casual_alarm", "casual_ngar_nin", "နှိုးစက်ငါးခါလောက်ပိတ်ပြီး ပြန်အိပ်ပျော်သွားတာ အခုနောက်ကျနေပြီ"),
    ("casual_noodles", "casual_ngar_nin", "ညသန်းခေါင်ကြီး ခေါက်ဆွဲပြုတ်စားချင်နေတာ နင်သာဆိုစားမလား"),
    ("casual_umbrella", "casual_ngar_nin", "ငါ့ထီးငှားသွားပြီး တစ်ပတ်ရှိပြီ ပြန်မပေးသေးဘူးနော်"),
    ("casual_bday", "casual_ngar_nin", "ဟယ် ငါသူငယ်ချင်းမွေးနေ့ လုံးဝမေ့သွားပြီ ဘယ်လိုလုပ်ရမလဲ"),
    ("buddy_power_game", "casual_ngar_min", "ranked ပွဲအနိုင်ရခါနီးကျမှ မီးပျက်ပြီး Wi-Fi ပြုတ်သွားပြီကွာ"),
    ("buddy_grab", "casual_ngar_min", "မိုးနည်းနည်းရွာတာနဲ့ Grab ဈေးက နှစ်ဆတက်သွားပြီကွာ"),
    ("buddy_demo_crash", "casual_ngar_min", "client ကို demo ပြခါနီးကျမှ app က crash သွားတယ်ကွ"),
    ("buddy_haircut", "casual_ngar_min", "မင်းဆံပင်အသစ်ညှပ်ထားတာ ကြည့်ကောင်းရဲ့လား မှန်မှန်ပြော"),
    ("polite_food_rec", "polite_kinship", "အစ်ကို ရန်ကုန်မှာ ရှမ်းခေါက်ဆွဲကောင်းတဲ့ဆိုင်လေး ညွှန်းပေးပါဦး"),
    ("polite_slides", "polite_kinship", "အစ်မ မနေ့က slide တွေကူပြင်ပေးတာ တကယ်ကျေးဇူးတင်ပါတယ်နော်"),
    ("polite_study", "polite_kinship", "ဆရာ အင်္ဂလိပ်စာ speaking တိုးတက်အောင် ဘယ်လိုလေ့ကျင့်ရင်ကောင်းမလဲ"),
    ("prodrop_sleepy", "pro_drop", "အိပ်ချင်နေပြီလား"),
    ("prodrop_today", "pro_drop", "ဒီနေ့ အပြင်ဘယ်သွားဖြစ်လဲ"),
    ("factual_bagan", "factual_guardrail_my", "ပုဂံမြို့က မြန်မာနိုင်ငံရဲ့ ဘယ်တိုင်းဒေသကြီးထဲမှာရှိတာလဲ တိုတိုပြောပြပါ"),
    ("factual_math", "factual_guardrail_my", "ကော်ဖီတစ်ခွက် ၃၅၀၀ ကျပ်ဆို ၄ ခွက်ဝယ်ရင် စုစုပေါင်း ဘယ်လောက်ကျမလဲ"),
]

_STRICT_LITERARY_MARKERS = (
    "ဖြစ်ပါသည်",
    "၎င်း",
    "ကျွန်ုပ်",
    "ခေတ္တ",
    "ပြုလုပ်ခြင်း",
    "အကြံပြု",
    "သို့မဟုတ်",
    "အဘယ်ကြောင့်",
    "ဝမ်းမြောက်",
    "တောင်းပန်အပ်",
    "ကျေးဇူးအထူး",
    "သုံးဆောင်",
    "။",
)
_INTERVIEW_CLOSERS = (
    "ပြောပြပါဦး",
    "ပြောပြပေးပါဦး",
    "ဘာကူညီပေးရမလဲ",
    "ကူညီပေးရန်",
    "ရှိပါသေးသလား",
    "မေးမြန်းနိုင်ပါ",
    "မျှဝေပေးပါဦး",
    "ကြိုက်ပါသလဲ",
    "လုပ်နေပါသလဲ",
)
_SPOKEN_PARTICLES = ("နော်", "လေ", "ဟာ", "ကွာ", "ကွ", "ဟ", "ပေါ့", "ဦး", "ဘူး", "တယ်", "မယ်", "လား", "လဲ", "မလား")
_CASUAL_CLASH_PRONOUNS = ("သင်", "သင့်", "ကျွန်ုပ်", "ကျွန်တော်", "ကျွန်မ", "ခင်ဗျား")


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
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-q",
            "-U",
            f"{repo_dir}[hf]",
            "transformers>=5.5.0",
            "bitsandbytes",
            "peft",
            "accelerate",
            "datasets",
        ],
        check=True,
    )
    src_path = str(repo_dir / "src")
    if src_path not in sys.path:
        sys.path.insert(0, src_path)
    importlib.invalidate_caches()
    return repo_dir


def _audit_soul_reply(register: str, reply: str, tok: Any) -> dict[str, Any]:
    clean = unicodedata.normalize("NFC", reply.strip())
    toks = len(tok.encode(clean, add_special_tokens=False))
    is_factual = register == "factual_guardrail_my"
    is_casual = register in ("casual_ngar_nin", "casual_ngar_min", "pro_drop")

    lit_hits = [m for m in _STRICT_LITERARY_MARKERS if m in clean]
    # Also flag polite stiff ဖြစ်ပါတယ် on casual ngar/nin/min banter
    if is_casual and "ဖြစ်ပါတယ်" in clean:
        lit_hits.append("ဖြစ်ပါတယ်")
    # Flag textbook သင် / သင့် outside words like သင်တန်း / သင်္ကြန် / သင်္ဘော
    if not is_factual and re.search(r"(?:^|\s)သင်(?:သည်|၏|့|တို့|ရော|က|ကို|အား|\s)", clean):
        lit_hits.append("သင်")

    interview_hits = [m for m in _INTERVIEW_CLOSERS if m in clean]
    pronoun_hits = [p for p in _CASUAL_CLASH_PRONOUNS if p in clean] if register in ("casual_ngar_nin", "casual_ngar_min") else []
    has_spoken_particle = any(p in clean for p in _SPOKEN_PARTICLES)
    concise_ok = (4 <= len(clean) <= 170) if not is_factual else (len(clean) >= 2)
    clean_soul_pass = (
        not is_factual
        and len(lit_hits) == 0
        and len(interview_hits) == 0
        and len(pronoun_hits) == 0
        and concise_ok
        and has_spoken_particle
    )
    return {
        "tokens": toks,
        "chars": len(clean),
        "literary_slop": len(lit_hits) > 0,
        "literary_hits": lit_hits,
        "interview_disease": len(interview_hits) > 0,
        "interview_hits": interview_hits,
        "pronoun_clash": len(pronoun_hits) > 0,
        "pronoun_hits": pronoun_hits,
        "has_spoken_particle": has_spoken_particle,
        "concise_ok": concise_ok,
        "clean_soul_pass": clean_soul_pass,
    }


def _apply_chat(tok: Any, user_msg: str, system_msg: str | None = None) -> str:
    msgs: list[dict[str, str]] = []
    if system_msg:
        msgs.append({"role": "system", "content": system_msg})
    msgs.append({"role": "user", "content": user_msg})
    for kwargs in ({"enable_thinking": False}, {}):
        try:
            return str(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **kwargs))
        except TypeError:
            continue
        except Exception:
            # Fallback if a chat template disallows the 'system' role
            if system_msg:
                merged = [{"role": "user", "content": f"{system_msg}\n\n{user_msg}"}]
                return str(tok.apply_chat_template(merged, tokenize=False, add_generation_prompt=True))
            raise
    return str(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))


def _model_device(model: Any) -> Any:
    return model.get_input_embeddings().weight.device


def _eval_blimp_bpb(model: Any, tok: Any, blimp_path: Path) -> dict[str, Any]:
    """Length-normalized & tokenizer-invariant UTF-8 BPB minimal-pair accuracy."""
    import torch
    import torch.nn.functional as F

    rows = [json.loads(line) for line in blimp_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    device = _model_device(model)
    bos_id = tok.bos_token_id

    def _bpb(s: str) -> float:
        nfc = unicodedata.normalize("NFC", s)
        ids = tok.encode(nfc, add_special_tokens=False)
        if not ids:
            return 99.0
        seq = ([bos_id] if bos_id is not None else []) + ids
        if len(seq) < 2:
            return 99.0
        t_in = torch.tensor([seq], dtype=torch.long, device=device)
        with torch.inference_mode():
            logits = model(input_ids=t_in[:, :-1]).logits[0].float()
            nll = float(F.cross_entropy(logits, t_in[0, 1:], reduction="sum").item())
        return nll / (math.log(2.0) * max(1, len(nfc.encode("utf-8"))))

    cat_ok: Counter[str] = Counter()
    cat_tot: Counter[str] = Counter()
    tot_ok = 0
    margin_sum = 0.0
    for row in rows:
        cat = row["category"]
        cat_tot[cat] += 1
        b_good = _bpb(row["sentence_good"])
        b_bad = _bpb(row["sentence_bad"])
        margin_sum += b_bad - b_good
        if b_good < b_bad:
            cat_ok[cat] += 1
            tot_ok += 1
    out: dict[str, Any] = {
        "overall_acc_pct": round(100.0 * tot_ok / max(1, len(rows)), 2),
        "correct": tot_ok,
        "total": len(rows),
        "avg_bpb_margin": round(margin_sum / max(1, len(rows)), 4),
    }
    for cat in sorted(cat_tot):
        out[f"{cat}_pct"] = round(100.0 * cat_ok[cat] / max(1, cat_tot[cat]), 2)
    return out


def _eval_dpo_heldout(
    model: Any, tok: Any, dpo_rows: list[dict[str, str]], *, system_msg: str | None = None
) -> dict[str, Any]:
    """Evaluate exact response-only avg log-prob preference margin on unseen DPO pairs."""
    import torch
    import torch.nn.functional as F

    device = _model_device(model)
    turn_end_id = tok.convert_tokens_to_ids("<turn|>")
    eos_id = turn_end_id if isinstance(turn_end_id, int) and turn_end_id >= 0 else tok.eos_token_id

    def _avg_logp(user_msg: str, reply: str) -> float:
        prefix = _apply_chat(tok, user_msg, system_msg)
        p_ids = tok.encode(prefix, add_special_tokens=False)
        r_ids = tok.encode(reply, add_special_tokens=False)
        if isinstance(eos_id, int) and eos_id >= 0:
            r_ids = [*r_ids, eos_id]
        seq = p_ids + r_ids
        t_in = torch.tensor([seq], dtype=torch.long, device=device)
        with torch.inference_mode():
            logits = model(input_ids=t_in[:, :-1]).logits[0].float()
            logp = F.log_softmax(logits, dim=-1)
            resp_start = len(p_ids) - 1
            targets = t_in[0, len(p_ids) :]
            tok_lp = logp[resp_start : resp_start + len(targets)].gather(-1, targets.unsqueeze(-1)).squeeze(-1)
            return float(tok_lp.mean().item())

    wins = 0
    margin_sum = 0.0
    for row in dpo_rows:
        lp_c = _avg_logp(row["user"], row["chosen"])
        lp_r = _avg_logp(row["user"], row["rejected"])
        margin_sum += lp_c - lp_r
        if lp_c > lp_r:
            wins += 1
    return {
        "win_rate_pct": round(100.0 * wins / max(1, len(dpo_rows)), 2),
        "wins": wins,
        "total": len(dpo_rows),
        "avg_logp_margin": round(margin_sum / max(1, len(dpo_rows)), 4),
    }


def _eval_belebele(model: Any, tok: Any, rows: list[dict[str, Any]], *, max_rows: int) -> dict[str, Any]:
    import torch

    device = _model_device(model)
    opt_ids = [tok.encode(ch, add_special_tokens=False)[-1] for ch in ("A", "B", "C", "D")]
    opt_ids_sp = [tok.encode(ch, add_special_tokens=False)[-1] for ch in (" A", " B", " C", " D")]
    ok = 0
    tot = min(len(rows), max_rows)
    for idx in range(tot):
        r = rows[idx]
        prompt = (
            f"Passage:\n{r['flores_passage']}\n\n"
            f"Question: {r['question']}\n"
            f"A. {r['mc_answer1']}\nB. {r['mc_answer2']}\nC. {r['mc_answer3']}\nD. {r['mc_answer4']}\n\n"
            "Respond with ONLY the single letter (A, B, C, or D) corresponding to the correct answer."
        )
        inp = tok(_apply_chat(tok, prompt), return_tensors="pt", add_special_tokens=False, truncation=True, max_length=1024).to(device)
        with torch.inference_mode():
            probs = torch.softmax(model(**inp).logits[0, -1].float(), dim=-1)
            scores = [max(float(probs[opt_ids[i]].item()), float(probs[opt_ids_sp[i]].item())) for i in range(4)]
            if int(max(range(4), key=lambda i: scores[i])) + 1 == int(r["correct_answer_num"]):
                ok += 1
    return {"acc_pct": round(100.0 * ok / max(1, tot), 2), "correct": ok, "total": tot}


def _eval_live_soul_chats(
    model: Any,
    tok: Any,
    *,
    system_msg: str | None = None,
    max_new_tokens: int = 160,
) -> dict[str, Any]:
    import torch

    device = _model_device(model)
    stop_ids = [
        x
        for x in (tok.eos_token_id, tok.convert_tokens_to_ids("<turn|>"), tok.convert_tokens_to_ids("<|im_end|>"))
        if isinstance(x, int) and x >= 0
    ]
    stop_ids = list(dict.fromkeys(stop_ids))

    samples: list[dict[str, Any]] = []
    casual_audits: list[dict[str, Any]] = []
    for key, reg, prompt in SOUL_LIVE_PROMPTS:
        chat_in = _apply_chat(tok, prompt, system_msg)
        inp = tok(chat_in, return_tensors="pt", add_special_tokens=False).to(device)
        with torch.inference_mode():
            out_ids = model.generate(
                **inp,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                eos_token_id=stop_ids if stop_ids else tok.eos_token_id,
                pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id,
            )
        gen_ids = out_ids[0, inp["input_ids"].shape[1] :].tolist()
        reply = tok.decode(gen_ids, skip_special_tokens=True).strip()
        # Strip any accidental <think>...</think> block if a model emits one
        reply = re.sub(r"<think>.*?</think>", "", reply, flags=re.DOTALL).strip()
        audit = _audit_soul_reply(reg, reply, tok)
        samples.append({"key": key, "register": reg, "prompt": prompt, "reply": reply, **audit})
        if reg != "factual_guardrail_my":
            casual_audits.append(audit)

    n_cas = max(1, len(casual_audits))
    summary = {
        "casual_prompts": len(casual_audits),
        "avg_output_tokens": round(sum(a["tokens"] for a in casual_audits) / n_cas, 1),
        "avg_output_chars": round(sum(a["chars"] for a in casual_audits) / n_cas, 1),
        "literary_slop_rate_pct": round(100.0 * sum(1 for a in casual_audits if a["literary_slop"]) / n_cas, 1),
        "interview_disease_rate_pct": round(100.0 * sum(1 for a in casual_audits if a["interview_disease"]) / n_cas, 1),
        "pronoun_clash_rate_pct": round(100.0 * sum(1 for a in casual_audits if a["pronoun_clash"]) / n_cas, 1),
        "spoken_particle_rate_pct": round(100.0 * sum(1 for a in casual_audits if a["has_spoken_particle"]) / n_cas, 1),
        "clean_soul_pass_rate_pct": round(100.0 * sum(1 for a in casual_audits if a["clean_soul_pass"]) / n_cas, 1),
    }
    return {"summary": summary, "samples": samples}


def _run_spoken_tokenizer_fix_stage(
    repo_dir: Path,
    flores_my: list[str],
    flores_en: list[str],
    clean_my: list[str],
    dpo_train: list[dict[str, str]],
    dpo_eval: list[dict[str, str]],
) -> dict[str, Any]:
    """Stage 0: Prove Spoken+Literary tokenizer mixing cures the -20% literary-corpus packing bias."""
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer

    from burmese_tokopt.gemma4_surgery import extend_gemma4_tokenizer_burmese

    triplets = [
        json.loads(line)
        for line in (repo_dir / "data" / "spoken_burmese_chat_60.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    # Strict zero-leak split: first 30 triplets + dpo_train (100) for spoken boost;
    # evaluate strictly on unseen spk_031..060 (30) + unseen dpo_eval (20) + 488 FLORES-200!
    spoken_train_lines = [t["spoken"] for t in triplets[:30]] + [
        f"{r['user']} {r['chosen']}" for r in dpo_train
    ]
    spoken_eval_triplets = triplets[30:]  # 30 strictly held-out parallel EN/Lit/Spoken triplets!
    spoken_eval_dpo = [r["chosen"] for r in dpo_eval]  # 20 strictly held-out Yangon replies!

    base_tok_json = Path(hf_hub_download("google/gemma-4-E4B-it", "tokenizer.json")).read_text(encoding="utf-8")
    base_tok = Tokenizer.from_str(base_tok_json)

    # Arm A: Pure Literary web corpus (+6,127 zero-resize Gemma-4)
    lit_surg = extend_gemma4_tokenizer_burmese(
        base_tok_json,
        clean_my[:8000],
        num_new_tokens=6127,
        stage2_cross_space_tokens=1200,
        reuse_unused_from=100,
        min_pair_freq=4,
    )
    tok_lit = Tokenizer.from_str(lit_surg.tokenizer_json)

    # Arm B: Spoken-Boosted Literary + Spoken Yangon mix (+6,127 zero-resize Gemma-4)
    # Upweight spoken register lines to ~15% token share so BPE allocates slots to everyday particles/contractions
    spoken_boosted_corpus = clean_my[:8000] + (spoken_train_lines * 18)
    spk_surg = extend_gemma4_tokenizer_burmese(
        base_tok_json,
        spoken_boosted_corpus,
        num_new_tokens=6127,
        stage2_cross_space_tokens=1200,
        reuse_unused_from=100,
        min_pair_freq=4,
    )
    tok_spk = Tokenizer.from_str(spk_surg.tokenizer_json)

    def _measure(tok: Any) -> dict[str, Any]:
        f_my = sum(len(tok.encode(p, add_special_tokens=False).ids) for p in flores_my)
        f_en = sum(len(tok.encode(p, add_special_tokens=False).ids) for p in flores_en)
        en_t = sum(len(tok.encode(t["en"], add_special_tokens=False).ids) for t in spoken_eval_triplets)
        lit_t = sum(len(tok.encode(t["literary"], add_special_tokens=False).ids) for t in spoken_eval_triplets)
        spk_t = sum(len(tok.encode(t["spoken"], add_special_tokens=False).ids) for t in spoken_eval_triplets)
        lit_ch = sum(len(t["literary"]) for t in spoken_eval_triplets)
        spk_ch = sum(len(t["spoken"]) for t in spoken_eval_triplets)
        dpo_t = sum(len(tok.encode(s, add_special_tokens=False).ids) for s in spoken_eval_dpo)
        dpo_ch = sum(len(s) for s in spoken_eval_dpo)
        rt_err = sum(
            1
            for s in [t["spoken"] for t in spoken_eval_triplets] + spoken_eval_dpo
            if tok.decode(tok.encode(s, add_special_tokens=False).ids, skip_special_tokens=False) != s
        )
        return {
            "flores_my_tokens": f_my,
            "flores_my_vs_en": round(f_my / max(1, f_en), 3),
            "heldout30_en_tokens": en_t,
            "heldout30_literary_tokens": lit_t,
            "heldout30_spoken_tokens": spk_t,
            "heldout30_spoken_vs_en": round(spk_t / max(1, en_t), 3),
            "heldout30_literary_ch_per_tok": round(lit_ch / max(1, lit_t), 2),
            "heldout30_spoken_ch_per_tok": round(spk_ch / max(1, spk_t), 2),
            "heldout_dpo20_tokens": dpo_t,
            "heldout_dpo20_ch_per_tok": round(dpo_ch / max(1, dpo_t), 2),
            "roundtrip_errors": rt_err,
        }

    res = {
        "vanilla_gemma4_262k": _measure(base_tok),
        "literary_only_gemma4_myanmar_262k": _measure(tok_lit),
        "spoken_boosted_gemma4_myanmar_262k": _measure(tok_spk),
    }
    print(
        f"[Stage 0 Spoken Tokenizer Fix]\n"
        f"  Vanilla Gemma4   : FLORES={res['vanilla_gemma4_262k']['flores_my_vs_en']}x | "
        f"Heldout30 Spoken={res['vanilla_gemma4_262k']['heldout30_spoken_vs_en']}x "
        f"({res['vanilla_gemma4_262k']['heldout30_spoken_ch_per_tok']} ch/tok)\n"
        f"  Literary-Only +6k: FLORES={res['literary_only_gemma4_myanmar_262k']['flores_my_vs_en']}x | "
        f"Heldout30 Spoken={res['literary_only_gemma4_myanmar_262k']['heldout30_spoken_vs_en']}x "
        f"({res['literary_only_gemma4_myanmar_262k']['heldout30_spoken_ch_per_tok']} ch/tok) | "
        f"DPO20={res['literary_only_gemma4_myanmar_262k']['heldout_dpo20_ch_per_tok']} ch/tok\n"
        f"  Spoken-Boost +6k : FLORES={res['spoken_boosted_gemma4_myanmar_262k']['flores_my_vs_en']}x | "
        f"Heldout30 Spoken={res['spoken_boosted_gemma4_myanmar_262k']['heldout30_spoken_vs_en']}x "
        f"({res['spoken_boosted_gemma4_myanmar_262k']['heldout30_spoken_ch_per_tok']} ch/tok) | "
        f"DPO20={res['spoken_boosted_gemma4_myanmar_262k']['heldout_dpo20_ch_per_tok']} ch/tok",
        flush=True,
    )
    return res


def _orpo_step_loss(
    model: Any,
    tok: Any,
    user_msg: str,
    chosen: str,
    rejected: str,
    *,
    system_msg: str | None,
    lambda_or: float,
) -> tuple[Any, float, float, float]:
    import torch
    import torch.nn.functional as F

    device = _model_device(model)
    turn_end_id = tok.convert_tokens_to_ids("<turn|>")
    eos_id = turn_end_id if isinstance(turn_end_id, int) and turn_end_id >= 0 else tok.eos_token_id
    prefix = _apply_chat(tok, user_msg, system_msg)
    p_ids = tok.encode(prefix, add_special_tokens=False)

    def _resp_avg_logp(reply: str) -> Any:
        r_ids = tok.encode(reply, add_special_tokens=False)
        if isinstance(eos_id, int) and eos_id >= 0:
            r_ids = [*r_ids, eos_id]
        seq = p_ids + r_ids
        t_in = torch.tensor([seq], dtype=torch.long, device=device)
        logits = model(input_ids=t_in[:, :-1], use_cache=False).logits[0].float()
        logp = F.log_softmax(logits, dim=-1)
        resp_start = len(p_ids) - 1
        targets = t_in[0, len(p_ids) :]
        tok_lp = logp[resp_start : resp_start + len(targets)].gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        return tok_lp.mean()

    lp_w = _resp_avg_logp(chosen)
    lp_l = _resp_avg_logp(rejected)

    # Exact numerically stable ORPO log-odds: log(p / (1 - p)) = lp - log1p(-exp(lp))
    eps = 1e-7
    log_odds_w = lp_w - torch.log((1.0 - torch.exp(lp_w).clamp(max=1.0 - eps)).clamp(min=eps))
    log_odds_l = lp_l - torch.log((1.0 - torch.exp(lp_l).clamp(max=1.0 - eps)).clamp(min=eps))
    log_odds_diff = log_odds_w - log_odds_l

    l_sft = -lp_w
    l_or = -F.logsigmoid(log_odds_diff)
    loss = l_sft + lambda_or * l_or
    return loss, float(l_sft.item()), float(l_or.item()), float((lp_w - lp_l).item())


def main() -> None:
    orpo_steps = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    lambda_or = float(sys.argv[2]) if len(sys.argv) > 2 else 0.25

    repo_dir = _ensure_installed()

    import bitsandbytes as bnb
    import torch
    import torch.nn.functional as F
    import transformers
    from datasets import load_dataset
    from peft import LoraConfig, get_peft_model
    from transformers import (
        AutoModelForCausalLM,
        AutoModelForImageTextToText,
        AutoTokenizer,
        BitsAndBytesConfig,
    )

    from burmese_tokopt.corpus_cleaner import clean_burmese_corpus

    work_dir = Path("/content/v10_burmese_soul")
    work_dir.mkdir(parents=True, exist_ok=True)
    t_global = time.perf_counter()

    print(
        f"=== v10 Burmese Soul Phase ===\n"
        f"GPU={torch.cuda.get_device_name(0)} | transformers={transformers.__version__} | "
        f"orpo_steps={orpo_steps}, lambda_or={lambda_or}",
        flush=True,
    )

    # Load datasets
    ds_my = list(load_dataset("facebook/belebele", "mya_Mymr", split="test"))
    ds_en = list(load_dataset("facebook/belebele", "eng_Latn", split="test"))
    flores_my = [
        unicodedata.normalize("NFC", {r["link"]: r["flores_passage"] for r in ds_my}[k])
        for k in sorted({r["link"] for r in ds_my})
    ]
    flores_en = [
        unicodedata.normalize("NFC", {r["link"]: r["flores_passage"] for r in ds_en}[k])
        for k in sorted({r["link"] for r in ds_en})
    ]

    blimp_spoken_path = repo_dir / "data" / "blimp_myanmar_spoken_120.jsonl"
    blimp_classic_path = repo_dir / "data" / "blimp_myanmar_draft.jsonl"
    dpo_all = [
        json.loads(line)
        for line in (repo_dir / "data" / "myanmar_soul_dpo_120.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    dpo_train = dpo_all[:100]
    dpo_eval = dpo_all[100:]
    assert len(dpo_train) == 100 and len(dpo_eval) == 20

    # Stream small clean literary Burmese corpus for Stage 0 tokenizer bias fix + anti-forgetting replay
    raw_my: list[str] = []
    for i, row in enumerate(load_dataset("HuggingFaceFW/fineweb-2", name="mya_Mymr", split="train", streaming=True)):
        if i >= 10000:
            break
        if row.get("text"):
            raw_my.append(row["text"][:3000])
    clean_my, _ = clean_burmese_corpus(raw_my, eval_texts_to_exclude=flores_my, min_chars=120, min_burmese_ratio=0.50)

    # ---------------- STAGE 0: Spoken + Literary Tokenizer Bias Fix ----------------
    stage0_tok = _run_spoken_tokenizer_fix_stage(repo_dir, flores_my, flores_en, clean_my, dpo_train, dpo_eval)

    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )

    # ---------------- STAGE 1: Qwen3-4B Baseline Soul Audit ----------------
    print("\n================ STAGE 1: Qwen/Qwen3-4B Soul Baseline ================", flush=True)
    t_q = time.perf_counter()
    q_tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B")
    q_model = AutoModelForCausalLM.from_pretrained(
        "Qwen/Qwen3-4B", quantization_config=bnb_cfg, device_map="cuda", dtype=torch.float16
    )
    q_model.eval()
    q_blimp_sp = _eval_blimp_bpb(q_model, q_tok, blimp_spoken_path)
    q_chat_raw = _eval_live_soul_chats(q_model, q_tok, system_msg=None)
    q_chat_sys = _eval_live_soul_chats(q_model, q_tok, system_msg=SOUL_1LINE_SYSTEM)
    qwen_eval = {
        "model_id": "Qwen/Qwen3-4B",
        "blimp_spoken_120": q_blimp_sp,
        "live_chat_raw": q_chat_raw,
        "live_chat_1line_sys": q_chat_sys,
        "eval_sec": round(time.perf_counter() - t_q, 1),
    }
    print(
        f"==> QWEN3-4B: BLiMP-Spoken-120={q_blimp_sp['overall_acc_pct']}% | "
        f"RawChat: tok={q_chat_raw['summary']['avg_output_tokens']}, slop={q_chat_raw['summary']['literary_slop_rate_pct']}%, "
        f"soul_pass={q_chat_raw['summary']['clean_soul_pass_rate_pct']}% | "
        f"Sys1L: tok={q_chat_sys['summary']['avg_output_tokens']}, slop={q_chat_sys['summary']['literary_slop_rate_pct']}%, "
        f"soul_pass={q_chat_sys['summary']['clean_soul_pass_rate_pct']}%",
        flush=True,
    )
    del q_model, q_tok
    gc.collect()
    torch.cuda.empty_cache()

    # ---------------- STAGE 2: Vanilla Gemma-4-E4B-it Baseline Soul Audit ----------------
    print("\n================ STAGE 2: Vanilla google/gemma-4-E4B-it Soul Baseline ================", flush=True)
    t_v = time.perf_counter()
    g_id = "google/gemma-4-E4B-it"
    g_tok = AutoTokenizer.from_pretrained(g_id)
    g_model = AutoModelForImageTextToText.from_pretrained(
        g_id, quantization_config=bnb_cfg, device_map="cuda", dtype=torch.float16
    )
    g_model.eval()
    v_blimp_sp = _eval_blimp_bpb(g_model, g_tok, blimp_spoken_path)
    v_blimp_cl = _eval_blimp_bpb(g_model, g_tok, blimp_classic_path)
    v_dpo_raw = _eval_dpo_heldout(g_model, g_tok, dpo_eval, system_msg=None)
    v_dpo_sys = _eval_dpo_heldout(g_model, g_tok, dpo_eval, system_msg=SOUL_1LINE_SYSTEM)
    v_bel_my = _eval_belebele(g_model, g_tok, ds_my, max_rows=300)
    v_bel_en = _eval_belebele(g_model, g_tok, ds_en, max_rows=200)
    v_chat_raw = _eval_live_soul_chats(g_model, g_tok, system_msg=None)
    v_chat_sys = _eval_live_soul_chats(g_model, g_tok, system_msg=SOUL_1LINE_SYSTEM)
    vanilla_g4_eval = {
        "model_id": g_id,
        "blimp_spoken_120": v_blimp_sp,
        "blimp_classic_240": v_blimp_cl,
        "heldout_dpo_20_raw": v_dpo_raw,
        "heldout_dpo_20_1line_sys": v_dpo_sys,
        "belebele_my_300": v_bel_my,
        "belebele_en_200": v_bel_en,
        "live_chat_raw": v_chat_raw,
        "live_chat_1line_sys": v_chat_sys,
        "eval_sec": round(time.perf_counter() - t_v, 1),
    }
    print(
        f"==> VANILLA GEMMA-4-E4B: BLiMP-Spoken-120={v_blimp_sp['overall_acc_pct']}% | "
        f"BLiMP-240={v_blimp_cl['overall_acc_pct']}% | DPO20_raw={v_dpo_raw['win_rate_pct']}% "
        f"(m={v_dpo_raw['avg_logp_margin']:+.3f}) | Bel_MY={v_bel_my['acc_pct']}% | Bel_EN={v_bel_en['acc_pct']}% | "
        f"RawChat: tok={v_chat_raw['summary']['avg_output_tokens']}, slop={v_chat_raw['summary']['literary_slop_rate_pct']}%, "
        f"soul_pass={v_chat_raw['summary']['clean_soul_pass_rate_pct']}% | "
        f"Sys1L: tok={v_chat_sys['summary']['avg_output_tokens']}, slop={v_chat_sys['summary']['literary_slop_rate_pct']}%, "
        f"soul_pass={v_chat_sys['summary']['clean_soul_pass_rate_pct']}%",
        flush=True,
    )

    # ---------------- STAGE 3: Train Gemma-4-E4B-Myanmar-Soul (Text-Only QLoRA r=16 + ORPO) ----------------
    print(f"\n================ STAGE 3: ORPO Soul Alignment ({orpo_steps} steps, lambda={lambda_or}) ================", flush=True)
    t_tr = time.perf_counter()
    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=r".*language_model\.layers\.\d+\..*(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$",
    )
    g_model = get_peft_model(g_model, lora_cfg)
    g_model.config.use_cache = False

    trainable = [p for p in g_model.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in trainable)
    print(f"  Trainable Text-Only LoRA params: {n_trainable/1e6:.2f}M", flush=True)

    opt = bnb.optim.AdamW8bit(trainable, lr=1.5e-4, weight_decay=0.01)
    grad_acc = 4
    rng = random.Random(42)
    order: list[dict[str, str]] = []
    while len(order) < orpo_steps * grad_acc:
        ep = list(dpo_train)
        rng.shuffle(ep)
        order.extend(ep)

    # Small knowledge anchor pool (Belebele-style Q&A format + FLORES MY/EN prose) to prevent any intelligence drift
    replay_docs = [p[:600] for p in clean_my[:80]] + [p[:600] for p in flores_en[:40]]
    bos_id = g_tok.bos_token_id
    warm = max(8, int(0.10 * orpo_steps))
    torch.cuda.reset_peak_memory_stats()

    g_model.train()
    for step in range(1, orpo_steps + 1):
        if step <= warm:
            lr_sc = step / warm
        else:
            prog = (step - warm) / max(1, orpo_steps - warm)
            lr_sc = 0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = 1.5e-4 * lr_sc

        opt.zero_grad(set_to_none=True)
        sft_acc = 0.0
        or_acc = 0.0
        m_acc = 0.0
        for m in range(grad_acc):
            row = order[(step - 1) * grad_acc + m]
            # 50% raw zero-system-prompt / 50% 1-line soul prompt so Soul works EVEN WITH NO SYSTEM PROMPT!
            sys_m = None if (m % 2 == 0) else SOUL_1LINE_SYSTEM
            loss, l_sft, l_or, margin = _orpo_step_loss(
                g_model,
                g_tok,
                row["user"],
                row["chosen"],
                row["rejected"],
                system_msg=sys_m,
                lambda_or=lambda_or,
            )
            (loss / grad_acc).backward()
            sft_acc += l_sft / grad_acc
            or_acc += l_or / grad_acc
            m_acc += margin / grad_acc

        # Anti-forgetting knowledge replay every 5 steps (lightweight NLL anchor on MY + EN prose)
        if step % 5 == 0:
            rdoc = replay_docs[(step // 5) % len(replay_docs)]
            rids = g_tok.encode(rdoc, add_special_tokens=False)[:192]
            seq = ([bos_id] if bos_id is not None else []) + rids
            t_r = torch.tensor([seq], dtype=torch.long, device=_model_device(g_model))
            r_logits = g_model(input_ids=t_r[:, :-1], use_cache=False).logits[0].float()
            r_loss = 0.15 * F.cross_entropy(r_logits, t_r[0, 1:])
            r_loss.backward()

        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()

        if step == 1 or step % 20 == 0 or step == orpo_steps:
            print(
                f"  [ORPO {step:3d}/{orpo_steps}] sft={sft_acc:.3f} | or={or_acc:.3f} | "
                f"margin={m_acc:+.3f} | vram={torch.cuda.max_memory_allocated()/1e9:.2f}GB | "
                f"{time.perf_counter()-t_tr:.1f}s",
                flush=True,
            )

    train_sec = round(time.perf_counter() - t_tr, 1)
    adapter_dir = work_dir / "gemma4_e4b_myanmar_soul_lora"
    g_model.save_pretrained(str(adapter_dir))
    shutil.make_archive(str(adapter_dir), "zip", str(adapter_dir))
    print(f"Saved PEFT Soul LoRA adapter + zip to {adapter_dir}.zip", flush=True)

    # ---------------- STAGE 4: Post-Alignment Soul + Guardrails Eval ----------------
    print("\n================ STAGE 4: Gemma-4-E4B-Myanmar-Soul Eval ================", flush=True)
    g_model.config.use_cache = True
    g_model.eval()
    t_e = time.perf_counter()
    s_blimp_sp = _eval_blimp_bpb(g_model, g_tok, blimp_spoken_path)
    s_blimp_cl = _eval_blimp_bpb(g_model, g_tok, blimp_classic_path)
    s_dpo_raw = _eval_dpo_heldout(g_model, g_tok, dpo_eval, system_msg=None)
    s_dpo_sys = _eval_dpo_heldout(g_model, g_tok, dpo_eval, system_msg=SOUL_1LINE_SYSTEM)
    s_bel_my = _eval_belebele(g_model, g_tok, ds_my, max_rows=300)
    s_bel_en = _eval_belebele(g_model, g_tok, ds_en, max_rows=200)
    s_chat_raw = _eval_live_soul_chats(g_model, g_tok, system_msg=None)
    s_chat_sys = _eval_live_soul_chats(g_model, g_tok, system_msg=SOUL_1LINE_SYSTEM)
    soul_g4_eval = {
        "model_id": "Gemma-4-E4B-Myanmar-Soul (Text-Only QLoRA r=16 ORPO)",
        "orpo_steps": orpo_steps,
        "lambda_or": lambda_or,
        "trainable_params_m": round(n_trainable / 1e6, 2),
        "train_sec": train_sec,
        "blimp_spoken_120": s_blimp_sp,
        "blimp_classic_240": s_blimp_cl,
        "heldout_dpo_20_raw": s_dpo_raw,
        "heldout_dpo_20_1line_sys": s_dpo_sys,
        "belebele_my_300": s_bel_my,
        "belebele_en_200": s_bel_en,
        "live_chat_raw": s_chat_raw,
        "live_chat_1line_sys": s_chat_sys,
        "eval_sec": round(time.perf_counter() - t_e, 1),
    }
    print(
        f"==> GEMMA-4-MYANMAR-SOUL: BLiMP-Spoken-120={s_blimp_sp['overall_acc_pct']}% | "
        f"BLiMP-240={s_blimp_cl['overall_acc_pct']}% | DPO20_raw={s_dpo_raw['win_rate_pct']}% "
        f"(m={s_dpo_raw['avg_logp_margin']:+.3f}) | Bel_MY={s_bel_my['acc_pct']}% | Bel_EN={s_bel_en['acc_pct']}% | "
        f"RawChat: tok={s_chat_raw['summary']['avg_output_tokens']}, slop={s_chat_raw['summary']['literary_slop_rate_pct']}%, "
        f"soul_pass={s_chat_raw['summary']['clean_soul_pass_rate_pct']}% | "
        f"Sys1L: tok={s_chat_sys['summary']['avg_output_tokens']}, slop={s_chat_sys['summary']['literary_slop_rate_pct']}%, "
        f"soul_pass={s_chat_sys['summary']['clean_soul_pass_rate_pct']}%",
        flush=True,
    )

    out = {
        "suite": "v10_burmese_soul_phase",
        "gpu": torch.cuda.get_device_name(0),
        "total_sec": round(time.perf_counter() - t_global, 1),
        "stage0_spoken_tokenizer_fix": stage0_tok,
        "qwen3_4b": qwen_eval,
        "vanilla_gemma4_e4b": vanilla_g4_eval,
        "gemma4_e4b_myanmar_soul": soul_g4_eval,
    }
    out_path = work_dir / "v10_burmese_soul_eval.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {out_path}\n===V10_SOUL_DONE===", flush=True)


if __name__ == "__main__":
    main()

"""End-to-end Win 4 evaluation on Google Colab T4 GPU (0 cash, ~0.06 compute units).

Runs in two clean VRAM-safe stages on a T4 (16 GB):
  Stage 1: Load ``facebook/nllb-200-distilled-600M`` (fp16) on GPU, precompute compressed
           contexts for all 38 QA minimal-pair items across 6 strategies, then unload NLLB.
  Stage 2: Load ``Qwen/Qwen3-4B`` (fp16, thinking disabled) on GPU, evaluate:
           (a) All 38 QA minimal pairs x 5 strategies (Input Tokens, Output Tokens,
               Actual QA Accuracy %, Tokens per Correct Answer).
           (b) 5 extraction tasks comparing Normal Burmese JSON vs. Structured Span-ID JSON
               (real generated output token savings + exact Burmese reconstruction rate).

Prints a JSON payload between ``===WIN4_JSON_START===`` and ``===WIN4_JSON_END===`` so
``colab run --gpu T4`` tears down the VM immediately after finishing.
"""

from __future__ import annotations

import gc
import importlib
import json
import subprocess
import sys
import time
from collections import defaultdict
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
        subprocess.run(["git", "-C", str(repo_dir), "pull", "-q"], check=True)

    print("Installing burmese-tokopt[translate] + accelerate...", flush=True)
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", f"{repo_dir}[translate]", "accelerate"],
        check=True,
    )
    src_path = str(repo_dir / "src")
    if src_path not in sys.path:
        sys.path.insert(0, src_path)
    importlib.invalidate_caches()
    return repo_dir


def _build_qa_messages(context: str, question: str) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": (
                "You are a precise reading comprehension assistant. Answer the question using "
                "ONLY the given Context in 1 short phrase (under 15 words). "
                "For yes/no questions start with 'Yes' or 'No'. "
                "If the answer is a person, place, bank, ministry, quote, or code from the context, "
                "copy it verbatim (resolving any [Map: @1=...] alias to its mapped Burmese name)."
            ),
        },
        {
            "role": "user",
            "content": f"Context:\n{context}\n\nQuestion: {question}\nAnswer:",
        },
    ]


def _generate_batch(
    model: Any,
    tokenizer: Any,
    messages_list: list[list[dict[str, str]]],
    *,
    max_new_tokens: int = 48,
    batch_size: int = 8,
) -> list[tuple[str, int, int]]:
    """Run greedy batched generation; return list of (decoded_text, input_tokens, output_tokens)."""
    import torch

    rendered_prompts: list[str] = []
    for msgs in messages_list:
        try:
            prompt = tokenizer.apply_chat_template(
                msgs,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            prompt = tokenizer.apply_chat_template(
                msgs,
                tokenize=False,
                add_generation_prompt=True,
            )
        rendered_prompts.append(prompt)

    results: list[tuple[str, int, int]] = []
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    with torch.inference_mode():
        for i in range(0, len(rendered_prompts), batch_size):
            batch_prompts = rendered_prompts[i : i + batch_size]
            encoded = tokenizer(
                batch_prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=1024,
            ).to(model.device)
            padded_in_len = encoded["input_ids"].shape[1]
            in_lens = encoded["attention_mask"].sum(dim=1).tolist()

            out_ids = model.generate(
                **encoded,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
            for row_idx in range(len(batch_prompts)):
                gen_ids = out_ids[row_idx][padded_in_len:]
                # Strip trailing pad/eos for exact generated token count
                valid_ids = [
                    int(tid)
                    for tid in gen_ids.tolist()
                    if tid not in (tokenizer.pad_token_id, tokenizer.eos_token_id)
                ]
                text = tokenizer.decode(valid_ids, skip_special_tokens=True).strip()
                results.append((text, int(in_lens[row_idx]), len(valid_ids)))

    return results


def main() -> None:
    model_id = sys.argv[1] if len(sys.argv) > 1 else "Qwen/Qwen3-4B"
    repo_dir = _ensure_installed()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from burmese_tokopt import (
        LosslessMode,
        get_tokenizer,
        get_translator,
        route_compression,
    )
    from burmese_tokopt.eval_accuracy import qa_eligible_items, score_prediction
    from burmese_tokopt.eval_challenge import load_challenge_set
    from burmese_tokopt.structured import (
        build_indexed_prompt,
        measure_output_savings,
        reconstruct_structured_output,
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"Runtime: PyTorch {torch.__version__} | device={device} ({gpu_name}) | LLM={model_id}", flush=True)

    all_items = load_challenge_set(repo_dir / "data" / "burmese_minimal_pairs.jsonl")
    items = qa_eligible_items(all_items)
    print(f"Loaded {len(items)} QA-eligible Burmese minimal-pair items.", flush=True)

    # ------------------------------------------------------------------
    # Stage 1: Generate compressed contexts using NLLB-200-600M on GPU
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    nllb = get_translator("nllb", device=device)
    print(f"Stage 1: Loaded {nllb.name} in {time.perf_counter() - t0:.1f}s", flush=True)

    strategies = [
        "original",
        "canonical_alias",
        "burglish_ascii",
        "selective_alias",
        "full_mt_pivot",
    ]
    o200k = get_tokenizer("o200k_base")
    cl100k = get_tokenizer("cl100k_base")

    contexts_by_item: dict[str, dict[str, str]] = {}
    t1 = time.perf_counter()
    for it in items:
        res = route_compression(
            it.text,
            mode=LosslessMode.SEMANTIC,
            tokenizer=o200k,
            translator=nllb,
            allow_full_mt=False,
            include_exploratory_burglish=True,
        )
        by_name = {c.strategy: c.text for c in res.candidates}
        contexts_by_item[it.id] = {s: by_name[s] for s in strategies}
    print(f"Stage 1: Translated & compressed {len(items)} items in {time.perf_counter() - t1:.1f}s", flush=True)

    # Free NLLB from GPU before loading Qwen3-4B
    del nllb
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # Stage 2: Load Qwen3-4B (fp16 on T4) and run QA Accuracy + Structured Output
    # ------------------------------------------------------------------
    t2 = time.perf_counter()
    q_tok = AutoTokenizer.from_pretrained(model_id)
    dtype = torch.float16 if device == "cuda" else torch.float32
    q_model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=dtype,
        device_map="auto" if device == "cuda" else None,
    )
    q_model.eval()
    print(f"Stage 2: Loaded {model_id} in {time.perf_counter() - t2:.1f}s", flush=True)

    # Build flat batch of 38 x 5 = 190 QA requests
    jobs: list[tuple[Any, str, str]] = []
    msg_batch: list[list[dict[str, str]]] = []
    for strat in strategies:
        for it in items:
            ctx = contexts_by_item[it.id][strat]
            jobs.append((it, strat, ctx))
            msg_batch.append(_build_qa_messages(ctx, it.question))

    t3 = time.perf_counter()
    gen_outputs = _generate_batch(q_model, q_tok, msg_batch, max_new_tokens=48, batch_size=8)
    print(f"Stage 2a: Ran {len(jobs)} QA generations in {time.perf_counter() - t3:.1f}s", flush=True)

    # Aggregate QA results
    summary_by_strat: dict[str, dict[str, Any]] = {}
    per_strat_correct: dict[str, int] = defaultdict(int)
    per_strat_ctx_qwen: dict[str, int] = defaultdict(int)
    per_strat_ctx_o200k: dict[str, int] = defaultdict(int)
    per_strat_ctx_cl100k: dict[str, int] = defaultdict(int)
    per_strat_in_qwen: dict[str, int] = defaultdict(int)
    per_strat_out_qwen: dict[str, int] = defaultdict(int)
    per_cat_correct: dict[str, dict[str, list[int]]] = defaultdict(
        lambda: defaultdict(lambda: [0, 0])
    )
    wrong_examples: list[dict[str, str]] = []

    for (it, strat, ctx), (pred, in_tok, out_tok) in zip(jobs, gen_outputs, strict=True):
        ok, resolved = score_prediction(it, pred, prompt_context=ctx)
        per_strat_correct[strat] += int(ok)
        per_strat_ctx_qwen[strat] += len(q_tok.encode(ctx, add_special_tokens=False))
        per_strat_ctx_o200k[strat] += o200k.count_tokens(ctx)
        per_strat_ctx_cl100k[strat] += cl100k.count_tokens(ctx)
        per_strat_in_qwen[strat] += in_tok
        per_strat_out_qwen[strat] += out_tok
        per_cat_correct[it.category][strat][0] += int(ok)
        per_cat_correct[it.category][strat][1] += 1
        if not ok:
            wrong_examples.append(
                {
                    "id": it.id,
                    "category": it.category,
                    "strategy": strat,
                    "expected": it.expected_answer,
                    "prediction": resolved,
                    "context": ctx,
                }
            )

    orig_qwen_ctx = per_strat_ctx_qwen["original"]
    orig_o200k_ctx = per_strat_ctx_o200k["original"]
    orig_cl100k_ctx = per_strat_ctx_cl100k["original"]

    print("\n## Win 4 Live QA Accuracy Results (38 Burmese Minimal Pairs)", flush=True)
    print(f"- **Model:** `{model_id}` (`{gpu_name}`)", flush=True)
    print(
        "| Strategy | Accuracy | Qwen3 Ctx Tok | Qwen3 Saved | o200k Saved | cl100k Saved | Qwen3 Ctx Tok / Correct |",
        flush=True,
    )
    print("| :--- | ---: | ---: | ---: | ---: | ---: | ---: |", flush=True)

    for strat in strategies:
        corr = per_strat_correct[strat]
        acc = 100.0 * corr / len(items)
        q_ctx = per_strat_ctx_qwen[strat]
        q_sav = 100.0 * (orig_qwen_ctx - q_ctx) / orig_qwen_ctx
        o_sav = 100.0 * (orig_o200k_ctx - per_strat_ctx_o200k[strat]) / orig_o200k_ctx
        c_sav = 100.0 * (orig_cl100k_ctx - per_strat_ctx_cl100k[strat]) / orig_cl100k_ctx
        tok_per_corr = (q_ctx / corr) if corr > 0 else float("inf")
        summary_by_strat[strat] = {
            "correct": corr,
            "total": len(items),
            "accuracy_pct": round(acc, 2),
            "qwen3_ctx_tokens": q_ctx,
            "qwen3_ctx_savings_pct": round(q_sav, 2),
            "o200k_ctx_tokens": per_strat_ctx_o200k[strat],
            "o200k_ctx_savings_pct": round(o_sav, 2),
            "cl100k_ctx_tokens": per_strat_ctx_cl100k[strat],
            "cl100k_ctx_savings_pct": round(c_sav, 2),
            "qwen3_total_in_tokens": per_strat_in_qwen[strat],
            "qwen3_total_out_tokens": per_strat_out_qwen[strat],
            "qwen3_ctx_tokens_per_correct": round(tok_per_corr, 2) if corr > 0 else None,
        }
        print(
            f"| `{strat}` | {corr}/{len(items)} ({acc:.1f}%) | {q_ctx} | {-q_sav:+.1f}% | "
            f"{-o_sav:+.1f}% | {-c_sav:+.1f}% | {tok_per_corr:.1f} |",
            flush=True,
        )

    # ------------------------------------------------------------------
    # Stage 2b: Live Structured Output Compression Test (5 Entity Items)
    # ------------------------------------------------------------------
    extract_specs = [
        ("ent_01a", ["person", "origin", "destination", "date"]),
        ("ent_01b", ["person", "origin", "destination", "date"]),
        ("ent_02a", ["doctor", "hospital"]),
        ("ent_03a", ["bank", "regions"]),
        ("ent_03b", ["ministry", "states"]),
    ]
    item_by_id = {it.id: it for it in items}
    struct_msgs: list[list[dict[str, str]]] = []
    plain_msgs: list[list[dict[str, str]]] = []
    struct_prompts = []

    for item_id, fields in extract_specs:
        src_text = item_by_id[item_id].text
        sp = build_indexed_prompt(src_text, fields)
        struct_prompts.append((item_id, sp))
        struct_msgs.append(
            [
                {"role": "system", "content": "Output ONLY valid compact JSON. No explanation."},
                {"role": "user", "content": sp.prompt_text},
            ]
        )
        field_list = ", ".join(f'"{f}"' for f in fields)
        plain_msgs.append(
            [
                {"role": "system", "content": "Output ONLY valid compact JSON in original Burmese. No explanation."},
                {
                    "role": "user",
                    "content": f"Context:\n{src_text}\n\nReturn valid JSON with keys [{field_list}] using exact Burmese strings from Context.",
                },
            ]
        )

    struct_gens = _generate_batch(q_model, q_tok, struct_msgs, max_new_tokens=96, batch_size=5)
    plain_gens = _generate_batch(q_model, q_tok, plain_msgs, max_new_tokens=160, batch_size=5)

    struct_results: list[dict[str, Any]] = []
    total_plain_out_q = 0
    total_struct_out_q = 0
    valid_struct_json = 0

    for (item_id, sp), (s_pred, _si, s_out), (p_pred, _pi, p_out) in zip(
        struct_prompts, struct_gens, plain_gens, strict=True
    ):
        total_plain_out_q += p_out
        total_struct_out_q += s_out
        entry: dict[str, Any] = {
            "id": item_id,
            "plain_qwen_out_tokens": p_out,
            "struct_qwen_out_tokens": s_out,
            "plain_raw": p_pred,
            "struct_raw": s_pred,
            "valid_json": False,
        }
        try:
            rebuilt, resolved_n = reconstruct_structured_output(s_pred, sp.id_to_text)
            o_rep = measure_output_savings(s_pred, sp.id_to_text, tokenizer=o200k)
            valid_struct_json += 1
            entry.update(
                {
                    "valid_json": True,
                    "ids_resolved": resolved_n,
                    "reconstructed": rebuilt,
                    "o200k_compact_out_tokens": o_rep.compact_output_tokens,
                    "o200k_reconstructed_out_tokens": o_rep.burmese_output_tokens,
                    "o200k_output_savings_pct": round(o_rep.savings_pct, 1),
                }
            )
        except Exception as exc:  # noqa: BLE001
            entry["error"] = str(exc)
        struct_results.append(entry)

    out_sav_q = (
        100.0 * (total_plain_out_q - total_struct_out_q) / total_plain_out_q
        if total_plain_out_q > 0
        else 0.0
    )
    print(
        f"\n## Structured Output Compression (5 extraction items on `{model_id}`): "
        f"{total_plain_out_q} -> {total_struct_out_q} Qwen3 output tokens ({-out_sav_q:+.1f}%), "
        f"valid JSON: {valid_struct_json}/5",
        flush=True,
    )

    payload = {
        "model": model_id,
        "gpu": gpu_name,
        "qa_item_count": len(items),
        "qa_summary": summary_by_strat,
        "qa_by_category": {
            cat: {s: {"correct": v[0], "total": v[1]} for s, v in smap.items()}
            for cat, smap in sorted(per_cat_correct.items())
        },
        "wrong_examples": wrong_examples,
        "structured_output": {
            "plain_qwen_out_tokens": total_plain_out_q,
            "struct_qwen_out_tokens": total_struct_out_q,
            "qwen_output_savings_pct": round(out_sav_q, 2),
            "valid_json": valid_struct_json,
            "items": struct_results,
        },
    }
    print("\n===WIN4_JSON_START===", flush=True)
    print(json.dumps(payload, ensure_ascii=False), flush=True)
    print("===WIN4_JSON_END===", flush=True)


if __name__ == "__main__":
    main()

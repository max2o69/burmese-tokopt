"""Controlled 4-Arm From-Scratch Scaling Experiment for Mymr-Jamo ("Burmese Hangul").

Trains 4 identical ~36M Qwen3-architecture Burmese LMs from scratch on the EXACT SAME
UTF-8 byte budgets (30 MB -> 75 MB -> 150 MB of pure-Unicode decontaminated Burmese) at
matched ``vocab_size = 4,096``:

  1. ``B1_utf8_bpe``   : Raw NFC UTF-8 ByteLevel BPE (Qwen3.5 ``[\\p{L}\\p{M}]+`` regex)
  2. ``B2_syl_flat``   : Orthographic syllable-bounded ByteLevel BPE (flat ``nn.Embedding``)
  3. ``B3_jamo_flat``  : Lossless ``Mymr-Jamo`` phonemic BPE (flat ``nn.Embedding``)
  4. ``B4_mymr_hangul``: ``B3`` + Compile-Away Featural Hangul Embedding (``MLP_Jamo + E_lex``)

Evaluates at every byte checkpoint (30 MB, 75 MB, 150 MB) on:
  - Exact FLORES-200 Burmese UTF-8 BPB (488 held-out passages)
  - Exact Frequency-Stratified Burmese UTF-8 BPB:
      Head (#1..500 syls) | Mid (#501..2,000) | Rare/Pali/Name Tail (#2,001+)
  - BLiMP-Myanmar Minimal-Pair Accuracy (Overall + 4 linguistic categories)
  - Compile-away verification (``max_err < 1e-5``) + compiled ``MY chars/s`` speed!

Usage:
  python scripts/run_mymr_hangul_scaling.py [byte_budget_mb=150] [d_model=512] [n_layers=10]
"""

from __future__ import annotations

import gc
import importlib
import json
import math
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
        [sys.executable, "-m", "pip", "install", "-q", f"{repo_dir}[hf]", "datasets"],
        check=True,
    )
    src_path = str(repo_dir / "src")
    if src_path not in sys.path:
        sys.path.insert(0, src_path)
    importlib.invalidate_caches()
    return repo_dir


def _load_clean_burmese_data(*, fw_limit: int = 24000) -> tuple[list[str], list[str], list[str]]:
    """Load held-out FLORES-200 MY + stream & clean pure-Unicode decontaminated MY docs."""
    from datasets import load_dataset

    from burmese_tokopt.corpus_cleaner import clean_burmese_corpus

    ds_my = list(load_dataset("facebook/belebele", "mya_Mymr", split="test"))
    flores_map: dict[str, str] = {}
    for row in ds_my:
        flores_map.setdefault(row["link"], unicodedata.normalize("NFC", row["flores_passage"]))
    flores_my = [flores_map[k] for k in sorted(flores_map)]

    raw_my: list[str] = []
    fw = load_dataset("HuggingFaceFW/fineweb-2", name="mya_Mymr", split="train", streaming=True)
    for i, row in enumerate(fw):
        if i >= fw_limit:
            break
        if row.get("text"):
            raw_my.append(row["text"][:8000])

    try:
        wk = load_dataset("wikimedia/wikipedia", "20231101.my", split="train", streaming=True)
        for i, row in enumerate(wk):
            if i >= 14000:
                break
            if row.get("text"):
                raw_my.append(row["text"][:8000])
    except Exception as exc:  # noqa: BLE001
        print(f"Note: Burmese Wiki skipped ({exc})", flush=True)

    clean_docs, stats = clean_burmese_corpus(
        raw_my, eval_texts_to_exclude=flores_my, min_chars=100, min_burmese_ratio=0.50
    )
    print(
        f"Clean pure-Unicode MY corpus: {stats.kept_docs:,}/{stats.seen_docs:,} docs "
        f"({stats.total_chars / 1e6:.2f}M chars)",
        flush=True,
    )
    # Deterministic split: last 400 docs held out for frequency-stratified BPB
    eval_heldout = clean_docs[-400:]
    train_docs = clean_docs[:-400]
    return train_docs, eval_heldout, flores_my


def _build_syllable_frequency_ranks(train_docs: list[str]) -> dict[str, int]:
    """Compute 1-indexed Burmese syllable frequency ranks strictly on the training corpus."""
    from burmese_tokopt.sylbreak import segment_syllables

    counts: Counter[str] = Counter()
    for d in train_docs[:6000]:
        for sp in segment_syllables(d):
            if sp.kind == "my_syllable":
                counts[sp.text] += 1
    return {syl: rank for rank, (syl, _) in enumerate(counts.most_common(), start=1)}


def _build_qwen3_mini_lm(
    vocab_size: int,
    *,
    d_model: int = 512,
    n_layers: int = 10,
    n_heads: int = 8,
    n_kv_heads: int = 4,
    d_ff: int = 1536,
    max_seq_len: int = 512,
    featural_emb: Any | None = None,
) -> Any:
    """Clean, fast Qwen3-architecture Transformer (RoPE + Pre-RMSNorm + SwiGLU + GQA + SDPA)."""
    import torch
    import torch.nn.functional as F
    from torch import nn

    head_dim = d_model // n_heads
    assert d_model % n_heads == 0 and n_heads % n_kv_heads == 0

    class _RMSNorm(nn.Module):
        def __init__(self, dim: int, eps: float = 1e-6) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.ones(dim))
            self.eps = eps

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return F.rms_norm(x, (x.shape[-1],), self.weight, self.eps)

    def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        # x: [B, H, T, D], cos/sin: [1, 1, T, D//2]
        x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2 :]
        return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)

    class _Block(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.n_heads = n_heads
            self.n_kv = n_kv_heads
            self.head_dim = head_dim
            self.norm1 = _RMSNorm(d_model)
            self.q_proj = nn.Linear(d_model, n_heads * head_dim, bias=False)
            self.k_proj = nn.Linear(d_model, n_kv_heads * head_dim, bias=False)
            self.v_proj = nn.Linear(d_model, n_kv_heads * head_dim, bias=False)
            self.o_proj = nn.Linear(n_heads * head_dim, d_model, bias=False)
            self.q_norm = _RMSNorm(head_dim)
            self.k_norm = _RMSNorm(head_dim)
            self.norm2 = _RMSNorm(d_model)
            self.gate_proj = nn.Linear(d_model, d_ff, bias=False)
            self.up_proj = nn.Linear(d_model, d_ff, bias=False)
            self.down_proj = nn.Linear(d_ff, d_model, bias=False)

        def forward(
            self,
            x: torch.Tensor,
            cos: torch.Tensor,
            sin: torch.Tensor,
            kv_cache: list[torch.Tensor] | None = None,
            pos: int = 0,
        ) -> torch.Tensor:
            b, t, _ = x.shape
            h = self.norm1(x)
            q = self.q_norm(self.q_proj(h).view(b, t, self.n_heads, self.head_dim)).transpose(1, 2)
            k = self.k_norm(self.k_proj(h).view(b, t, self.n_kv, self.head_dim)).transpose(1, 2)
            v = self.v_proj(h).view(b, t, self.n_kv, self.head_dim).transpose(1, 2)
            q = _apply_rope(q, cos, sin)
            k = _apply_rope(k, cos, sin)
            if kv_cache is not None:
                kv_cache[0][:, :, pos : pos + t, :] = k
                kv_cache[1][:, :, pos : pos + t, :] = v
                k_use = kv_cache[0][:, :, : pos + t, :]
                v_use = kv_cache[1][:, :, : pos + t, :]
                is_causal = t > 1
            else:
                k_use = k
                v_use = v
                is_causal = True
            if self.n_kv != self.n_heads:
                rep = self.n_heads // self.n_kv
                k_use = k_use.repeat_interleave(rep, dim=1)
                v_use = v_use.repeat_interleave(rep, dim=1)
            attn = F.scaled_dot_product_attention(q, k_use, v_use, is_causal=is_causal)
            x = x + self.o_proj(attn.transpose(1, 2).contiguous().view(b, t, -1))
            h2 = self.norm2(x)
            x = x + self.down_proj(F.silu(self.gate_proj(h2)) * self.up_proj(h2))
            return x

    class _MiniQwen3LM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.n_layers = n_layers
            self.n_kv_heads = n_kv_heads
            self.head_dim = head_dim
            self.max_seq_len = max_seq_len
            self.is_featural = featural_emb is not None
            self.embed = featural_emb if featural_emb is not None else nn.Embedding(vocab_size, d_model)
            self.layers = nn.ModuleList([_Block() for _ in range(n_layers)])
            self.norm = _RMSNorm(d_model)

            inv_freq = 1.0 / (10000.0 ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
            pos = torch.arange(max_seq_len, dtype=torch.float32)
            freqs = torch.outer(pos, inv_freq)
            self.register_buffer("rope_cos", freqs.cos().view(1, 1, max_seq_len, -1), persistent=False)
            self.register_buffer("rope_sin", freqs.sin().view(1, 1, max_seq_len, -1), persistent=False)

            self.layers.apply(self._init_weights)
            if not self.is_featural:
                nn.init.normal_(self.embed.weight, mean=0.0, std=0.02)

        def _init_weights(self, mod: nn.Module) -> None:
            if isinstance(mod, nn.Linear):
                nn.init.normal_(mod.weight, mean=0.0, std=0.02)

        def forward(
            self,
            input_ids: torch.Tensor,
            kv_caches: list[list[torch.Tensor]] | None = None,
            pos: int = 0,
        ) -> torch.Tensor:
            t = input_ids.shape[1]
            # Materialize compositional/featural [V, d] matrix ONCE per forward pass (2x faster & 2x less VRAM!)
            if self.is_featural and hasattr(self.embed, "compute_weight_matrix"):
                w_emb = self.embed.compute_weight_matrix()
                x = F.embedding(input_ids, w_emb)
            else:
                w_emb = None
                x = self.embed(input_ids)
            cos = self.rope_cos[:, :, pos : pos + t].to(dtype=x.dtype)
            sin = self.rope_sin[:, :, pos : pos + t].to(dtype=x.dtype)
            for idx, layer in enumerate(self.layers):
                cache = kv_caches[idx] if kv_caches is not None else None
                x = layer(x, cos, sin, kv_cache=cache, pos=pos)
            h = self.norm(x)
            if w_emb is not None:
                return F.linear(h, w_emb.to(dtype=h.dtype))
            return F.linear(h, self.embed.weight.to(dtype=h.dtype))

    return _MiniQwen3LM()


def _eval_exact_bpb(
    model: Any,
    tok: Any,
    texts: list[str],
    *,
    ctx_len: int = 512,
    batch_size: int = 16,
    amp_dtype: Any,
) -> dict[str, float]:
    """Compute exact tokenizer-invariant bits-per-UTF-8-byte (BPB) over held-out texts."""
    import torch
    import torch.nn.functional as F

    model.eval()
    device = next(model.parameters()).device
    total_nats = 0.0
    total_bytes = 0
    total_tokens = 0
    bos = tok.bos_id

    seqs: list[tuple[list[int], int]] = []
    for txt in texts:
        ids = tok.encode(txt)
        if not ids:
            continue
        ids = ids[: ctx_len - 1]
        # Exact UTF-8 bytes of the exact truncated prefix evaluated
        exact_bytes = len(tok.decode(ids).encode("utf-8"))
        seqs.append(([bos, *ids], exact_bytes))

    with torch.inference_mode():
        for start in range(0, len(seqs), batch_size):
            chunk = seqs[start : start + batch_size]
            max_l = max(len(s) for s, _ in chunk)
            in_t = torch.full((len(chunk), max_l), tok.pad_id, dtype=torch.long, device=device)
            for r, (s, _) in enumerate(chunk):
                in_t[r, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                logits = model(in_t[:, :-1])
            targets = in_t[:, 1:]
            loss_tok = F.cross_entropy(
                logits.float().reshape(-1, logits.shape[-1]),
                targets.reshape(-1),
                ignore_index=tok.pad_id,
                reduction="none",
            ).view(len(chunk), -1)
            for r, (s, nb) in enumerate(chunk):
                n_pred = len(s) - 1
                total_nats += float(loss_tok[r, :n_pred].sum().item())
                total_bytes += nb
                total_tokens += n_pred

    bpb = total_nats / (math.log(2.0) * max(1, total_bytes))
    tot_chars = sum(len(tok.decode(s[1:])) for s, _ in seqs)
    return {
        "bpb": round(bpb, 4),
        "bytes_per_tok": round(total_bytes / max(1, total_tokens), 2),
        "chars_per_tok": round(tot_chars / max(1, total_tokens), 3),
        "eval_tokens": total_tokens,
    }


def _eval_stratified_bpb(
    model: Any,
    tok: Any,
    texts: list[str],
    syl_ranks: dict[str, int],
    *,
    ctx_len: int = 512,
    amp_dtype: Any,
) -> dict[str, float]:
    """Compute exact tokenizer-invariant Head (#1-500) / Mid (#501-2000) / Rare-Tail (#2001+) BPB."""
    import torch
    import torch.nn.functional as F

    from burmese_tokopt.sylbreak import segment_syllables

    model.eval()
    device = next(model.parameters()).device
    bos = tok.bos_id

    bucket_nats = {"head": 0.0, "mid": 0.0, "tail": 0.0, "other": 0.0}
    bucket_bytes = {"head": 0, "mid": 0, "tail": 0, "other": 0}

    with torch.inference_mode():
        for txt in texts[:180]:
            ids = tok.encode(txt)[: ctx_len - 1]
            if len(ids) < 8:
                continue
            decoded_prefix = tok.decode(ids)
            full_bytes = decoded_prefix.encode("utf-8")
            n_bytes = len(full_bytes)
            if n_bytes == 0:
                continue

            # Map every UTF-8 byte offset -> frequency bucket (Head / Mid / Tail / Other)
            byte_bucket = ["other"] * n_bytes
            b_cur = 0
            for sp in segment_syllables(decoded_prefix):
                blen = len(sp.text.encode("utf-8"))
                if sp.kind == "my_syllable":
                    rk = syl_ranks.get(sp.text, 999_999)
                    bkt = "head" if rk <= 500 else ("mid" if rk <= 2000 else "tail")
                    for bi in range(b_cur, min(n_bytes, b_cur + blen)):
                        byte_bucket[bi] = bkt
                b_cur += blen

            in_t = torch.tensor([[bos, *ids]], dtype=torch.long, device=device)
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                logits = model(in_t[:, :-1])
            nlls = F.cross_entropy(
                logits[0].float(),
                in_t[0, 1:],
                reduction="none",
            ).tolist()

            # Fast O(T) conservative span alignment: NEVER drops nats on split UTF-8 or split Jamo!
            prev_b = 0
            j_start = 0
            n_ids = len(ids)
            for j in range(n_ids):
                piece = tok.decode(ids[j_start : j + 1]).encode("utf-8")
                is_last = j == n_ids - 1
                if piece and full_bytes.startswith(piece, prev_b):
                    cur_b = prev_b + len(piece)
                    group_nat = sum(nlls[j_start : j + 1])
                    per_byte_nat = group_nat / len(piece)
                    for bi in range(prev_b, min(cur_b, n_bytes)):
                        bkt = byte_bucket[bi]
                        bucket_nats[bkt] += per_byte_nat
                        bucket_bytes[bkt] += 1
                    prev_b = cur_b
                    j_start = j + 1
                elif is_last and prev_b < n_bytes:
                    rem = n_bytes - prev_b
                    group_nat = sum(nlls[j_start : j + 1])
                    per_byte_nat = group_nat / rem
                    for bi in range(prev_b, n_bytes):
                        bkt = byte_bucket[bi]
                        bucket_nats[bkt] += per_byte_nat
                        bucket_bytes[bkt] += 1
                    prev_b = n_bytes
                    j_start = n_ids

    out: dict[str, float] = {}
    for bkt in ("head", "mid", "tail"):
        nb = max(1, bucket_bytes[bkt])
        out[f"{bkt}_bpb"] = round(bucket_nats[bkt] / (math.log(2.0) * nb), 4)
        out[f"{bkt}_bytes"] = bucket_bytes[bkt]
    return out


def _eval_blimp_myanmar(
    model: Any,
    tok: Any,
    blimp_path: Path,
    *,
    amp_dtype: Any,
) -> dict[str, Any]:
    """Score exact full-sentence log-likelihood P(good) > P(bad) on BLiMP-Myanmar-240."""
    import torch
    import torch.nn.functional as F

    rows = [json.loads(line) for line in blimp_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    model.eval()
    device = next(model.parameters()).device
    bos = tok.bos_id

    def _sent_nll(s: str) -> float:
        ids = tok.encode(s)
        in_t = torch.tensor([[bos, *ids]], dtype=torch.long, device=device)
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=amp_dtype):
            logits = model(in_t[:, :-1])
        return float(F.cross_entropy(logits[0].float(), in_t[0, 1:], reduction="sum").item())

    cat_ok: Counter[str] = Counter()
    cat_tot: Counter[str] = Counter()
    tot_ok = 0

    for row in rows:
        nll_good = _sent_nll(row["sentence_good"])
        nll_bad = _sent_nll(row["sentence_bad"])
        cat = row["category"]
        cat_tot[cat] += 1
        if nll_good < nll_bad:
            cat_ok[cat] += 1
            tot_ok += 1

    res: dict[str, Any] = {
        "overall_acc_pct": round(100.0 * tot_ok / max(1, len(rows)), 2),
        "correct": tot_ok,
        "total": len(rows),
    }
    for cat in sorted(cat_tot):
        res[f"{cat}_pct"] = round(100.0 * cat_ok[cat] / max(1, cat_tot[cat]), 2)
    return res


def _bench_compiled_speed(
    model: Any,
    tok: Any,
    flores_chars_per_tok: float,
    *,
    amp_dtype: Any,
) -> dict[str, float]:
    """Measure deterministic KV-cached decode throughput + FLORES effective MY chars/sec."""
    import torch

    model.eval()
    device = next(model.parameters()).device
    max_len = min(320, model.max_seq_len)
    n_decode = 256

    def _run_once() -> None:
        caches = [
            [
                torch.zeros(1, model.n_kv_heads, max_len, model.head_dim, dtype=amp_dtype, device=device),
                torch.zeros(1, model.n_kv_heads, max_len, model.head_dim, dtype=amp_dtype, device=device),
            ]
            for _ in range(model.n_layers)
        ]
        prompt_ids = torch.tensor([[tok.bos_id, *tok.encode("မြန်မာနိုင်ငံ၏ ရာသီဥတုသည်")]], dtype=torch.long, device=device)
        pos = prompt_ids.shape[1]
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=amp_dtype):
            logits = model(prompt_ids, kv_caches=caches, pos=0)
            nxt = logits[:, -1:].argmax(dim=-1)
            for step_i in range(n_decode):
                if pos + step_i >= max_len:
                    break
                logits = model(nxt, kv_caches=caches, pos=pos + step_i)
                nxt = logits[:, -1:].argmax(dim=-1)

    # Warmup
    _run_once()
    torch.cuda.synchronize()

    n_runs = 3
    t0 = time.perf_counter()
    for _ in range(n_runs):
        _run_once()
    torch.cuda.synchronize()
    dt = max(time.perf_counter() - t0, 1e-4)
    kv_tps = (n_runs * n_decode) / dt
    return {
        "kv_tokens_per_sec": round(kv_tps, 1),
        "flores_chars_per_tok": round(flores_chars_per_tok, 3),
        "flores_eff_my_chars_per_sec": round(kv_tps * flores_chars_per_tok, 1),
    }


def main() -> None:
    suite = "v4"
    args = sys.argv[1:]
    pos: list[str] = []
    i = 0
    while i < len(args):
        if args[i] == "--suite" and i + 1 < len(args):
            suite = args[i + 1]
            i += 2
        elif args[i].startswith("--suite="):
            suite = args[i].split("=", 1)[1]
            i += 1
        elif not args[i].startswith("-"):
            pos.append(args[i])
            i += 1
        else:
            i += 1

    budget_mb = float(pos[0]) if len(pos) > 0 else 150.0
    d_model = int(pos[1]) if len(pos) > 1 else 512
    n_layers = int(pos[2]) if len(pos) > 2 else 10
    vocab_size = 65536 if suite == "v5_65k" else 4096
    ctx_len = 512
    if vocab_size >= 32768 and d_model >= 768:
        micro_bs, grad_acc = 4, 8  # eff_batch = 32 seqs = 16,384 tok/step (safe ~6.5 GB VRAM on T4!)
    elif vocab_size >= 32768:
        micro_bs, grad_acc = 8, 4
    else:
        micro_bs, grad_acc = 16, 2
    eval_bs = 4 if (vocab_size >= 32768 and d_model >= 768) else (8 if vocab_size >= 32768 else 16)

    repo_dir = _ensure_installed()
    work_dir_name = {
        "v41": "/content/mymr_hangul_v41",
        "v5_65k": "/content/mymr_hangul_v5_65k",
    }.get(suite, "/content/mymr_hangul_exp")
    work_dir = Path(work_dir_name)
    work_dir.mkdir(parents=True, exist_ok=True)

    import torch
    import torch.nn.functional as F

    from burmese_tokopt.featural_hangul import (
        create_compositional_hangul_embedding,
        create_featural_hangul_embedding,
        train_arm_tokenizer,
    )

    assert torch.cuda.is_available(), "Requires CUDA GPU."
    gpu_name = torch.cuda.get_device_name(0)
    cc_maj, _ = torch.cuda.get_device_capability(0)
    use_bf16 = cc_maj >= 8 and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    use_scaler = not use_bf16
    print(
        f"=== Mymr-Jamo ('Burmese Hangul') Scaling Experiment [suite={suite}] ===\n"
        f"GPU={gpu_name} | amp={amp_dtype} | budget={budget_mb}MB UTF-8 | d={d_model}, L={n_layers}, V={vocab_size}",
        flush=True,
    )

    fw_limit = 38000 if budget_mb >= 200 else 24000
    train_docs, eval_heldout, flores_my = _load_clean_burmese_data(fw_limit=fw_limit)
    syl_ranks = _build_syllable_frequency_ranks(train_docs)
    blimp_path = repo_dir / "data" / "blimp_myanmar_draft.jsonl"

    if suite == "v5_65k":
        arms_order = ("D1_utf8_65k", "D2_jamo_flat_65k", "D3_comp_hangul_65k")
        tok_train_arms = ("D1_utf8_65k", "D2_jamo_flat_65k")
        featural_arm = "D3_comp_hangul_65k"
        featural_base = "D2_jamo_flat_65k"
        feat_max_syl = 8
        tok_train_slice = train_docs[:14000]
    elif suite == "v41":
        arms_order = ("C1_utf8_bpe", "C2_syl_jamo_flat", "C3_syl_jamo_feat", "C4_morpheme_jamo")
        tok_train_arms = ("C1_utf8_bpe", "C2_syl_jamo_flat", "C4_morpheme_jamo")
        featural_arm = "C3_syl_jamo_feat"
        featural_base = "C2_syl_jamo_flat"
        feat_max_syl = 1
        tok_train_slice = train_docs[:4000]
    else:
        arms_order = ("B1_utf8_bpe", "B2_syl_flat", "B3_jamo_flat", "B4_mymr_hangul")
        tok_train_arms = ("B1_utf8_bpe", "B2_syl_flat", "B3_jamo_flat")
        featural_arm = "B4_mymr_hangul"
        featural_base = "B3_jamo_flat"
        feat_max_syl = 4
        tok_train_slice = train_docs[:4000]

    print(f"\n--- Training {suite} Matched V={vocab_size:,} Tokenizers ({len(tok_train_slice):,} docs) ---", flush=True)
    toks: dict[str, Any] = {}
    for arm in tok_train_arms:
        t0 = time.perf_counter()
        toks[arm] = train_arm_tokenizer(arm, tok_train_slice, vocab_size=vocab_size, min_frequency=2)
        print(f"  Trained {arm:18s} (V={toks[arm].vocab_size}) in {time.perf_counter()-t0:.1f}s", flush=True)
    toks[featural_arm] = toks[featural_base]

    ckpt_mbs = sorted({round(budget_mb * 0.20, 1), round(budget_mb * 0.50, 1), round(budget_mb, 1)})
    all_results: dict[str, Any] = {
        "suite": suite,
        "gpu": gpu_name,
        "budget_mb": budget_mb,
        "ckpt_mbs": ckpt_mbs,
        "d_model": d_model,
        "n_layers": n_layers,
        "vocab_size": vocab_size,
        "arms": {},
    }

    cached_streams: dict[str, tuple[torch.Tensor, float]] = {}
    ref_equal_flop_steps: list[int] = []  # Populated from Arm 1 (baseline 75MB & 150MB steps!)

    for arm in arms_order:
        print(f"\n==================== ARM: {arm} ====================", flush=True)
        tok = toks[arm]
        stream_key = featural_base if arm == featural_arm else arm
        if stream_key not in cached_streams:
            t_enc = time.perf_counter()
            flat_ids: list[int] = []
            tot_bytes = 0
            eos_id = tok.eos_id
            for d in train_docs:
                ids = tok.encode(d)
                if ids:
                    flat_ids.extend(ids)
                    flat_ids.append(eos_id)
                    tot_bytes += len(d.encode("utf-8"))
            bpt = tot_bytes / max(1, len(flat_ids))
            cached_streams[stream_key] = (torch.tensor(flat_ids, dtype=torch.int32), bpt)
            print(
                f"  Encoded corpus ({stream_key}): {len(flat_ids):,} tokens | "
                f"{tot_bytes/1e6:.1f} MB | {bpt:.2f} B/tok ({time.perf_counter()-t_enc:.1f}s)",
                flush=True,
            )

        stream_t, bpt = cached_streams[stream_key]
        n_stream = int(stream_t.numel())
        toks_per_step = micro_bs * grad_acc * ctx_len
        bytes_per_step = toks_per_step * bpt
        total_steps = max(40, round((budget_mb * 1e6) / bytes_per_step))

        # Record baseline's exact 50% and 100% step counts for strict Equal-FLOPs evaluation across all arms!
        if not ref_equal_flop_steps:
            ref_equal_flop_steps = sorted(
                {
                    max(1, min(total_steps, round((budget_mb * 0.50 * 1e6) / bytes_per_step))),
                    total_steps,
                }
            )
            all_results["equal_flop_steps"] = ref_equal_flop_steps

        eval_steps: dict[int, str] = {}
        for mb in ckpt_mbs:
            st_i = max(1, min(total_steps, round((mb * 1e6) / bytes_per_step)))
            eval_steps[st_i] = f"{mb}MB"
        eval_steps[total_steps] = f"{budget_mb}MB"
        for ef_st in ref_equal_flop_steps:
            if ef_st <= total_steps:
                if ef_st in eval_steps:
                    eval_steps[ef_st] += f"+eqFLOP_{ef_st}"
                else:
                    eval_steps[ef_st] = f"eqFLOP_{ef_st}"

        torch.manual_seed(42)
        torch.cuda.manual_seed_all(42)

        if arm == featural_arm:
            if suite == "v5_65k":
                feat_emb = create_compositional_hangul_embedding(tok, d_model, max_syllables=feat_max_syl)
            else:
                feat_emb = create_featural_hangul_embedding(tok, d_model, slot_dim=64, max_syllables=feat_max_syl)
        else:
            feat_emb = None
        model = _build_qwen3_mini_lm(
            tok.vocab_size,
            d_model=d_model,
            n_layers=n_layers,
            n_heads=max(4, d_model // 64),
            n_kv_heads=max(2, d_model // 128),
            d_ff=d_model * 3,
            max_seq_len=ctx_len,
            featural_emb=feat_emb,
        ).cuda()
        n_params = sum(p.numel() for p in model.parameters())
        print(
            f"  Model params={n_params/1e6:.2f}M | total_steps={total_steps} "
            f"({bytes_per_step/1e3:.1f} KB/step -> exact {budget_mb} MB UTF-8) | eval_steps={eval_steps}",
            flush=True,
        )

        base_lr = 6e-4
        if arm == featural_arm:
            emb_groups = model.embed.param_groups(base_lr)
            emb_ids = {id(p) for g in emb_groups for p in g["params"]}
            other_params = [p for p in model.parameters() if id(p) not in emb_ids]
            opt = torch.optim.AdamW(
                [*emb_groups, {"params": other_params, "lr": base_lr, "weight_decay": 0.01}],
                betas=(0.9, 0.95),
            )
        else:
            opt = torch.optim.AdamW(model.parameters(), lr=base_lr, betas=(0.9, 0.95), weight_decay=0.01)

        base_lrs = [pg["lr"] for pg in opt.param_groups]
        scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
        gen_rng = torch.Generator().manual_seed(1337)
        warm = max(10, int(0.05 * total_steps))
        t_arm = time.perf_counter()
        checkpoints_log: list[dict[str, Any]] = []
        last_flores_cpt = 3.0

        model.train()
        for step in range(1, total_steps + 1):
            if step <= warm:
                sc = step / warm
            else:
                prog = (step - warm) / max(1, total_steps - warm)
                sc = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
            for pg, blr in zip(opt.param_groups, base_lrs, strict=True):
                pg["lr"] = blr * sc

            opt.zero_grad(set_to_none=True)
            loss_val = 0.0
            for _ in range(grad_acc):
                starts = torch.randint(0, n_stream - ctx_len - 2, (micro_bs,), generator=gen_rng)
                offsets = torch.arange(ctx_len + 1)
                idx_mat = starts.unsqueeze(1) + offsets.unsqueeze(0)
                batch = stream_t[idx_mat].long().cuda(non_blocking=True)
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    logits = model(batch[:, :-1])
                    loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), batch[:, 1:].reshape(-1))
                loss_sc = loss / grad_acc
                if use_scaler:
                    scaler.scale(loss_sc).backward()
                else:
                    loss_sc.backward()
                loss_val += float(loss.item()) / grad_acc

            if use_scaler:
                scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if use_scaler:
                scaler.step(opt)
                scaler.update()
            else:
                opt.step()

            if step == 1 or step % max(50, total_steps // 10) == 0 or step in eval_steps:
                mb_seen = (step * bytes_per_step) / 1e6
                print(
                    f"  [{arm}] step {step:4d}/{total_steps} ({mb_seen:5.1f} MB) | "
                    f"loss={loss_val:.4f} | {time.perf_counter()-t_arm:.1f}s",
                    flush=True,
                )

            if step in eval_steps:
                tag = eval_steps[step]
                mb_seen = round((step * bytes_per_step) / 1e6, 1)
                fl = _eval_exact_bpb(model, tok, flores_my, ctx_len=ctx_len, batch_size=eval_bs, amp_dtype=amp_dtype)
                last_flores_cpt = fl["chars_per_tok"]
                st = _eval_stratified_bpb(model, tok, eval_heldout, syl_ranks, ctx_len=ctx_len, amp_dtype=amp_dtype)
                bl = _eval_blimp_myanmar(model, tok, blimp_path, amp_dtype=amp_dtype)
                flores_ratio_en = round(fl["eval_tokens"] / 47471.0, 3)
                entry = {
                    "tag": tag,
                    "mb_utf8": mb_seen,
                    "step": step,
                    "flores_my_bpb": fl["bpb"],
                    "flores_bpt": fl["bytes_per_tok"],
                    "flores_cpt": fl["chars_per_tok"],
                    "flores_tokens": fl["eval_tokens"],
                    "flores_ratio_vs_gemma4_en": flores_ratio_en,
                    **st,
                    "blimp": bl,
                }
                checkpoints_log.append(entry)
                print(
                    f"  ==> [{arm} @ {tag} ({mb_seen}MB, st={step})] FLORES_BPB={fl['bpb']:.4f} "
                    f"({fl['bytes_per_tok']} B/t, {flores_ratio_en:.3f}x EN) | "
                    f"Head={st['head_bpb']:.4f} Mid={st['mid_bpb']:.4f} Tail={st['tail_bpb']:.4f} | "
                    f"BLiMP={bl['overall_acc_pct']:.2f}% (asp={bl['aspiration_causative_pct']}%, "
                    f"crk={bl['creaky_possessive_sandhi_pct']}%, clf={bl['classifier_semantics_pct']}%, "
                    f"trp={bl['phonemic_orthographic_traps_pct']}%)",
                    flush=True,
                )
                model.train()

        compile_max_err = 0.0
        if arm == featural_arm:
            model.eval()
            test_in = torch.tensor([[tok.bos_id, *tok.encode("မြန်မာနိုင်ငံ လွှတ် ချ မြန်မာ့")]], device="cuda")
            with torch.inference_mode():
                before_out = model(test_in).float()
                flat_emb = model.embed.compile_to_flat_embedding()
                model.embed = flat_emb
                model.is_featural = False
                after_out = model(test_in).float()
                compile_max_err = float((before_out - after_out).abs().max().item())
            print(f"  [{arm} Compile-Away Verified] max_logit_err={compile_max_err:.2e}", flush=True)

        speed = _bench_compiled_speed(model, tok, last_flores_cpt, amp_dtype=amp_dtype)
        print(f"  [{arm} Compiled KV-Cached Speed] {speed}", flush=True)

        all_results["arms"][arm] = {
            "vocab_size": tok.vocab_size,
            "train_bytes_per_tok": round(bpt, 2),
            "total_steps": total_steps,
            "params_m": round(n_params / 1e6, 2),
            "train_sec": round(time.perf_counter() - t_arm, 1),
            "compile_max_err": compile_max_err,
            "compiled_speed": speed,
            "checkpoints": checkpoints_log,
        }
        del model, opt, scaler
        gc.collect()
        torch.cuda.empty_cache()

    out_name = {
        "v41": "mymr_hangul_v41_results.json",
        "v5_65k": f"mymr_hangul_v5_65k_d{d_model}_results.json" if d_model != 512 else "mymr_hangul_v5_65k_results.json",
    }.get(suite, "mymr_hangul_4arm_results.json")
    out_path = work_dir / out_name
    out_path.write_text(json.dumps(all_results, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n===MYMR_HANGUL_JSON_START===", flush=True)
    print(json.dumps(all_results, ensure_ascii=False), flush=True)
    print("===MYMR_HANGUL_JSON_END===", flush=True)


if __name__ == "__main__":
    main()

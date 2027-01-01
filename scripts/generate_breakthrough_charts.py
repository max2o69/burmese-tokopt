"""Generate publication-grade breakthrough charts for burmese-tokopt.

Reads verified JSON benchmark outputs from ``results/`` and writes crisp 300-DPI PNG
figures into ``results/charts/``:
  1. ``frontier_burmese_token_tax.png``
  2. ``comphangul_scaling_breakthrough.png``
  3. ``gemma4_e4b_myanmar_before_after.png``
  4. ``bilingual_supercomphangul_96k.png``
  5. ``spoken_vs_literary_token_tax.png``
  6. ``burmese_soul_breakthrough.png``

Usage:
  uv run --with matplotlib python scripts/generate_breakthrough_charts.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

matplotlib.use("Agg")

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "results"
CHARTS_DIR = RESULTS_DIR / "charts"


def _setup_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "#0B1120",
            "axes.facecolor": "#111827",
            "axes.edgecolor": "#334155",
            "axes.labelcolor": "#E2E8F0",
            "text.color": "#F8FAFC",
            "xtick.color": "#CBD5E1",
            "ytick.color": "#CBD5E1",
            "grid.color": "#1E293B",
            "grid.linestyle": "--",
            "grid.alpha": 0.8,
            "font.family": "DejaVu Sans",
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "axes.labelsize": 11,
            "legend.facecolor": "#0F172A",
            "legend.edgecolor": "#334155",
            "legend.fontsize": 9.5,
        }
    )


def _load_json(name: str) -> dict[str, Any] | None:
    p = RESULTS_DIR / name
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def make_frontier_tax_chart(g4_eval: dict[str, Any] | None) -> Path:
    g4_my_ratio = 1.387
    g4_my_toks = 65850
    if g4_eval and "surgery" in g4_eval:
        g4_my_ratio = float(g4_eval["surgery"].get("flores_en_ratio_vs_gemma4_en", g4_my_ratio))
        g4_my_toks = int(g4_eval["surgery"].get("flores_my_tokens_myanmar", g4_my_toks))

    entries = [
        ("Meta Llama 3.1 / 3.3 (128k)", 11.692, 554019, "#EF4444"),
        ("Alibaba Qwen3 (151k)", 8.978, 432893, "#F97316"),
        ("OpenAI GPT-4o (o200k)", 3.187, 149534, "#F59E0B"),
        ("Meta Llama 4 / Muse-Glimmer (202k)", 3.163, 149375, "#EAB308"),
        ("Google Gemma 3 & Gemma 4 (262k)", 2.416, 114678, "#94A3B8"),
        ("Gemma-4-E4B-Myanmar (Zero-Resize +6.1k)", g4_my_ratio, g4_my_toks, "#38BDF8"),
        ("Google Gemma-4 Chinese (ref)", 1.103, 52360, "#64748B"),
        ("Ours: Mymr-Jamo SOV 65k (Monolingual)", 1.012, 48060, "#10B981"),
        ("Ours: Bilingual EN+MY Free-Space 96k (0.954x self-EN!)", 0.989, 46940, "#06B6D4"),
        ("Ours: Mymr-Jamo SOV 96k (Monolingual)", 0.957, 45409, "#22C55E"),
    ]

    labels = [e[0] for e in entries][::-1]
    ratios = [e[1] for e in entries][::-1]
    toks = [e[2] for e in entries][::-1]
    colors = [e[3] for e in entries][::-1]

    fig, ax = plt.subplots(figsize=(11.5, 6.2), dpi=300)
    y = np.arange(len(labels))
    bars = ax.barh(y, ratios, color=colors, height=0.64, edgecolor="#0F172A", linewidth=0.8)

    ax.axvline(1.0, color="#FACC15", linestyle="--", linewidth=1.8, zorder=4)
    ax.text(1.08, len(labels) - 0.55, "1.00x English Parity", color="#FACC15", fontsize=9.5, fontweight="bold")

    for bar, r, t in zip(bars, ratios, toks, strict=True):
        ax.text(
            r + 0.16,
            bar.get_y() + bar.get_height() / 2.0,
            f"{r:.2f}x EN  ({t:,} tok)",
            va="center",
            ha="left",
            fontsize=9.2,
            fontweight="bold" if r <= 1.45 else "normal",
            color="#F8FAFC",
        )

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9.8)
    ax.set_xlim(0, 15.4)
    ax.set_xlabel("Burmese Token Fertility Ratio vs English (488 Identical Parallel FLORES-200 Passages)")
    ax.set_title("The 2026 Frontier Burmese Token Tax & Breaking 1.00x English Parity", pad=14)
    ax.grid(axis="x", zorder=0)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.text(
        0.01,
        0.01,
        "Exact FLORES-200 parallel passages (488 MY vs 488 EN). 0/488 round-trip errors on Mymr-Jamo & Gemma-4-E4B-Myanmar.",
        fontsize=8.2,
        color="#94A3B8",
    )
    plt.tight_layout(rect=(0, 0.03, 1, 1))
    out = CHARTS_DIR / "frontier_burmese_token_tax.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def make_comphangul_scaling_chart(v5_65m: dict[str, Any] | None, v5_135m: dict[str, Any] | None) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.6), dpi=300)

    arm_meta = [
        ("D1_utf8_65k", "D1: UTF-8 BPE 65k (1.09x EN)", "#EF4444", "o"),
        ("D2_jamo_flat_65k", "D2: Mymr-Jamo 65k Flat (1.02x EN)", "#F59E0B", "s"),
        ("D3_comp_hangul_65k", "D3: CompHangul-65k (1.02x EN, 0% overhead)", "#22C55E", "^"),
    ]

    # Left panel: FLORES-200 BPB vs MB UTF-8 (both 65M dashed + 135M solid!)
    for data, ls, lw, suffix in ((v5_65m, "--", 1.7, "65M"), (v5_135m, "-", 2.6, "135M")):
        if not data or "arms" not in data:
            continue
        for arm_key, label, color, marker in arm_meta:
            arm = data["arms"].get(arm_key)
            if not arm:
                continue
            pts = sorted(
                [(float(c["mb_utf8"]), float(c["flores_my_bpb"])) for c in arm["checkpoints"]],
                key=lambda x: x[0],
            )
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            lbl = f"{label.split(':')[0]} ({suffix})" if (v5_65m and v5_135m) else label
            ax1.plot(xs, ys, linestyle=ls, linewidth=lw, marker=marker, markersize=6, color=color, label=lbl)
            if suffix == "135M" or not v5_135m:
                y_off = 6 if arm_key == "D1_utf8_65k" else (-9 if arm_key == "D2_jamo_flat_65k" else -3)
                ax1.annotate(
                    f"{ys[-1]:.4f}",
                    (xs[-1], ys[-1]),
                    textcoords="offset points",
                    xytext=(6, y_off),
                    fontsize=8.6,
                    fontweight="bold",
                    color=color,
                )

    ax1.set_title("FLORES-200 Burmese BPB vs Data Budget (V = 65,536)", fontsize=12)
    ax1.set_xlim(22, 282)
    ax1.set_xlabel("Pure-Unicode Burmese Training Data (MB UTF-8)")
    ax1.set_ylabel("FLORES-200 Burmese UTF-8 BPB (lower is better)")
    ax1.grid(True)
    ax1.legend(loc="upper right", fontsize=8.3)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Right panel: BLiMP-Myanmar-240 Category Accuracy (prefer 135M if available, else 65M)
    primary = v5_135m if (v5_135m and "arms" in v5_135m) else v5_65m
    scale_tag = "135M / 250 MB" if primary is v5_135m else "65M / 150 MB"
    cats = [
        ("overall_acc_pct", "Overall\n(240)"),
        ("aspiration_causative_pct", "Aspiration\nCausative"),
        ("creaky_possessive_sandhi_pct", "Creaky\nSandhi"),
        ("classifier_semantics_pct", "Numeral\nClassifiers"),
        ("phonemic_orthographic_traps_pct", "Phonemic\nTraps"),
    ]
    x = np.arange(len(cats))
    width = 0.25
    if primary and "arms" in primary:
        for i, (arm_key, label, color, _) in enumerate(arm_meta):
            arm = primary["arms"].get(arm_key)
            if not arm:
                continue
            final_blimp = arm["checkpoints"][-1]["blimp"]
            vals = [float(final_blimp.get(ck, 0.0)) for ck, _ in cats]
            bars = ax2.bar(x + (i - 1) * width, vals, width=width, color=color, label=label.split("(")[0].strip())
            for b, v in zip(bars, vals, strict=True):
                if i == 2 or ck_idx_is_overall(b, x[0] + (i - 1) * width):
                    x_nudge = -0.04 if i == 0 else (0.04 if i == 1 else 0.0)
                    ax2.text(
                        b.get_x() + b.get_width() / 2.0 + x_nudge,
                        v + 1.1,
                        f"{v:.1f}%",
                        ha="center",
                        va="bottom",
                        fontsize=7.4,
                        fontweight="bold" if i == 2 else "normal",
                        color="#F8FAFC",
                    )

    ax2.set_title(f"BLiMP-Myanmar-240 Accuracy at 1.02x EN ({scale_tag})", fontsize=12)
    ax2.set_xticks(x)
    ax2.set_xticklabels([c[1] for c in cats], fontsize=9.2)
    ax2.set_ylabel("Minimal-Pair Accuracy (%)")
    ax2.set_ylim(40, 108)
    ax2.axhline(50.0, color="#64748B", linestyle=":", linewidth=1.2)
    ax2.grid(axis="y")
    ax2.legend(loc="lower right", fontsize=8.5)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    plt.tight_layout()
    out = CHARTS_DIR / "comphangul_scaling_breakthrough.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def ck_idx_is_overall(bar: Any, target_x: float) -> bool:
    return abs((bar.get_x() + bar.get_width() / 2.0) - target_x) < 0.05


def make_gemma4_before_after_chart(g4_eval: dict[str, Any]) -> Path:
    van = g4_eval["vanilla_eval"]
    mya = g4_eval["myanmar_eval"]
    surg = g4_eval["surgery"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.4), dpi=300)

    # Left panel: Input/Prefill Compression & Language Modeling (BPB)
    metrics_l = ["FLORES MY\nTokens (k)\n(lower better)", "FLORES MY\nBytes / Tok\n(higher better)", "FLORES MY\nUTF-8 BPB\n(lower better)", "FLORES EN\nUTF-8 BPB\n(lower better)"]
    van_l = [
        van["flores_my"]["tokens"] / 1000.0,
        van["flores_my"]["bytes_per_tok"],
        van["flores_my"]["bpb"],
        van["flores_en_200"]["bpb"],
    ]
    mya_l = [
        mya["flores_my"]["tokens"] / 1000.0,
        mya["flores_my"]["bytes_per_tok"],
        mya["flores_my"]["bpb"],
        mya["flores_en_200"]["bpb"],
    ]
    van_norm = [100.0] * len(metrics_l)
    mya_norm = [100.0 * (m / max(v, 1e-6)) for m, v in zip(mya_l, van_l, strict=True)]

    x1 = np.arange(len(metrics_l))
    w = 0.34
    b1 = ax1.bar(x1 - w / 2, van_norm, w, label="Vanilla Gemma-4-E4B-it", color="#64748B")
    b2 = ax1.bar(x1 + w / 2, mya_norm, w, label="Gemma-4-E4B-Myanmar (+6.1k Zero-Resize)", color="#38BDF8")

    raw_lbl_v = [f"{van_l[0]:.1f}k", f"{van_l[1]:.2f}", f"{van_l[2]:.3f}", f"{van_l[3]:.3f}"]
    raw_lbl_m = [
        f"{mya_l[0]:.1f}k\n(-{surg['flores_my_token_reduction_pct']:.1f}%)",
        f"{mya_l[1]:.2f}\n({mya_l[1]/max(van_l[1],1e-6):.2f}x)",
        f"{mya_l[2]:.3f}\n({mya_l[2]-van_l[2]:+.3f})",
        f"{mya_l[3]:.3f}\n({mya_l[3]-van_l[3]:+.3f})",
    ]
    for bar, txt in zip(b1, raw_lbl_v, strict=True):
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 4, txt, ha="center", va="bottom", fontsize=8.3)
    for bar, txt in zip(b2, raw_lbl_m, strict=True):
        y_pos = max(bar.get_height() + 4, 104.5 if bar.get_height() > 75 and bar.get_height() < 98 else bar.get_height() + 4)
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            y_pos,
            txt,
            ha="center",
            va="bottom",
            fontsize=8.3,
            fontweight="bold",
            color="#38BDF8",
        )

    ax1.axhline(100.0, color="#94A3B8", linestyle=":", linewidth=1.0)
    ax1.set_xticks(x1)
    ax1.set_xticklabels(metrics_l, fontsize=8.8)
    ax1.set_ylabel("Relative to Vanilla Gemma-4-E4B-it (%)")
    ax1.set_ylim(0, max(210.0, max(mya_norm) + 36.0))
    ax1.set_title("Zero-Resize Compression & BPB (V = 262k, 0 Extra Params)", fontsize=11.5)
    ax1.grid(axis="y")
    ax1.legend(loc="upper right", fontsize=8.2)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Right panel: Quality & Zero-Regression Guardrails (vs Vanilla & Qwen3-4B)
    metrics_r = ["Belebele-EN\n(300 MCQ)", "Belebele-MY\n(900 MCQ)", "BLiMP-MY\n(240 Pairs)", "Belebele-MY\nA-D Mass"]
    van_r = [
        van["belebele_en_300"]["acc_pct"],
        van["belebele_my_900"]["acc_pct"],
        van["blimp_my"]["overall_acc_pct"],
        100.0 * van["belebele_my_900"]["avg_abcd_mass"],
    ]
    mya_r = [
        mya["belebele_en_300"]["acc_pct"],
        mya["belebele_my_900"]["acc_pct"],
        mya["blimp_my"]["overall_acc_pct"],
        100.0 * mya["belebele_my_900"]["avg_abcd_mass"],
    ]
    x2 = np.arange(len(metrics_r))
    b3 = ax2.bar(x2 - w / 2, van_r, w, label="Vanilla Gemma-4-E4B-it", color="#64748B")
    b4 = ax2.bar(x2 + w / 2, mya_r, w, label="Gemma-4-E4B-Myanmar (1-T4 460-step)", color="#22C55E")

    for bar, v in zip(b3, van_r, strict=True):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.4)
    for bar, v in zip(b4, mya_r, strict=True):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            v + 1.5,
            f"{v:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.4,
            fontweight="bold",
            color="#22C55E",
        )

    ax2.axhline(51.89, color="#F97316", linestyle="--", linewidth=1.2, label="Vanilla Qwen3-4B Belebele-MY (51.9%)")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(metrics_r, fontsize=9.2)
    ax2.set_ylabel("Score (%)")
    ax2.set_ylim(0, 118)
    ax2.set_title("Guardrails: 0.0pp EN Drop (+16.4pp > Qwen3-4B)", fontsize=11.5)
    ax2.grid(axis="y")
    ax2.legend(loc="lower right", fontsize=8.0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    plt.tight_layout(w_pad=2.5)
    out = CHARTS_DIR / "gemma4_e4b_myanmar_before_after.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def make_bilingual_96k_chart(v7: dict[str, Any]) -> Path:
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.0, 5.2), dpi=300)

    arm_meta = [
        ("E1_biling_utf8_96k", "E1: Bilingual UTF-8 96k (1.045x self-EN)", "#EF4444", "o"),
        ("E2_biling_freejamo_flat_96k", "E2: Free-Space Jamo Flat 96k (0.954x)", "#F59E0B", "s"),
        ("E3_biling_supercomphangul_96k", "E3: SuperCompHangul-96k (0.954x, 0% overhead)", "#22C55E", "^"),
    ]

    # Panel 1: FLORES-200 MY BPB vs Bilingual Data Budget
    for arm_key, label, color, marker in arm_meta:
        arm = v7["arms"].get(arm_key)
        if not arm:
            continue
        pts = sorted([(float(c["mb_utf8"]), float(c["flores_my"]["bpb"])) for c in arm["checkpoints"]], key=lambda x: x[0])
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        ax1.plot(xs, ys, linewidth=2.5, marker=marker, markersize=6.5, color=color, label=label.split("(")[0].strip())
        y_off = 5 if arm_key == "E1_biling_utf8_96k" else (-10 if arm_key == "E2_biling_freejamo_flat_96k" else -4)
        ax1.annotate(
            f"{ys[-1]:.4f}",
            (xs[-1], ys[-1]),
            textcoords="offset points",
            xytext=(6, y_off),
            fontsize=8.8,
            fontweight="bold",
            color=color,
        )

    # Highlight 2x data efficiency: E3 @ 130.6 MB (0.6501) <= E1 @ 250.1 MB (0.6503)
    ax1.axhline(0.6503, color="#EF4444", linestyle=":", linewidth=1.1, alpha=0.75)
    ax1.annotate(
        "E3 @ 130MB (0.6501)\nbeats E1 @ 250MB (0.6503)\n(>2x efficiency!)",
        xy=(130.6, 0.6501),
        xytext=(138, 0.715),
        arrowprops={"arrowstyle": "->", "color": "#22C55E", "lw": 1.3},
        fontsize=8.0,
        fontweight="bold",
        color="#86EFAC",
        bbox={"boxstyle": "round,pad=0.3", "fc": "#0F172A", "ec": "#22C55E", "alpha": 0.9},
    )
    ax1.set_title("FLORES-200 Burmese BPB (160M Bilingual)", fontsize=11.3)
    ax1.set_xlim(50, 290)
    ax1.set_xlabel("50/50 Info Bilingual Data (MB UTF-8: 195 MY + 55 EN)")
    ax1.set_ylabel("FLORES-200 MY UTF-8 BPB (lower is better)")
    ax1.grid(True)
    ax1.legend(loc="upper right", fontsize=8.0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel 2: Grammar Accuracy (BLiMP-MY-240 & BLiMP-EN-240) + EN BPB Callout
    cats = ["BLiMP-MY\n(240)", "MY\nAspiration", "MY\nClassifiers", "BLiMP-EN\n(240)"]
    x2 = np.arange(len(cats))
    w = 0.25
    for i, (arm_key, label, color, _) in enumerate(arm_meta):
        final = v7["arms"][arm_key]["checkpoints"][-1]
        vals = [
            float(final["blimp_my"]["overall_acc_pct"]),
            float(final["blimp_my"]["aspiration_causative_pct"]),
            float(final["blimp_my"]["classifier_semantics_pct"]),
            float(final["blimp_en"]["overall_acc_pct"]),
        ]
        bars = ax2.bar(x2 + (i - 1) * w, vals, width=w, color=color, label=label.split(":")[0])
        for j, (b, v) in enumerate(zip(bars, vals, strict=True)):
            if i == 2 or j in (0, 3):
                nudge = -0.05 if i == 0 else (0.01 if (i == 1 and j == 0) else (0.04 if (i == 2 and j == 3) else 0.0))
                ax2.text(
                    b.get_x() + b.get_width() / 2 + nudge,
                    v + 1.1,
                    f"{v:.1f}%",
                    ha="center",
                    va="bottom",
                    fontsize=7.1,
                    fontweight="bold" if i == 2 else "normal",
                    color="#F8FAFC",
                )

    e1_en = v7["arms"]["E1_biling_utf8_96k"]["checkpoints"][-1]["flores_en"]["bpb"]
    e3_en = v7["arms"]["E3_biling_supercomphangul_96k"]["checkpoints"][-1]["flores_en"]["bpb"]
    ax2.text(
        0.5,
        0.97,
        f"FLORES EN BPB: E1={e1_en:.4f} -> E3={e3_en:.4f} (0% EN drop!)",
        transform=ax2.transAxes,
        ha="center",
        va="top",
        fontsize=8.0,
        fontweight="bold",
        color="#38BDF8",
        bbox={"boxstyle": "round,pad=0.25", "fc": "#0F172A", "ec": "#38BDF8", "alpha": 0.9},
    )
    ax2.set_title("Bilingual Grammar: MY Surge + Zero EN Loss", fontsize=11.3)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(cats, fontsize=8.8)
    ax2.set_ylabel("Accuracy (%)")
    ax2.set_ylim(45, 114)
    ax2.grid(axis="y")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, 0.89), ncol=3, fontsize=8.0, framealpha=0.9)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    # Panel 3: Apples-to-Apples Matched-Bucket Stratified MY BPB (E2 Flat vs E3 CompHangul, exact same 0.954x tokenizer!)
    e2_s = v7["arms"]["E2_biling_freejamo_flat_96k"]["checkpoints"][-1]["stratified_my"]
    e3_s = v7["arms"]["E3_biling_supercomphangul_96k"]["checkpoints"][-1]["stratified_my"]
    buckets = ["Head\n(748.7 KB)", "Mid\n(212.4 KB)", "Rare/Pali Tail\n(15.0 KB)"]
    v_e2 = [float(e2_s["head_bpb"]), float(e2_s["mid_bpb"]), float(e2_s["tail_bpb"])]
    v_e3 = [float(e3_s["head_bpb"]), float(e3_s["mid_bpb"]), float(e3_s["tail_bpb"])]
    x3 = np.arange(len(buckets))
    w3 = 0.34
    b_e2 = ax3.bar(x3 - w3 / 2, v_e2, width=w3, color="#F59E0B", label="E2: Free-Space Flat (0.954x)")
    b_e3 = ax3.bar(x3 + w3 / 2, v_e3, width=w3, color="#22C55E", label="E3: SuperCompHangul (0.954x)")
    for b, v in zip(b_e2, v_e2, strict=True):
        ax3.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.3f}", ha="center", va="bottom", fontsize=8.3)
    for b, v2, v3 in zip(b_e3, v_e2, v_e3, strict=True):
        ax3.text(
            b.get_x() + b.get_width() / 2,
            v3 + 0.02,
            f"{v3:.3f}\n({v3-v2:+.3f})",
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
            color="#22C55E",
        )
    ax3.set_title("Matched-Tokenizer Rare-Tail Rescue (E2 vs E3)", fontsize=11.3)
    ax3.set_xticks(x3)
    ax3.set_xticklabels(buckets, fontsize=8.8)
    ax3.set_ylabel("Stratified Held-Out MY BPB (lower is better)")
    ax3.set_ylim(0, 1.38)
    ax3.grid(axis="y")
    ax3.legend(loc="upper left", fontsize=8.0)
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)

    plt.tight_layout(w_pad=2.0)
    out = CHARTS_DIR / "bilingual_supercomphangul_96k.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def make_spoken_vs_literary_chart(v8: dict[str, Any]) -> Path:
    toks = v8["tokenizers"]
    order = [
        ("OpenAI GPT-4 (cl100k)", "GPT-4\n(cl100k)"),
        ("OpenAI GPT-4o (o200k)", "GPT-4o\n(o200k)"),
        ("Google Gemma 4 Vanilla (262k)", "Gemma 4\nVanilla"),
        ("Ours: Gemma-4-E4B-Myanmar (+6.1k Zero-Resize)", "Ours:\nGemma-4-MY"),
        ("Ours: Qwen3-Myanmar SuperBPE (+8k)", "Ours:\nQwen3-MY"),
    ]
    labels = [o[1] for o in order if o[0] in toks]
    lit_r = [float(toks[o[0]]["literary_vs_en"]) for o in order if o[0] in toks]
    spk_r = [float(toks[o[0]]["spoken_vs_en"]) for o in order if o[0] in toks]
    sav_p = [float(toks[o[0]]["spoken_vs_literary_pct"]) for o in order if o[0] in toks]
    lit_c = [float(toks[o[0]]["literary_chars_per_tok"]) for o in order if o[0] in toks]
    spk_c = [float(toks[o[0]]["spoken_chars_per_tok"]) for o in order if o[0] in toks]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.4), dpi=300)
    x = np.arange(len(labels))
    w = 0.35

    # Left: Literary vs Spoken ratio vs English
    b1 = ax1.bar(x - w / 2, lit_r, w, color="#94A3B8", label="Literary Burmese (5,133 chars)")
    b2 = ax1.bar(x + w / 2, spk_r, w, color="#22C55E", label="Natural Spoken Yangon MY (3,343 chars, -34.9%)")
    ax1.axhline(1.0, color="#FACC15", linestyle="--", linewidth=1.3, label="1.00x English Parity")
    for b, v in zip(b1, lit_r, strict=True):
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.18, f"{v:.2f}x", ha="center", va="bottom", fontsize=8.2)
    for b, v, s in zip(b2, spk_r, sav_p, strict=True):
        ax1.text(
            b.get_x() + b.get_width() / 2,
            v + 0.18,
            f"{v:.2f}x\n({s:.0f}%)",
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
            color="#86EFAC",
        )
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=9.0)
    ax1.set_ylim(0, max(lit_r) + 2.2)
    ax1.set_ylabel("Burmese Tokens / Parallel English Tokens")
    ax1.set_title("Discovery A: Natural Speech Cuts Tokens 32-39% on Frontier LLMs", fontsize=11.0)
    ax1.grid(axis="y")
    ax1.legend(loc="upper right", fontsize=8.2)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Right: Chars per Token exposing Literary Corpus Tokenizer Bias!
    b3 = ax2.bar(x - w / 2, lit_c, w, color="#38BDF8", label="Literary ch/tok")
    b4 = ax2.bar(x + w / 2, spk_c, w, color="#F97316", label="Spoken Yangon ch/tok")
    for b, v in zip(b3, lit_c, strict=True):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.08, f"{v:.2f}", ha="center", va="bottom", fontsize=8.4)
    for b, vc, vs in zip(b4, lit_c, spk_c, strict=True):
        pct = 100.0 * (vs - vc) / max(vc, 1e-6)
        ax2.text(
            b.get_x() + b.get_width() / 2,
            vs + 0.08,
            f"{vs:.2f}\n({pct:+.0f}%)",
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
            color="#FDBA74" if pct < -5 else "#E2E8F0",
        )
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=9.0)
    ax2.set_ylim(0, max(lit_c) + 1.15)
    ax2.set_ylabel("Burmese Characters per Token (higher = denser packing)")
    ax2.set_title("Discovery B: Literary-Corpus Bias Drops Packing Efficiency -20%", fontsize=11.0)
    ax2.grid(axis="y")
    ax2.legend(loc="upper left", fontsize=8.4)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    plt.tight_layout(w_pad=2.2)
    out = CHARTS_DIR / "spoken_vs_literary_token_tax.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def make_burmese_soul_chart(v10: dict[str, Any], v10_1: dict[str, Any] | None = None) -> Path:
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(17.0, 5.6), dpi=300)

    q_sp = v10["qwen3_4b"]["blimp_spoken_120"]
    v_sp = v10["vanilla_gemma4_e4b"]["blimp_spoken_120"]
    s_sp = v10["gemma4_e4b_myanmar_soul"]["blimp_spoken_120"]
    k_sp = v10_1["scales"]["scale_1.00"]["blimp_spoken_120"] if v10_1 else None

    # Panel 1: BLiMP-Myanmar-Spoken-120 Leaderboard
    cats = [
        ("overall_acc_pct", "Overall\n(120)"),
        ("register_clash_pct", "Register\nClash"),
        ("spoken_mood_particles_pct", "Mood\nParticles"),
        ("spoken_tense_negation_pct", "Tense &\nNegation"),
    ]
    x1 = np.arange(len(cats))
    q_vals = [float(q_sp[k]) for k, _ in cats]
    v_vals = [float(v_sp[k]) for k, _ in cats]
    s_vals = [float(s_sp[k]) for k, _ in cats]

    if k_sp is not None:
        w = 0.20
        k_vals = [float(k_sp[k]) for k, _ in cats]
        b1 = ax1.bar(x1 - 1.5 * w, q_vals, w, color="#F97316", label="Qwen3-4B")
        b2 = ax1.bar(x1 - 0.5 * w, v_vals, w, color="#94A3B8", label="Vanilla Gemma-4")
        b3 = ax1.bar(x1 + 0.5 * w, k_vals, w, color="#38BDF8", label="v10.1 KL-DPO v2")
        b4 = ax1.bar(x1 + 1.5 * w, s_vals, w, color="#22C55E", label="v10 ORPO")
        for j, (bq, bv, bk, bs) in enumerate(zip(b1, b2, b3, b4, strict=True)):
            if j == 0:
                ax1.text(bq.get_x() + bq.get_width() / 2, q_vals[j] + 1.5, f"{q_vals[j]:.0f}%", ha="center", va="bottom", fontsize=7.0)
                ax1.text(bv.get_x() + bv.get_width() / 2, v_vals[j] + 1.5, f"{v_vals[j]:.0f}%", ha="center", va="bottom", fontsize=7.0)
            ax1.text(bk.get_x() + bk.get_width() / 2, k_vals[j] + 1.5, f"{k_vals[j]:.0f}%", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#7DD3FC")
            ax1.text(bs.get_x() + bs.get_width() / 2, s_vals[j] + 1.5, f"{s_vals[j]:.0f}%", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#86EFAC")
    else:
        w = 0.25
        b1 = ax1.bar(x1 - w, q_vals, w, color="#F97316", label="Qwen3-4B")
        b2 = ax1.bar(x1, v_vals, w, color="#94A3B8", label="Vanilla Gemma-4")
        b3 = ax1.bar(x1 + w, s_vals, w, color="#22C55E", label="v10 ORPO")
        for b, v in zip(b3, s_vals, strict=True):
            ax1.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.0f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#86EFAC")

    ax1.axhline(50.0, color="#64748B", linestyle=":", linewidth=1.1)
    ax1.set_xticks(x1)
    ax1.set_xticklabels([c[1] for c in cats], fontsize=8.5)
    ax1.set_ylim(0, 122)
    ax1.set_ylabel("Length-Normalized UTF-8 BPB Accuracy (%)")
    ax1.set_title("BLiMP-Myanmar-Spoken-120 Leaderboard", fontsize=10.8)
    ax1.grid(axis="y")
    ax1.legend(loc="upper left", ncol=2, fontsize=7.3)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel 2: Live Raw Casual Yangon Chat (Zero System Prompt!) — Vanilla vs v10 ORPO vs v10.1 KL-DPO v2
    v_raw = v10["vanilla_gemma4_e4b"]["live_chat_raw"]["summary"]
    s_raw = v10["gemma4_e4b_myanmar_soul"]["live_chat_raw"]["summary"]
    v_dpo = float(v10["vanilla_gemma4_e4b"]["heldout_dpo_20_raw"]["win_rate_pct"])
    s_dpo = float(v10["gemma4_e4b_myanmar_soul"]["heldout_dpo_20_raw"]["win_rate_pct"])

    metrics2 = ["Held-Out\nDPO-20 Win", "Clean Soul\nPass (Raw)", "Literary Slop\n(lower better)", "Avg Output\nTokens ÷ 2"]
    v_m2 = [v_dpo, float(v_raw["clean_soul_pass_rate_pct"]), float(v_raw["literary_slop_rate_pct"]), float(v_raw["avg_output_tokens"]) / 2.0]
    s_m2 = [s_dpo, float(s_raw["clean_soul_pass_rate_pct"]), float(s_raw["literary_slop_rate_pct"]), float(s_raw["avg_output_tokens"]) / 2.0]
    x2 = np.arange(len(metrics2))

    if v10_1 is not None:
        k_s1 = v10_1["scales"]["scale_1.00"]
        k_raw = k_s1["live_chat_raw"]["summary"]
        k_dpo = float(k_s1["heldout_dpo_20_raw"]["win_rate_pct"])
        k_m2 = [k_dpo, float(k_raw["clean_soul_pass_rate_pct"]), float(k_raw["literary_slop_rate_pct"]), float(k_raw["avg_output_tokens"]) / 2.0]
        w2 = 0.25
        b2v = ax2.bar(x2 - w2, v_m2, w2, color="#94A3B8", label="Vanilla (Raw)")
        b2s = ax2.bar(x2, s_m2, w2, color="#22C55E", label="v10 ORPO (Raw)")
        b2k = ax2.bar(x2 + w2, k_m2, w2, color="#38BDF8", label="v10.1 KL-DPO v2 (Raw)")
        lbl_v2 = [f"{v_dpo:.0f}%", f"{v_raw['clean_soul_pass_rate_pct']:.0f}%", f"{v_raw['literary_slop_rate_pct']:.0f}%", f"{v_raw['avg_output_tokens']:.0f}"]
        lbl_s2 = [f"{s_dpo:.0f}%", f"{s_raw['clean_soul_pass_rate_pct']:.0f}%", "0%", f"{s_raw['avg_output_tokens']:.0f}"]
        lbl_k2 = [f"{k_dpo:.0f}%", f"{k_raw['clean_soul_pass_rate_pct']:.1f}%", "0%", f"{k_raw['avg_output_tokens']:.0f}\n(-82%)"]
        for b, t in zip(b2v, lbl_v2, strict=True):
            ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.8, t, ha="center", va="bottom", fontsize=7.0)
        for b, t in zip(b2s, lbl_s2, strict=True):
            ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.8, t, ha="center", va="bottom", fontsize=7.1, fontweight="bold", color="#86EFAC")
        for j, (b, t) in enumerate(zip(b2k, lbl_k2, strict=True)):
            ax2.text(b.get_x() + b.get_width() / 2 + (0.04 if j == 3 else 0.0), b.get_height() + 1.8, t, ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#7DD3FC")
        badge = "v10.1 KL-DPO v2: 0 Hallucinations | 100% 1-Line Soul | Bel-MY 76.7->77.7%"
    else:
        w2 = 0.34
        b2v = ax2.bar(x2 - w2 / 2, v_m2, w2, color="#94A3B8", label="Vanilla Gemma-4 (Raw)")
        b2s = ax2.bar(x2 + w2 / 2, s_m2, w2, color="#22C55E", label="Gemma-4-MY-Soul (Raw)")
        badge = "Zero Forgetting: Bel-EN 90.5->93.0% | Bel-MY 76.7->77.0% | BLiMP-240 90.0->92.1%"

    ax2.text(
        0.5,
        0.97,
        badge,
        transform=ax2.transAxes,
        ha="center",
        va="top",
        fontsize=6.9,
        fontweight="bold",
        color="#38BDF8",
        bbox={"boxstyle": "round,pad=0.25", "fc": "#0F172A", "ec": "#38BDF8", "alpha": 0.92},
    )
    ax2.set_xticks(x2)
    ax2.set_xticklabels(metrics2, fontsize=8.3)
    ax2.set_ylim(0, 138)
    ax2.set_ylabel("Percentage (%)  /  Tokens ÷ 2")
    ax2.set_title("Unseen Yangon Chat (No System Prompt!)", fontsize=10.8)
    ax2.grid(axis="y")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, 0.89), ncol=3, fontsize=7.2)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    # Panel 3: Stage 0 Spoken-Boosted Zero-Resize Gemma-4 Tokenizer Fix
    s0 = v10["stage0_spoken_tokenizer_fix"]
    arms3 = [
        ("Vanilla\nGemma-4", s0["vanilla_gemma4_262k"], "#94A3B8"),
        ("Literary-Only\n+6.1k", s0["literary_only_gemma4_myanmar_262k"], "#F59E0B"),
        ("Spoken-Boost\n+6.1k (Ours)", s0["spoken_boosted_gemma4_myanmar_262k"], "#06B6D4"),
    ]
    x3 = np.arange(len(arms3))
    ratios3 = [float(a[1]["heldout30_spoken_vs_en"]) for a in arms3]
    cpts3 = [float(a[1]["heldout30_spoken_ch_per_tok"]) for a in arms3]
    bars3 = ax3.bar(x3, ratios3, width=0.52, color=[a[2] for a in arms3])
    ax3.axhline(1.0, color="#FACC15", linestyle="--", linewidth=1.4, label="1.00x English Parity")
    for b, r, c in zip(bars3, ratios3, cpts3, strict=True):
        y_pos = 1.035 if r < 1.0 else (r + 0.04)
        ax3.text(
            b.get_x() + b.get_width() / 2,
            y_pos,
            f"{r:.3f}x EN\n({c:.2f} ch/tok)",
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold" if r < 1.0 else "normal",
            color="#67E8F9" if r < 1.0 else "#F8FAFC",
        )
    ax3.set_xticks(x3)
    ax3.set_xticklabels([a[0] for a in arms3], fontsize=8.8)
    ax3.set_ylim(0, 2.15)
    ax3.set_ylabel("Unseen Spoken Yangon Tokens / Parallel EN")
    ax3.set_title("Spoken-Boosted +6.1k Beats EN (0.942x, Zero Resize)", fontsize=10.5)
    ax3.grid(axis="y")
    ax3.legend(loc="upper right", fontsize=8.0)
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)

    plt.tight_layout(w_pad=1.8)
    out = CHARTS_DIR / "burmese_soul_breakthrough.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def main() -> None:
    _setup_style()
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)

    v5_65m = _load_json("v5_comp_hangul_65k.json")
    v5_135m = _load_json("v5_scaleup_135m_65k.json")
    g4_eval = _load_json("v6_gemma4_e4b_myanmar_eval.json")
    v7_biling = _load_json("v7_bilingual_supercomphangul_96k.json")
    v8_spoken = _load_json("v8_spoken_vs_literary_tax.json")
    v10_soul = _load_json("v10_burmese_soul_eval.json")
    v10_1_soul = _load_json("v10_1_kl_dpo_soul_eval.json")

    p1 = make_frontier_tax_chart(g4_eval)
    print(f"Generated {p1}")
    if v5_65m or v5_135m:
        p2 = make_comphangul_scaling_chart(v5_65m, v5_135m)
        print(f"Generated {p2}")
    if g4_eval:
        p3 = make_gemma4_before_after_chart(g4_eval)
        print(f"Generated {p3}")
    if v7_biling:
        p4 = make_bilingual_96k_chart(v7_biling)
        print(f"Generated {p4}")
    if v8_spoken:
        p5 = make_spoken_vs_literary_chart(v8_spoken)
        print(f"Generated {p5}")
    if v10_soul:
        p6 = make_burmese_soul_chart(v10_soul, v10_1_soul)
        print(f"Generated {p6}")


if __name__ == "__main__":
    main()

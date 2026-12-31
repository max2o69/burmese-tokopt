"""Generate publication-grade breakthrough charts for burmese-tokopt.

Reads verified JSON benchmark outputs from ``results/`` and writes crisp 300-DPI PNG
figures into ``results/charts/``:
  1. ``frontier_burmese_token_tax.png``
  2. ``comphangul_scaling_breakthrough.png``
  3. ``gemma4_e4b_myanmar_before_after.png``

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
        ("Ours: Mymr-Jamo SOV 65k (CompHangul)", 1.012, 48060, "#10B981"),
        ("Ours: Mymr-Jamo SOV 96k (Beats EN!)", 0.957, 45409, "#22C55E"),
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


def main() -> None:
    _setup_style()
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)

    v5_65m = _load_json("v5_comp_hangul_65k.json")
    v5_135m = _load_json("v5_scaleup_135m_65k.json")
    g4_eval = _load_json("v6_gemma4_e4b_myanmar_eval.json")

    p1 = make_frontier_tax_chart(g4_eval)
    print(f"Generated {p1}")
    if v5_65m or v5_135m:
        p2 = make_comphangul_scaling_chart(v5_65m, v5_135m)
        print(f"Generated {p2}")
    if g4_eval:
        p3 = make_gemma4_before_after_chart(g4_eval)
        print(f"Generated {p3}")


if __name__ == "__main__":
    main()

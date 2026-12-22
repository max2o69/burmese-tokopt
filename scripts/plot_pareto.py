"""Generate a clean publication-ready PNG Pareto chart from Win 4 JSON results.

Usage:
    uv run --with matplotlib python scripts/plot_pareto.py results/win4_qwen3_results.json results/pareto_win4_qwen3.png
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def main() -> None:
    if len(sys.argv) < 3:
        raise SystemExit("Usage: plot_pareto.py <input.json> <output.png>")

    in_path = Path(sys.argv[1])
    out_path = Path(sys.argv[2])
    data = json.loads(in_path.read_text(encoding="utf-8"))

    import matplotlib.pyplot as plt

    qa = data["qa_summary"]
    model_name = data["model"]
    struct = data["structured_output"]

    labels_map = {
        "original": "Raw Burmese",
        "canonical_alias": "Canonical + Alias\n(Zero-ML)",
        "burglish_ascii": "Burglish ASCII\n(Exploratory)",
        "selective_alias": "Selective + Alias\n(Ours)",
        "full_mt_pivot": "Full MT Pivot\n(Unprotected)",
    }
    colors_map = {
        "original": "#64748b",
        "canonical_alias": "#0ea5e9",
        "burglish_ascii": "#f59e0b",
        "selective_alias": "#10b981",
        "full_mt_pivot": "#ef4444",
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2), dpi=180)
    fig.patch.set_facecolor("#ffffff")

    offsets_map = {
        "original": (8, -28, "left"),
        "canonical_alias": (10, 6, "left"),
        "burglish_ascii": (10, -10, "left"),
        "selective_alias": (-6, 10, "center"),
        "full_mt_pivot": (-8, -34, "right"),
    }

    # Left panel: Cost-Quality Pareto (Qwen3 Context Token Savings % vs. Real QA Accuracy %)
    for strat, metrics in qa.items():
        x = metrics["qwen3_ctx_savings_pct"]
        y = metrics["accuracy_pct"]
        color = colors_map.get(strat, "#334155")
        size = 260 if strat == "selective_alias" else 135
        marker = "*" if strat == "selective_alias" else "o"
        ax1.scatter(x, y, s=size, c=color, marker=marker, zorder=5, edgecolors="#0f172a", linewidths=0.8)
        dx, dy, ha = offsets_map.get(strat, (6, 6, "left"))
        ax1.annotate(
            f"{labels_map.get(strat, strat)}\n({y:.1f}%, -{x:.1f}%)",
            (x, y),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=8.5,
            fontweight="bold" if strat == "selective_alias" else "normal",
            color="#0f172a",
            ha=ha,
            arrowprops={"arrowstyle": "-", "color": "#94a3b8", "lw": 0.7}
            if strat in ("original", "canonical_alias")
            else None,
        )

    ax1.set_title(f"Token Savings vs. Real QA Accuracy ({model_name})", fontsize=11, fontweight="bold", pad=12)
    ax1.set_xlabel("Qwen3 Context Token Reduction (%)  ->  Cheaper", fontsize=9.5)
    ax1.set_ylabel("38-Item Burmese Minimal-Pair Accuracy (%)  ->  Better", fontsize=9.5)
    ax1.set_xlim(-8, 102)
    ax1.set_ylim(0, 118)
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Right panel: Tokens per Correct Answer (lower is better!) + Output Savings callout
    strats = list(qa.keys())
    short_names = [labels_map.get(s, s).replace("\n", " ") for s in strats]
    tpc = [qa[s]["qwen3_ctx_tokens_per_correct"] or 0.0 for s in strats]
    bar_colors = [colors_map.get(s, "#334155") for s in strats]

    bars = ax2.barh(short_names, tpc, color=bar_colors, edgecolor="#0f172a", linewidth=0.6)
    ax2.invert_yaxis()
    ax2.set_title("Context Tokens per Correct Answer (Lower = Better)", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Qwen3 Context Tokens / Correct Answer", fontsize=9.5)
    ax2.grid(True, axis="x", linestyle="--", alpha=0.35)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    max_val = max(tpc) if tpc else 1.0
    ax2.set_xlim(0, max_val * 1.22)
    for bar, val in zip(bars, tpc, strict=True):
        ax2.text(
            val + max_val * 0.02,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.1f}",
            va="center",
            fontsize=9,
            fontweight="bold",
            color="#0f172a",
        )

    out_sav = struct["qwen_output_savings_pct"]
    fig.suptitle(
        f"burmese-tokopt Win 4 Evaluation  |  Structured Output IDs Saved {out_sav:.1f}% Output Tokens",
        fontsize=12,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=(0, 0, 1, 0.94))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    print(f"Saved Pareto chart to {out_path}")


if __name__ == "__main__":
    main()

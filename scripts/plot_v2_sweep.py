"""Generate a publication-ready PNG chart from v2 Burmese tokenizer surgery sweep JSON.

Usage:
    uv run --with matplotlib python scripts/plot_v2_sweep.py results/v2_tokenizer_sweep.json results/v2_tokenizer_sweep.png
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def main() -> None:
    if len(sys.argv) < 3:
        raise SystemExit("Usage: plot_v2_sweep.py <input.json> <output.png>")

    data = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    out_path = Path(sys.argv[2])

    import matplotlib.pyplot as plt
    import numpy as np

    base_ratio = data["baseline"]["my_to_en_ratio"]
    rows = data["sweep"]

    by_mode: dict[str, list[dict]] = {}
    for r in rows:
        by_mode.setdefault(r["mode"], []).append(r)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.4), dpi=180)
    fig.patch.set_facecolor("#ffffff")

    # Left panel: MY/EN Token Ratio vs Added Vocab Size on 488 Held-Out FLORES-200 Passages
    styles = {
        "unconstrained": ("Naive ByteLevel BPE (unconstrained)", "#ef4444", "s", "--"),
        "syllable_only": ("UTF-8-Atomic Syllable-Only BPE", "#0ea5e9", "^", "-."),
        "two_stage_superbpe": ("UTF-8-Atomic Two-Stage SuperBPE (Ours)", "#10b981", "*", "-"),
    }

    for mode, (label, color, marker, ls) in styles.items():
        pts = sorted(by_mode.get(mode, []), key=lambda x: x["actual_added"])
        xs = [0] + [p["actual_added"] / 1000.0 for p in pts]
        ys = [base_ratio] + [p["my_to_en_ratio"] for p in pts]
        ms = 12 if mode == "two_stage_superbpe" else 7
        lw = 2.6 if mode == "two_stage_superbpe" else 1.8
        ax1.plot(xs, ys, label=label, color=color, marker=marker, linestyle=ls, markersize=ms, linewidth=lw)

        # Annotate final point cleanly
        last_x, last_y = xs[-1], ys[-1]
        dy = -16 if mode == "two_stage_superbpe" else 8
        dx = -2 if mode == "two_stage_superbpe" else -4
        ax1.annotate(
            f"{last_y:.2f}x",
            (last_x, last_y),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=9.5,
            fontweight="bold",
            color=color,
            ha="right",
        )

    # Published reference lines (from myanmar-tokenizer-bench FLORES-200 + English parity)
    refs = [
        (3.16, "OpenAI o200k (3.16x)", "#64748b", 16.6, 0.08, "right", "bottom"),
        (2.36, "Gemma 3 / Gemini (2.36x)", "#8b5cf6", 16.6, 0.08, "right", "bottom"),
        (1.58, "NLLB-200 (1.58x)", "#f59e0b", 16.6, 0.08, "right", "bottom"),
        (1.00, "English Parity (1.00x)", "#0f172a", 8.2, -0.10, "center", "top"),
    ]
    for y_ref, ref_lbl, ref_col, rx, dy_ref, ha_ref, va_ref in refs:
        ax1.axhline(y_ref, color=ref_col, linestyle=":", linewidth=1.1, alpha=0.75)
        ax1.text(rx, y_ref + dy_ref, ref_lbl, fontsize=7.8, color=ref_col, ha=ha_ref, va=va_ref)

    ax1.annotate(
        f"Base Qwen3 ({base_ratio:.2f}x)",
        (0, base_ratio),
        xytext=(10, -2),
        textcoords="offset points",
        fontsize=8.5,
        fontweight="bold",
        color="#334155",
    )

    ax1.set_title("Qwen3 Burmese/English Token Ratio (488 Held-Out FLORES-200)", fontsize=10.8, fontweight="bold")
    ax1.set_xlabel("Added Burmese Vocabulary Tokens (thousands)", fontsize=9.5)
    ax1.set_ylabel("MY / EN Token Ratio  (Lower = Closer to English)", fontsize=9.5)
    ax1.set_xlim(-0.6, 17.2)
    ax1.set_ylim(0.5, 9.8)
    ax1.grid(True, linestyle="--", alpha=0.3)
    ax1.legend(loc="upper right", fontsize=8.3, frameon=True, facecolor="#ffffff", framealpha=0.92)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Right panel: Why Naive ByteLevel BPE Fails (+8k comparison: Valid UTF-8%, Reachable%, Eval Util%)
    pick_8k = {r["mode"]: r for r in rows if r["target_added"] == 8192}
    modes_order = ["unconstrained", "syllable_only", "two_stage_superbpe"]
    mode_labels = ["Naive ByteLevel\n(+8k)", "Syllable-Only\n(+8k)", "Two-Stage SuperBPE\n(+8k, Ours)"]

    valid_utf8 = [100.0 - pick_8k[m]["invalid_utf8_pct"] for m in modes_order]
    reachable = [100.0 - pick_8k[m]["unreachable_rate_pct"] for m in modes_order]
    eval_util = [pick_8k[m]["eval_utilization_pct"] for m in modes_order]

    x = np.arange(len(modes_order))
    w = 0.25
    b1 = ax2.bar(x - w, valid_utf8, width=w, label="Valid UTF-8 Tokens (%)", color="#10b981", edgecolor="#0f172a", lw=0.6)
    b2 = ax2.bar(x, reachable, width=w, label="Reachable Tokens (%)", color="#0ea5e9", edgecolor="#0f172a", lw=0.6)
    b3 = ax2.bar(x + w, eval_util, width=w, label="Held-Out Eval Util (%)", color="#f59e0b", edgecolor="#0f172a", lw=0.6)

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                h + 1.8,
                f"{h:.1f}%",
                ha="center",
                va="bottom",
                fontsize=7.8,
                fontweight="bold",
                color="#0f172a",
            )

    ax2.set_title("Vocabulary Health Audit at +8,192 Added Tokens", fontsize=10.8, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(mode_labels, fontsize=9)
    ax2.set_ylabel("Percentage (%)", fontsize=9.5)
    ax2.set_ylim(0, 116)
    ax2.grid(True, axis="y", linestyle="--", alpha=0.3)
    ax2.legend(loc="upper left", fontsize=8.3, frameon=True, facecolor="#ffffff")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.suptitle(
        "burmese-tokopt v2: Native Burmese Tokenizer Surgery on Qwen3 (8.98x -> 1.21x English, -86.5% Tokens)",
        fontsize=12,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=(0, 0, 1, 0.93))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    print(f"Saved v2 sweep chart to {out_path}")


if __name__ == "__main__":
    main()

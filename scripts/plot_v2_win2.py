"""Generate publication-ready PNG chart for v2 Win 2 (Qwen3-0.6B-Base M0-M4 study).

Usage:
    uv run --with matplotlib python scripts/plot_v2_win2.py results/v2_win2_qwen06b_results.json results/v2_win2_qwen06b.png
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def main() -> None:
    if len(sys.argv) < 3:
        raise SystemExit("Usage: plot_v2_win2.py <input.json> <output.png>")

    data = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    out_path = Path(sys.argv[2])

    import matplotlib.pyplot as plt
    import numpy as np

    bpb = data["bpb_results"]
    gen = data["generation"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.4), dpi=180)
    fig.patch.set_facecolor("#ffffff")

    # Left panel: Burmese Bits-per-Byte (BPB, lower = better) across M0..M4 training trajectory
    ctrl_steps = [bpb["M0_base"]["steps"], bpb["M1_eq_step_short"]["steps"], bpb["M1_ctrl_full"]["steps"]]
    ctrl_bpb = [bpb["M0_base"]["my_bpb"], bpb["M1_eq_step_short"]["my_bpb"], bpb["M1_ctrl_full"]["my_bpb"]]

    ours_steps = [
        bpb["M2_init_only"]["steps"],
        bpb["M3_emb_warmup"]["steps"],
        bpb["M4_eq_text"]["steps"],
        bpb["M4_eq_compute"]["steps"],
    ]
    ours_bpb = [
        bpb["M2_init_only"]["my_bpb"],
        bpb["M3_emb_warmup"]["my_bpb"],
        bpb["M4_eq_text"]["my_bpb"],
        bpb["M4_eq_compute"]["my_bpb"],
    ]

    ax1.plot(
        ctrl_steps,
        ctrl_bpb,
        label="Control: Base Qwen3 Tokenizer + LoRA (M0 -> M1)",
        color="#64748b",
        marker="s",
        linestyle="--",
        linewidth=2.0,
        markersize=7,
    )
    ax1.plot(
        ours_steps,
        ours_bpb,
        label="Ours: +4,096 Two-Stage SuperBPE + Warmup + LoRA (M2 -> M4)",
        color="#10b981",
        marker="*",
        linestyle="-",
        linewidth=2.6,
        markersize=12,
    )

    # Clear, non-overlapping annotations
    annots = [
        (ctrl_steps[0], ctrl_bpb[0], f"M0 Base\n({ctrl_bpb[0]:.4f})", (8, 8), "left", "#475569"),
        (ctrl_steps[2], ctrl_bpb[2], f"M1 Control\n({ctrl_bpb[2]:.4f})", (-6, 12), "right", "#475569"),
        (ours_steps[0], ours_bpb[0], f"M2 Init Only\n({ours_bpb[0]:.4f})", (10, -4), "left", "#059669"),
        (ours_steps[1], ours_bpb[1], f"M3 Warmup\n({ours_bpb[1]:.4f})", (10, 4), "left", "#059669"),
        (
            ours_steps[2],
            ours_bpb[2],
            f"M4 Equal Text\n({ours_bpb[2]:.4f}, -38% time)",
            (6, 14),
            "center",
            "#047857",
        ),
        (
            ours_steps[3],
            ours_bpb[3],
            f"M4 Equal Compute\n({ours_bpb[3]:.4f})",
            (-6, -32),
            "right",
            "#047857",
        ),
    ]
    for x, y, txt, offset, ha, col in annots:
        ax1.annotate(
            txt,
            (x, y),
            xytext=offset,
            textcoords="offset points",
            fontsize=8.2,
            fontweight="bold" if "M4" in txt else "normal",
            color=col,
            ha=ha,
        )

    ax1.axhline(bpb["M1_ctrl_full"]["my_bpb"], color="#94a3b8", linestyle=":", linewidth=1.0, alpha=0.8)
    ax1.set_title("Held-Out FLORES-200 Burmese BPB (Lower = Better)", fontsize=10.8, fontweight="bold")
    ax1.set_xlabel("Total Optimizer Steps (8,192 tokens/step)", fontsize=9.5)
    ax1.set_ylabel("Burmese Bits-per-Byte (BPB)", fontsize=9.5)
    ax1.set_xlim(-12, 260)
    ax1.set_ylim(0.56, 1.18)
    ax1.grid(True, linestyle="--", alpha=0.3)
    ax1.legend(loc="upper right", fontsize=8.0, frameon=True, facecolor="#ffffff")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # English retention callout box
    en0 = bpb["M0_base"]["en_bpb"]
    en3 = bpb["M3_emb_warmup"]["en_bpb"]
    en4 = bpb["M4_eq_compute"]["en_bpb"]
    ax1.text(
        0.03,
        0.04,
        f"English BPB Retention:\nM0={en0:.4f} | M3={en3:.4f} (0 drift) | M4={en4:.4f} (+{en4 - en0:.4f})",
        transform=ax1.transAxes,
        fontsize=8.0,
        color="#0f172a",
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#f8fafc", "edgecolor": "#cbd5e1"},
    )

    # Right panel: Real Burmese Generation Speed (chars/sec) + Chars/Token
    labels = ["M0 Base\n(no LoRA)", "M1 Control\n(PEFT LoRA)", "M4 Adapted\n(+4k PEFT LoRA)"]
    cps = [
        gen["M0_base"]["burmese_chars_per_sec"],
        gen["M1_ctrl_full"]["burmese_chars_per_sec"],
        gen["M4_eq_compute"]["burmese_chars_per_sec"],
    ]
    cpt = [
        gen["M0_base"]["chars_per_token"],
        gen["M1_ctrl_full"]["chars_per_token"],
        gen["M4_eq_compute"]["chars_per_token"],
    ]
    colors = ["#94a3b8", "#64748b", "#10b981"]

    x = np.arange(len(labels))
    bars = ax2.bar(x, cps, width=0.52, color=colors, edgecolor="#0f172a", linewidth=0.7)

    for bar, speed, c_per_t in zip(bars, cps, cpt, strict=True):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            speed + 1.0,
            f"{speed:.1f} chars/s\n({c_per_t:.2f} chars/tok)",
            ha="center",
            va="bottom",
            fontsize=8.6,
            fontweight="bold",
            color="#0f172a",
        )

    lora_speedup = cps[2] / cps[1] if cps[1] > 0 else 0.0
    emit_pct = gen["M4_eq_compute"]["new_token_emit_pct"]
    ax2.text(
        0.50,
        0.86,
        f"M4 vs M1 (same PEFT setup): {lora_speedup:.2f}x faster Burmese decode\n"
        f"M4 vs M0 (raw base): {cps[2] / cps[0]:.2f}x faster  |  {emit_pct:.1f}% new Burmese IDs emitted",
        transform=ax2.transAxes,
        ha="center",
        fontsize=8.4,
        fontweight="bold",
        color="#065f46",
        bbox={"boxstyle": "round,pad=0.4", "facecolor": "#ecfdf5", "edgecolor": "#10b981"},
    )

    ax2.set_title("Real T4 GPU Burmese Generation Speed (Greedy Decode)", fontsize=10.8, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=9.0)
    ax2.set_ylabel("Generated Burmese Characters / Second", fontsize=9.5)
    ax2.set_ylim(0, max(cps) * 1.38)
    ax2.grid(True, axis="y", linestyle="--", alpha=0.3)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.suptitle(
        "burmese-tokopt v2 Win 2: Qwen3-0.6B-Base Controlled M0-M4 Study (+4,096 Two-Stage SuperBPE)",
        fontsize=12,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=(0, 0, 1, 0.93))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    print(f"Saved Win 2 chart to {out_path}")


if __name__ == "__main__":
    main()

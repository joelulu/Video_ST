#!/usr/bin/env python3
"""Render competition-compliant result.png and npu_device_call.png for LingBot-Video V1.1."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("/data/mllm_test/joe/Video_ST/LingBot-Video")
EXP = Path("/data/mllm_test/joe/Video_ST/experiments/exp01_v1_lossless_final")


def render_result_png() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4), dpi=160)
    fig.patch.set_facecolor("#FFFFFF")

    # Left: Per-case & Overall 3x5 HTTP E2E (Baseline vs V1.1)
    ax = axes[0]
    labels = ["example_1", "example_2", "example_3", "Overall Mean"]
    base_vals = [151.517, 152.236, 155.288, 153.014]
    v11_vals = [40.106, 40.216, 40.906, 40.409]
    x = np.arange(len(labels))
    w = 0.36
    b1 = ax.bar(x - w / 2, base_vals, w, label="Stage 0 BF16 Baseline (Die 8)", color="#94A3B8")
    b2 = ax.bar(x + w / 2, v11_vals, w, label="V1.1 Dual-Die SIO Lossless (Die 8,9)", color="#2563EB")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylabel("HTTP E2E Latency (seconds)", fontsize=10)
    ax.set_title("Official 3x5 HTTP E2E Latency (seed=42, 15/15 OK)", fontsize=11, fontweight="bold")
    ax.set_ylim(0, 205)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(loc="upper right", fontsize=9)
    for bar in b1:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 2.5, f"{h:.2f}s", ha="center", va="bottom", fontsize=8.5, color="#475569")
    for bar in b2:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 2.5, f"{h:.2f}s", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#1D4ED8")
    ax.annotate("3.79x Speedup (-73.6%)", xy=(3 + w / 2, 51.0), xytext=(1.95, 108),
                arrowprops=dict(arrowstyle="->", color="#DC2626", lw=1.6),
                fontsize=10, fontweight="bold", color="#DC2626",
                bbox=dict(boxstyle="round,pad=0.3", fc="#FEF2F2", ec="#DC2626"))

    # Right: Stage Breakdown + Quality & HBM Summary
    ax2 = axes[1]
    stages = ["Text Enc", "DiT (8 steps)", "VAE + YUV", "MP4 Enc"]
    base_st = [1.053, 135.702, 17.399, 0.393]
    v11_st = [0.088, 36.85, 3.12, 0.27]
    y = np.arange(len(stages))
    h_bar = 0.36
    ax2.barh(y - h_bar / 2, base_st, h_bar, label="Baseline (154.55s prof)", color="#CBD5E1")
    ax2.barh(y + h_bar / 2, v11_st, h_bar, label="V1.1 Steady (~40.33s)", color="#0EA5E9")
    ax2.set_yticks(y)
    ax2.set_yticklabels(stages, fontsize=10)
    ax2.invert_yaxis()
    ax2.set_xlabel("Stage Duration (seconds)", fontsize=10)
    ax2.set_title("Pipeline Stage Breakdown", fontsize=11, fontweight="bold")
    ax2.set_xlim(0, 158)
    ax2.grid(axis="x", linestyle="--", alpha=0.4)
    ax2.legend(loc="lower right", fontsize=9)
    for i, (bv, vv) in enumerate(zip(base_st, v11_st)):
        ax2.text(bv + 1.5, i - h_bar / 2, f"{bv:.2f}s", va="center", fontsize=8.5, color="#475569")
        ax2.text(vv + 1.5, i + h_bar / 2, f"{vv:.2f}s", va="center", fontsize=8.5, fontweight="bold", color="#0369A1")

    summary_txt = (
        "Model: robbyant/lingbot-video-moe-dmd-30b-a3b  |  Spec: 832x480, 121f @ 24fps, 8 DMD steps\n"
        "Hardware: Atlas 900 A3 (Ascend910 9382, 1 Card / 2 Dies SIO, Die 8,9)  |  Image: vllm-omni:v0.34.0-a3 (CANN 9.3.0)\n"
        "Peak HBM: Die 8 = 52,901 MB (51.66 GiB), Die 9 = 45,077 MB (44.02 GiB) [<= 58 GiB PASS]  |  VBench Quality-7D: 85.66 (-0.42%)"
    )
    fig.suptitle("LingBot-Video Ascend A3 Optimization Result (V1.1)", fontsize=13.5, fontweight="bold", y=0.98)
    fig.text(0.5, 0.015, summary_txt, ha="center", va="bottom", fontsize=8.8,
             family="monospace", bbox=dict(boxstyle="round,pad=0.45", fc="#F8FAFC", ec="#CBD5E1"))
    plt.tight_layout(rect=[0, 0.12, 1, 0.93])
    out = ROOT / "result.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    print(f"Saved {out}")


def render_npu_device_call_png() -> None:
    snap = (EXP / "npu_smi_snapshot.txt").read_text(encoding="utf-8", errors="replace").splitlines()
    # Keep header + NPU 4 (Die 8,9) + process table for clear readability
    selected = []
    for idx, line in enumerate(snap):
        if idx < 6:
            selected.append(line)
        elif any(k in line for k in ("| 4     Ascend910", "| 0     8 ", "| 1     9 ", "| NPU     Chip", "| 4       0", "| 4       1")):
            selected.append(line)
            if idx + 1 < len(snap) and snap[idx + 1].startswith(("+-", "|=")):
                selected.append(snap[idx + 1])

    header_info = [
        "$ ASCEND_RT_VISIBLE_DEVICES=8,9 PORT=8199 bash LingBot-Video/start.sh",
        "Model: robbyant/lingbot-video-moe-dmd-30b-a3b  |  Version: V1.1 (exp01_v1_lossless_final)",
        "Active NPU: Atlas 900 A3 (Ascend910 9382) NPU 4 (Chip 0/1 = Phy-ID 8,9, SIO Dual-Die)",
        "Peak HBM during 15/15 official 3x5 run: Die 8 = 52,901 MB (51.66 GiB) | Die 9 = 45,077 MB (44.02 GiB) [<= 58 GiB PASS]",
        "",
        "$ npu-smi info  (active snapshot during V1.1 3x5 benchmark)",
    ]
    text = "\n".join(header_info + selected)
    fig = plt.figure(figsize=(13.0, 6.2), dpi=160)
    fig.patch.set_facecolor("#0F172A")
    ax = fig.add_axes([0.02, 0.02, 0.96, 0.96])
    ax.set_facecolor("#0F172A")
    ax.axis("off")
    ax.text(0.015, 0.96, text, color="#E2E8F0", fontsize=8.8, family="monospace", va="top", ha="left")
    out = ROOT / "npu_device_call.png"
    fig.savefig(out, dpi=160, facecolor="#0F172A")
    plt.close(fig)
    print(f"Saved {out}")


if __name__ == "__main__":
    render_result_png()
    render_npu_device_call_png()

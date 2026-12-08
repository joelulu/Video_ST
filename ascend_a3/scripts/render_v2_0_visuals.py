#!/usr/bin/env python3
"""Render competition-compliant result.png and npu_device_call.png for LingBot-Video V2.0."""
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("/data/mllm_test/joe/Video_ST/LingBot-Video")
EXP = Path("/data/mllm_test/joe/Video_ST/experiments/exp09_v2_tier2_eval")


def render_result_png() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(15.0, 6.0), dpi=160)
    fig.patch.set_facecolor("#FFFFFF")

    # Left: 3-way Official 3x5 HTTP E2E Latency comparison
    ax = axes[0]
    labels = ["example_1", "example_2", "example_3", "Overall Mean"]
    base_vals = [151.517, 152.236, 155.288, 153.014]
    v11_vals = [40.106, 40.216, 40.906, 40.409]
    v20_vals = [14.395, 14.525, 15.048, 14.656]
    x = np.arange(len(labels))
    w = 0.27

    b1 = ax.bar(x - w, base_vals, w, label="Stage 0 BF16 Baseline (Die 8: 153.014s)", color="#94A3B8")
    b2 = ax.bar(x, v11_vals, w, label="V1.1 Lossless Dual-Die (Die 8,9: 40.409s)", color="#2563EB")
    b3 = ax.bar(x + w, v20_vals, w, label="V2.0 Sub-15s Dual-Die (Die 12,13: 14.656s)", color="#059669")

    ax.axhline(15.0, color="#DC2626", linestyle=":", linewidth=1.3, alpha=0.85, label="15.0s Target Threshold")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylabel("HTTP E2E Latency (seconds)", fontsize=10)
    ax.set_title("Official 3x5 HTTP E2E Latency (seed=42, 15/15 OK)", fontsize=11, fontweight="bold")
    ax.set_ylim(0, 208)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper left", fontsize=8.2, frameon=True, facecolor="#FFFFFF", framealpha=0.92)

    for bar in b1:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 2.2, f"{h:.1f}s", ha="center", va="bottom", fontsize=7.8, color="#475569")
    for bar in b2:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 2.2, f"{h:.2f}s", ha="center", va="bottom", fontsize=7.8, color="#1D4ED8", fontweight="bold")
    for bar in b3:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 2.2, f"{h:.2f}s", ha="center", va="bottom", fontsize=7.8, color="#047857", fontweight="bold")

    ax.annotate(
        "10.44x vs Baseline\n(-90.4%, 2.76x vs V1.1)",
        xy=(3 + w, 27.0),
        xytext=(3 + w - 0.02, 92.0),
        arrowprops=dict(arrowstyle="->", color="#059669", lw=1.7),
        fontsize=8.6,
        fontweight="bold",
        color="#047857",
        ha="center",
        bbox=dict(boxstyle="round,pad=0.32", fc="#ECFDF5", ec="#059669"),
    )

    # Right: 3-way Pipeline Stage Breakdown
    ax2 = axes[1]
    stages = ["Text Enc", "DiT (8 steps)", "VAE + YUV", "MP4 Enc"]
    base_st = [1.053, 135.702, 17.399, 0.393]
    v11_st = [0.088, 36.85, 3.12, 0.27]
    v20_st = [0.089, 12.10, 2.45, 0.005]
    y = np.arange(len(stages))
    h_bar = 0.26

    ax2.barh(y - h_bar, base_st, h_bar, label="Baseline (154.55s prof)", color="#CBD5E1")
    ax2.barh(y, v11_st, h_bar, label="V1.1 Steady (~40.33s)", color="#3B82F6")
    ax2.barh(y + h_bar, v20_st, h_bar, label="V2.0 Steady (~14.64s)", color="#10B981")
    ax2.set_yticks(y)
    ax2.set_yticklabels(stages, fontsize=10)
    ax2.invert_yaxis()
    ax2.set_xlabel("Stage Duration (seconds)", fontsize=10)
    ax2.set_title("Pipeline Stage Breakdown", fontsize=11, fontweight="bold")
    ax2.set_xlim(0, 165)
    ax2.grid(axis="x", linestyle="--", alpha=0.35)
    ax2.legend(loc="lower right", fontsize=8.8)

    for i, (bv, v11v, v20v) in enumerate(zip(base_st, v11_st, v20_st)):
        ax2.text(bv + 1.5, i - h_bar, f"{bv:.2f}s", va="center", fontsize=8.0, color="#475569")
        ax2.text(v11v + 1.5, i, f"{v11v:.2f}s", va="center", fontsize=8.0, fontweight="bold", color="#1D4ED8")
        v20_lbl = f"{v20v:.3f}s" if v20v < 0.1 else f"{v20v:.2f}s"
        ax2.text(v20v + 1.5, i + h_bar, v20_lbl, va="center", fontsize=8.0, fontweight="bold", color="#047857")

    summary_txt = (
        "Model: robbyant/lingbot-video-moe-dmd-30b-a3b  |  Spec: 832x480, 121f @ 24fps, 8 DMD steps (seed=42)\n"
        "Hardware: Atlas 900 A3 (Ascend910 9382, 1 Card / 2 Dies SIO, Die 12,13)  |  Image: vllm-omni:v0.34.0-a3 (CANN 9.3.0)\n"
        "Peak HBM: Die 12 = 55,590 MB (54.29 GiB), Die 13 = 47,399 MB (46.29 GiB) [<= 58 GiB PASS]  |  "
        "VBench Quality: 85.30 (-0.84% vs 86.02 PASS) | Total: 76.82"
    )
    fig.suptitle("LingBot-Video Ascend A3 Optimization Result (V2.0)", fontsize=13.5, fontweight="bold", y=0.98)
    fig.text(
        0.5,
        0.015,
        summary_txt,
        ha="center",
        va="bottom",
        fontsize=8.6,
        family="monospace",
        bbox=dict(boxstyle="round,pad=0.45", fc="#F8FAFC", ec="#CBD5E1"),
    )
    plt.tight_layout(rect=[0, 0.13, 1, 0.93])
    out = ROOT / "result.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    print(f"Saved {out}")


def render_npu_device_call_png() -> None:
    snap = (EXP / "npu_smi_snapshot.txt").read_text(encoding="utf-8", errors="replace").splitlines()
    selected = []
    for idx, line in enumerate(snap):
        if idx < 6:
            selected.append(line)
        elif any(
            k in line
            for k in (
                "| 6     Ascend910",
                "| 0     12 ",
                "| 1     13 ",
                "| NPU     Chip",
                "| 6       0",
                "| 6       1",
            )
        ):
            selected.append(line)
            if idx + 1 < len(snap) and snap[idx + 1].startswith(("+-", "|=")):
                selected.append(snap[idx + 1])

    header_info = [
        "$ ASCEND_RT_VISIBLE_DEVICES=12,13 PORT=8200 bash LingBot-Video/start.sh",
        "Model: robbyant/lingbot-video-moe-dmd-30b-a3b  |  Version: V2.0 (V2_6C, exp09_v2_tier2_eval)",
        "Active NPU: Atlas 900 A3 (Ascend910 9382) NPU 6 (Chip 0/1 = Phy-ID 12,13, SIO Dual-Die)",
        "Peak HBM during 15/15 official 3x5 run: Die 12 = 55,590 MB (54.29 GiB) | Die 13 = 47,399 MB (46.29 GiB) [<= 58 GiB PASS]",
        "",
        "$ npu-smi info  (active snapshot during V2.0 3x5 benchmark)",
    ]
    text = "\n".join(header_info + selected)
    fig = plt.figure(figsize=(13.2, 6.4), dpi=160)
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

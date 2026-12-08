# Video_ST · LingBot-Video 推理优化

在昇腾 A3（910C）上复现赛方 BF16 基线，以端到端时延衡量加速，并用赛方 VBench-1.0-mini 确认优化后达到画质门槛。先在 H100 完成可复现的基线和优化验证。

## 当前进度

| 阶段 | 状态 | 结果或完成条件 |
| --- | --- | --- |
| H100 正式规格生成 | 完成 | 单卡 vLLM-Omni + 原版 8 步 DMD，832×480、121 帧、24 fps |
| H100 HTTP 时延基线 | 完成 | 三例 15/15 成功，端到端均值 **30.079 秒** |
| H100 画质基线 | 完成 | Mini 1% 的 11 条视频覆盖 16 维，Quality **83.19**，Semantic **61.93**，Total **78.93** |
| H100 分段耗时分析 | 完成 | DiT **22.586 秒（75.1%）**，VAE **6.958 秒（23.1%）** · [分段 CSV](benchmarks/h100_omni_dmd_stage_profile.csv) |
| H100 DiT CUDA 时间线 | 完成 | `example_1` 的 8 步已采集。单步 H2D 平均 1.093 秒，约 99.76% 与 kernel 重叠 · [逐步 CSV](benchmarks/h100_omni_dmd_dit_nsys.csv) |
| H100 优化对照 | 首轮完成 | `index_select` 29.819 秒，原版 29.741 秒，首轮未观察到收益；下一步拆解 `device_kernel` |
| 昇腾 A3 验证 | 阶段 1.5 完成 | Baseline **`153.014s`** (`79.66`)；**`V1.1`** 无损 **`40.409s`** (`3.79×`, `Quality=85.66` 仅 `-0.42%`)；`V1_A3_ref` 虽跑 **`15.470s`** 但画质崩塌（`PSNR=13.16dB`, `Quality=75.94`, `dynamic_degree=0`），下一步单变量消融选型 · [四版本实测对照表](ascend_a3/docs/A3_V1_VS_REF_PLAN.md) · [实验账本](experiments/EXPERIMENT_LOG.md) |

[H100 复现步骤与口径](docs/h100-baseline.md) · [H100 / A3 基线记录](docs/ascend-a3-dual-die-reference.md#基线与端到端时延记录2026-12-07) · [16 维基线 CSV](benchmarks/h100_omni_dmd_vbench_mini01.csv) · [实验记录](https://github.com/joelulu/joelulu-note/blob/main/项目/LingBot-Video/README.md)

## 代码入口

| 用途 | 脚本 |
| --- | --- |
| 启动 H100 基线服务 | [start_h100_baseline.sh](scripts/start_h100_baseline.sh) |
| 准备原版 DMD scheduler overlay，由启动脚本调用 | [prepare_dmd_overlay.py](scripts/prepare_dmd_overlay.py) |
| 测量三例 HTTP 端到端时延 | [bench_baseline.py](scripts/bench_baseline.py) |
| 采集文本编码、DiT、VAE 和 HTTP 分段耗时 | [profile_h100.py](scripts/profile_h100.py) |
| 生成 Mini 1% 评测视频 | [generate_vbench_mini.py](scripts/generate_vbench_mini.py) |
| 用 AISBench Standard 评分 | [score_vbench_mini.sh](scripts/score_vbench_mini.sh) |
| 采集 DiT CUDA / NVTX 时间线 | [trace_h100_dit.sh](scripts/trace_h100_dit.sh) |
| 将 Nsight 导出汇总成逐步表格 | [summarize_dit_trace.py](scripts/summarize_dit_trace.py) |

[DiT 源码、时间线诊断与优化计划](docs/lingbot-dit.md)

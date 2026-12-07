# Video_ST · Ascend A3 实验账本

> 硬件环境：8 × Ascend 910 A3 (`9382`, 每卡双 Die, 64 GiB HBM/Die)，镜像 `quay.io/ascend/vllm-omni:v0.34.0-a3`（CANN `9.3.0`, `torch 2.10.0`, `torch_npu 2.10.0.post7`, `vllm_omni 0.34.0+npu`）。
> 模型与规格：`robbyant/lingbot-video-moe-dmd-30b-a3b`（8 步 `DMDStudentScheduler`, `832×480`, `121` 帧, `24 fps`, `guidance_scale=1.0`, `flow_shift=3.0`, `seed=42`）。

---

## 实验总表

| Exp ID | 阶段 | 核心配置与开关 | 绑卡与峰值 HBM | `example_1 / 2 / 3` (后3次均值) | 三例均值 (E2E) | 16 维 VBench (`Q / S / Total`) | 相对 Anchor 降幅 | 状态 / Git Tag |
| :--- | :--- | :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| **`exp00_bf16_anchor`** | 阶段 0 | 官方 BF16 + `DMDStudentScheduler` + 实数 `int64` RoPE + Layerwise Offload (`pin_memory=false`) + VAE tiling/slicing | Die `8` (`44,760 MB` / `43.71 GiB`) | `151.517s` / `152.236s` / `155.288s` | **`153.014 s`** | `86.02 / 54.21 / 79.66` | `0.00%` (Anchor) | 主线基线 (`v0-a3-bf16-anchor`) |

---

## 实验明细

### `exp00_bf16_anchor` — A3 官方 BF16 基线（阶段 0 Anchor）

1. **改动点与开关**：
   - 未改动 `/vllm-workspace/vllm-omni`；通过 [prepare_a3_dmd_overlay.py](../ascend_a3/scripts/prepare_a3_dmd_overlay.py) 构建隔离 `PYTHONPATH` overlay，注入官方 `DMDStudentScheduler` 与 NPU 实数 `int64` RoPE（规避 `aclnnMaxDim` `DT_INT32` 报错与 `complex64` 算子限制）。
   - 启动参数：`ASCEND_RT_VISIBLE_DEVICES=8`、`MASTER_PORT=29501`、`--diffusion-offload-config '{"mode":"layer","components":["dit","text_encoder"],"pin_memory":false}'`、`--vae-use-tiling --vae-use-slicing`。
2. **显存占用**：
   - Die `8`（`NPU 4`）全程 15 次连续请求稳定在 **`44,758–44,760 MB`**（峰值 **`44,760 MB` / `43.71 GiB`**，`≤ 58 GiB`）。
3. **HTTP E2E 时延与分段 Profile**：
   - 正式 `3×5`（关闭 profiler，Die 8 `:8199`，`15/15` 全部有效）：
     - `example_1`：`151.517 s`（runs 1–5: `151.757 / 151.398 / 151.066 / 151.907 / 151.578`）
     - `example_2`：`152.236 s`（runs 1–5: `152.577 / 151.986 / 152.191 / 152.188 / 152.328`）
     - `example_3`：`155.288 s`（runs 1–5: `157.483 / 155.473 / 153.948 / 157.154 / 154.762`）
     - **三例等权均值**：**`153.014 s`**
   - 分段 Profile（开启 `--enable-diffusion-pipeline-profiler`，Die 10 `:8201`）：
     - `Text Encoder`: `1.0527 s` (`0.7%`)
     - `DiT (8 步合计)`: `135.7020 s` (`87.8%`)
     - `VAE Decode`: `17.3986 s` (`11.3%`)
     - `Other Server (MP4 编码等)`: `0.3933 s` (`0.3%`)
     - `HTTP E2E (profiler)`: `154.5523 s`
4. **标准 16 维 `VBench-1.0-mini`（1% 子集 11 视频，AISBench `6af96010`）**：
   - `vbench_quality`: **`86.02`**
   - `vbench_semantic`: **`54.21`**
   - `vbench_total`: **`79.66`**
   - 16 维明细：
     `subject_consistency=96.31`, `background_consistency=95.57`, `temporal_flickering=98.54`, `motion_smoothness=98.72`, `dynamic_degree=100.00`, `aesthetic_quality=53.52`, `imaging_quality=73.43`, `object_class=0.00`, `multiple_objects=100.00`, `color=6.25`, `spatial_relationship=100.00`, `scene=0.00`, `temporal_style=27.51`, `overall_consistency=8.42`, `human_action=100.00`, `appearance_style=23.68`。
5. **落盘文件**：
   - [env_info.txt](exp00_bf16_anchor/env_info.txt) · [results.csv](exp00_bf16_anchor/results.csv) · [requests.csv](exp00_bf16_anchor/requests.csv) · [summary.json](exp00_bf16_anchor/summary.json) · [stage_profile.csv](exp00_bf16_anchor/stage_profile.csv) · [stage_profile.json](exp00_bf16_anchor/stage_profile.json) · [vbench_16dim.csv](exp00_bf16_anchor/vbench_16dim.csv) · [vbench_16dim.json](exp00_bf16_anchor/vbench_16dim.json)
6. **结论与下一步**：
   - 阶段 0 A3 BF16 Anchor 与 16 维质检线已全部锁死。瓶颈清晰指向 **DiT 87.8%**（逐层 CPU offload + 原生 Python for-loop MoE + AICPU ArgSort）和 **VAE 11.3%**。下一步进入 **阶段 1（同卡 SIO 双 Die 零 CPU Offload 常驻 HBM + A3 融合算子底座）**。

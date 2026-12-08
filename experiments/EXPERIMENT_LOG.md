# Video_ST · Ascend A3 实验账本

> 硬件环境：8 × Ascend 910 A3 (`9382`, 每卡双 Die, 64 GiB HBM/Die)，镜像 `quay.io/ascend/vllm-omni:v0.34.0-a3`（CANN `9.3.0`, `torch 2.10.0`, `torch_npu 2.10.0.post7`, `vllm_omni 0.34.0+npu`）。
> 模型与规格：`robbyant/lingbot-video-moe-dmd-30b-a3b`（8 步 `DMDStudentScheduler`, `832×480`, `121` 帧, `24 fps`, `guidance_scale=1.0`, `flow_shift=3.0`, `seed=42`）。

---

## 实验总表

| Exp ID | 阶段 | 核心配置与开关 | 绑卡与峰值 HBM | `example_1 / 2 / 3` (后3次均值) | 三例均值 (E2E) | 16 维 VBench (`Q / S / Total`) | 相对 Anchor 降幅 | 状态 / Git Tag |
| :--- | :--- | :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| **`exp00_bf16_anchor`** | 阶段 0 | 官方 BF16 + `DMDStudentScheduler` + 实数 `int64` RoPE + Layerwise Offload (`pin_memory=false`) + VAE tiling/slicing | Die `8` (`44,760 MB` / `43.71 GiB`) | `151.517s` / `152.236s` / `155.288s` | **`153.014 s`** | `86.02 / 54.21 / 79.66` | `0.00%` (Anchor) | 主线基线 (`v0-a3-bf16-anchor`) |
| **`exp01_dual_die_lossless`** | 阶段 1 (WIP) | 同卡双 Die SIO 零 Offload 常驻 HBM + `FRACTAL_NZ` + Ulysses SP=2 (`BNSD` 无 Mask FA) + BF16 EP=2 零同步 MoE + 裁剪 Qwen3-VL + 宽度分片 BF16 VAE & BT.601 YUV420p | Die `8` (`52,944 MB` / `51.70 GiB`), Die `9` (`45,036 MB` / `43.98 GiB`) | `39.667s` / `39.637s` / `40.129s` | **`39.811 s`** (**3.84×**) | `83.36 / 50.53 / 76.80` | **`-3.59%`** (未过 `<1%` 门禁) | 阶段快照 (`v1-a3-wip-39s`，待修 VBench 掉点) |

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

---

### `exp01_dual_die_lossless` — A3 双 Die SIO 零 Offload 底座（阶段 1 快照 WIP）

1. **改动点与开关**：
   - 独立实现 [LingBot-Video/](../LingBot-Video/) 完整推理服务（`start.sh`、`inference.py`、`src/{npu_ops,scheduler,text_encoder,dit_model,vae_sharded,video_encode,pipeline}.py`），未改动 `/vllm-workspace/vllm-omni`。
   - 开启同卡双 Die SIO（`ASCEND_RT_VISIBLE_DEVICES=8,9`）、`allow_internal_format=True` + `FRACTAL_NZ`、Ulysses SP=2 + `BNSD` 无 Mask `npu_fusion_attention`、BF16 EP=2 零同步 MoE（`npu_moe_gating_top_k` + `npu_moe_init_routing_v2` + `npu_grouped_matmul` + `npu_swiglu` + `npu_moe_token_unpermute`）、Rank 0 裁剪 `Qwen3VLModel`、双 Die 宽度分片 BF16 Wan 3D VAE（1px Halo P2P + BT.601 YUV420p）+ 多线程 PyAV `libx264`。
2. **显存占用**：
   - 连续 15 次官方 `3×5` 压测峰值 HBM：Die `8` **`52,944 MB` (`51.70 GiB`)**，Die `9` **`45,036 MB` (`43.98 GiB`)**，均稳低于 `58 GiB` 上限且无显存泄漏。
3. **HTTP E2E 时延与分段耗时**：
   - 正式 `3×5`（Die `8,9` `:8199`，`15/15` 全部通过 PyAV `832×480×121 @ 24fps` + `ftyp` 校验）：
     - `example_1`：**`39.667 s`**（`46.444 / 39.648 / 39.597 / 39.656 / 39.748`）
     - `example_2`：**`39.637 s`**（`39.601 / 39.609 / 39.611 / 39.635 / 39.666`）
     - `example_3`：**`40.129 s`**（`40.114 / 40.124 / 40.118 / 40.132 / 40.138`）
     - **三例等权总均值**：**`39.811 s`**（相比阶段 0 `153.014 s` 提速 **`3.84×`**）
   - 稳态分段耗时：Text `0.07–0.09 s` / DiT `36.1–36.6 s` / VAE+YUV `3.12 s` / MP4 `0.24–0.28 s`。
4. **标准 16 维 `VBench-1.0-mini`（AISBench `6af96010`，Die `12`）**：
   - `vbench_quality`: **`83.36`**（vs `86.02`，`-2.66`）
   - `vbench_semantic`: **`50.53`**（vs `54.21`，`-3.68`）
   - `vbench_total`: **`76.80`**（vs `79.66`，**降幅 `-3.59%`**，未通过 `< 1%` 硬门禁）
   - 跌幅最大子维度：`multiple_objects` (`100.00 → 6.25`)、`aesthetic_quality` (`53.52 → 44.73`)、`imaging_quality` (`73.43 → 65.81`)。
5. **落盘文件**：
   - [LingBot-Video/](../LingBot-Video/) · [results.csv](exp01_dual_die_lossless/bench_3x5/results.csv) · [requests.csv](exp01_dual_die_lossless/bench_3x5/requests.csv) · [summary.json](exp01_dual_die_lossless/bench_3x5/summary.json) · [server.log](exp01_dual_die_lossless/server.log) · [npu_smi_snapshot.txt](exp01_dual_die_lossless/npu_smi_snapshot.txt) · [vbench_16dim.json](exp01_dual_die_lossless/vbench_16dim.json)
6. **结论与下一步**：
   - 性能（`39.811 s`）与显存（`51.70 / 43.98 GiB`）已完全达标，现已整理为完整交付包并本地 commit（tag `v1-a3-wip-39s`）。下一步立即排查并修复 `text_encoder.py` JSON prompt 解包及 48 层 DiT 单步数值对齐问题，将 16 维 `vbench_total` 拉回 `≥ 79.26`（降幅 `< 0.5%`）后再冻结保底提交版 `v1-a3-lossless-submit`。

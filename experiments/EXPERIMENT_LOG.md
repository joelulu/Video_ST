# Video_ST · Ascend A3 实验账本

> 硬件环境：8 × Ascend 910 A3 (`9382`, 每卡双 Die, 64 GiB HBM/Die)，镜像 `quay.io/ascend/vllm-omni:v0.34.0-a3`（CANN `9.3.0`, `torch 2.10.0`, `torch_npu 2.10.0.post7`, `vllm_omni 0.34.0+npu`）。
> 模型与规格：`robbyant/lingbot-video-moe-dmd-30b-a3b`（8 步 `DMDStudentScheduler`, `832×480`, `121` 帧, `24 fps`, `guidance_scale=1.0`, `flow_shift=3.0`, `seed=42`）。

---

## 实验总表

| Exp ID | 阶段 | 核心配置与开关 | 绑卡与峰值 HBM | `example_1 / 2 / 3` (后3次均值) | 三例均值 (E2E) | 16 维 VBench (`Q / S / Total`) | 相对 Anchor 降幅 | 状态 / Git Tag |
| :--- | :--- | :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| **`exp00_bf16_anchor`** | 阶段 0 | 官方 BF16 + `DMDStudentScheduler` + 实数 `int64` RoPE + Layerwise Offload (`pin_memory=false`) + VAE tiling/slicing | Die `8` (`44,760 MB` / `43.71 GiB`) | `151.517s` / `152.236s` / `155.288s` | **`153.014 s`** | `86.02 / 54.21 / 79.66` | `0.00%` (Anchor) | 主线基线 (`v0-a3-bf16-anchor`) |
| **`exp01_dual_die_lossless`** | **`V1.0`** (初版) | 同卡双 Die SIO 零 Offload + `FRACTAL_NZ` + Ulysses SP=2 + BF16 EP=2 + 裁剪 Qwen3-VL + 宽度分片 BF16 VAE | Die `8` (`52,944 MB` / `51.70 GiB`), Die `9` (`45,036 MB` / `43.98 GiB`) | `39.667s` / `39.637s` / `40.129s` | **`39.811 s`** (**3.84×**) | `83.36 / 50.53 / 76.80` | `-3.59%` | 历史快照 (`v1-a3-wip-39s`) |
| **`exp01_v1_lossless_final`** | **`V1.1`** (终版) | 修复 JSON 原始字符串透传 + BF16 `sigma` 时间步对齐 + 恢复精简 BF16 MoE combine | Die `8` (`52,901 MB` / `51.66 GiB`), Die `9` (`45,077 MB` / `44.02 GiB`) | `40.106s` / `40.216s` / `40.906s` | **`40.409 s`** (**3.79×**) | **`85.66 / 44.54 / 77.44`** | `-2.79%` (`Q` 仅 **`-0.42%`**) | **Stage 1 高保真标尺 PASS** |
| **`exp02_v1_a3_ref`** | 阶段 1.5 (参考对比) | `V1_A3_ref` 默认 `w7_hybrid12_hyper_rf95`（12L BF16 + 36L W8A8 + `RF95` + `hyper` Taylor 缓存） | Die `10` (`58,529 MB` / `57.16 GiB`), Die `11` (`50,715 MB` / `49.53 GiB`) | `15.270s` / `15.386s` / `15.755s` | **`15.470 s`** (**9.89×**) | **`75.94 / 41.40 / 69.03`** (`color` 崩溃) | **`-13.34%`** (`Q` **`-11.71%`**) | **画质 `PSNR=13.16 dB` FAIL，转单变量消融** |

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

### `exp01_dual_die_lossless` (`V1.0`) — A3 双 Die SIO 零 Offload 底座（初版快照 WIP）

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
   - 性能（`39.811 s`）与显存（`51.70 / 43.98 GiB`）已完全达标，后续已完成 `text_encoder.py` 原始 JSON 透传与 `pipeline.py` timestep 对齐修复，并回退 BF16 MoE combine，见 `exp01_v1_lossless_final`。

---

### `exp01_v1_lossless_final` (`V1.1`) — Stage 1 最终精简 BF16 底座（高保真无损标尺）

1. **改动点**：保持同卡双 Die SIO 零 Offload + BF16 EP=2 + Ulysses SP=2；保留 `text_encoder.py` 原始 JSON 字符串透传与 `pipeline.py` BF16 `sigma` 时间步对齐，恢复精简 BF16 MoE combine（释放 ~5 GiB HBM）。
2. **显存与 E2E**：`Die 8` 峰值 `52,901 MB` (`51.66 GiB`)，`Die 9` 峰值 `45,077 MB` (`44.02 GiB`)；`3×5`（`seed=42`，`15/15`）均值 **`40.409 s`**（`example_1=40.106s / example_2=40.216s / example_3=40.906s`，`3.79×`）。
3. **11 条 16 维 AISBench VBench**：**`vbench_quality = 85.66`**（vs `86.02`，仅 `-0.42%`）、`vbench_semantic = 44.54`、`vbench_total = 77.44`（16/16 维全部正常完成；`imaging_quality=74.47`、`dynamic_degree=100.00`、`aesthetic_quality=50.20`）。
4. **落盘文件**：[summary.json](exp01_v1_lossless_final/bench_3x5/summary.json) · [vbench_16dim.json](exp01_v1_lossless_final/vbench_16dim.json) · [npu_smi_snapshot.txt](exp01_v1_lossless_final/npu_smi_snapshot.txt)

---

### `exp02_v1_a3_ref` — 参考方案 `V1_A3_ref` (`w7_hybrid12_hyper_rf95`) 同口径摸底

1. **配置**：`Die 10,11 :8200`（`12L BF16 EP=2 + 36L W8A8 Superfused + MindIE-SD rf_v2 RF95 + hyper Taylor Cache + SP2 YUV VAE`）。
2. **显存与 E2E**：`Die 10` 峰值 `58,529 MB` (`57.16 GiB`)，`Die 11` 峰值 `50,715 MB` (`49.53 GiB`)；`3×5`（`seed=42`，`15/15`）均值 **`15.470 s`**（`example_1=15.270s / example_2=15.386s / example_3=15.755s`，`9.89×`）。
3. **Tier 1 有参画质对拍（vs `V1.1`）**：**`PSNR = 13.163 dB`**（`13.36 / 13.45 / 12.68`）、**`SSIM = 0.40467`**（**FAIL**）；三例均呈严重偏灰低对比度、泛糊，`example_3` 出现多余手柄伪影。
4. **11 条 16 维 AISBench VBench**：**`vbench_quality = 75.94`**（vs `86.02`，**`-11.71%`**）、`vbench_semantic = 41.40`、**`vbench_total = 69.03`**（**`-13.34%` FAIL**）；其中 **`dynamic_degree` 跌至 `0.00`**、`subject_consistency` 跌至 `85.83`，**`vbench_color` 触发 `ZeroDivisionError`**。
5. **落盘文件**：[summary.json](exp02_v1_a3_ref/bench_3x5/summary.json) · [tier1_summary.json](exp02_v1_a3_ref/tier1_vs_v1/tier1_summary.json) · [contact_example_1.png](exp02_v1_a3_ref/tier1_vs_v1/contact_example_1.png) · [vbench_16dim.json](exp02_v1_a3_ref/vbench_16dim.json)

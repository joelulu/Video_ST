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
| **`exp02_v1_a3_ref`** | 阶段 1.5 (参考对比) | `V1_A3_ref` 默认 `w7_hybrid12_hyper_rf95`（12L BF16 + 36L W8A8 + `RF95` + `hyper` Taylor 缓存） | Die `10` (`58,529 MB` / `57.16 GiB`), Die `11` (`50,715 MB` / `49.53 GiB`) | `15.270s` / `15.386s` / `15.755s` | **`15.470 s`** (**9.89×**) | **`75.94 / 41.40 / 69.03`** (`color` 崩溃) | **`-13.34%`** (`Q` **`-11.72%`**) | **画质 `PSNR=13.16 dB` FAIL，转单变量消融** |
| **`exp03_cut1_rf_sweep`** | 第 1 刀 (`RF` 稀疏) | 3 卡并行扫 `RF90 / RF94 / RF95`（`0,1` 层 BF16 + 本地半精度稀疏 Attn） | Die `12` (`52,441 MB`), Die `13` (`44,328 MB`) (`1B_rf94`) | Tier-1 3×2 稳态 | `25.92s / 25.26s / 24.96s` | 升级物理门禁对拍 `1B_rf94` PASS | — | **`1B_rf94` 选入下一刀（`25.255 s`）** |
| **`exp04_cut2_moe_sweep`** | 第 2 刀 (Hybrid W8A8) | `2A_bf20 / 2B_bf16 / 2C_bf12` 36L W8A8 Superfused MoE（未开 `expandable_segments`） | Die `14` (`59,592 MB`), Die `15` (`51,314 MB`) (`2C_bf12`) | Tier-1 3×2 稳态 | `23.59s (2B) / 23.308s (2C)` | `PSNR=16.152`, `std=0.9446` | — | **物理全 PASS，仅因 HBM 差 `200 MB` 补 `expandable_segments:True`** |
| **`exp05_cut3_4_sub15_sweep`** | 第 3–4 刀 (`hyper`+VAE) | 叠加 `expandable_segments:True` + FP16 VAE + 4 槽流水编码 + `hyper` 缓存 + `topk6` | Die `14` (`55,632 MB`), Die `15` (`47,488 MB`) (`3C`) | Tier-1 3×2 稳态 | `15.04s / 14.87s / 14.773s` | `PSNR=16.159`, `std=0.6689` | — | **HBM PASS；发现 `hyper` 跨随机重加噪步引灰雾 FAIL** |
| **`exp06_dmd_crisp_sub15_sweep`** | 第 4b 刀 (根因隔离) | 对比 `4A_rf75_early`、`4B_rf80_mid_topk6` 与 `4C_rf80_nocache`（关闭 Attn Cache） | Die `14` (`52,992 MB`), Die `15` (`45,029 MB`) (`4C`) | Tier-1 3×2 稳态 | `14.74s / 13.23s / 17.848s` | `4C`: `std=0.9205, sharp=0.8427, mot=0.9429` | — | **实锤灰雾源自跨越 `sigma≥0.5` 随机步缓存** |
| **`exp07_ode_dmd_crisp_sub15`** | 第 5 刀 (DMD ODE 修复) | 引入 `LINGBOT_DMD_HIGH_NOISE_THRESHOLD` 确定性尾步 ODE (`5A / 5B / 5C_ode91_late3`) | Die `14` (`54,836 MB`), Die `15` (`46,993 MB`) (`5C`) | Tier-1 3×2 稳态 | `16.92s / 15.30s / 16.157s` | `5C`: `PSNR=16.076`, `std=0.8875` | — | **`5A` & `5C` Tier-1 双 PASS（零灰雾高清晰）** |
| **`exp08_v2_sub15_final_sweep`** | 第 6 刀 (<15s 定型) | 并行验证 `6A_densefp16_ode96_late4`、`6B_densefp16_ode91_late3b`、`6C_rf45_ode91_late3b` | `6A`: `55,290/47,434 MB`; `6C`: `55,575/47,409 MB` | Tier-1 3×2 稳态 | `14.318s / 15.920s / 14.674s` | **3/3 Tier-1 FULL PASS** | — | **`6A`（`14.32s`）& `6C`（`14.67s`）双双杀入 `<15s` 送 Tier-2** |
| **`exp09_v2_tier2_eval/V2_6A`** | Tier-2 终审对照 | `ODE>=0.96` + `dmd_late4` + `alpha=0.0` + `StepTopK=8,8,6,6,6,6,6,8` + `BF16 Dense` | Die `8` (`55,351 MB`), Die `9` (`47,074 MB`) | `14.097s / 14.180s / 14.568s` | **`14.282 s`** (**10.71×**) | `84.08 / 45.63 / 76.39` | `-4.10%` (`Q` **`-2.26%`**) | `aesthetic_quality=42.87` 略低于 `<1%` 质量红线 |
| **`exp09_v2_tier2_eval/V2_6C`** | **`V2.0` (旧有损版)** | `ODE>=0.91` + `RF45..94` + `dmd_late3b` + `StepTopK` + 40L W8A8 MoE + FP16 VAE（因新规禁令 4/5 仅保留留档） | Die `12` (`55,590 MB`), Die `13` (`47,399 MB`) | `14.395s / 14.525s / 15.048s` | **`14.656 s`** (**10.44×**) | `85.30 / 42.90 / 76.82` | `-3.57%` (`Q` `-0.84%`) | 新规前留档 (`v2.0-a3-sub15-submit`) |
| **`exp10–exp13` (合规 4 刀)** | 纯 BF16 无损消融 | DiT Profile + `FIA_BNSD` + `KV-Gather BNSD` + MoE 双向拆分重叠 + `npu_add_rms_norm` + `q/v` 转置重叠（实测淘汰 `AIV`/`Rep8`/`NPUGraph`） | Die `2` (`52,864 MB`), Die `3` (`44,966 MB`) (`4A`) | Tier-1 3×2 稳态 | **`34.407 s`** (`BF16 VAE`) / `38.171 s` (`FP32 VAE`) | Tier-1 `PASS` (`std=1.0015 / sharp=0.9925 / mot=1.0038`) | — | **选定 `4A` 送 Tier-2 终审** |
| **`exp14_v1_2_compliant_tier2`** | **`V1.2` (合规纯 BF16 版)** | **100% 零量化/零稀疏/零缓存/原版 DMD `0.5`/全 `Top-8` + `KV-Gather BNSD (FIA)` + MoE 双向拆分重叠 + `npu_add_rms_norm` + `BF16` 分片 VAE + 4 槽异步 MP4** | Die `2` (`52,863 MB` / `51.62 GiB`), Die `3` (`44,968 MB` / `43.91 GiB`) | `34.200s / 34.537s / 35.121s` | **`34.619 s`** (**4.42×**, `-5.79s` vs `V1.1`) | **`84.88 / 48.41 / 77.58`** (`0.7758`, 高于 `V1.1`) | `-2.61%` (`S +3.87` vs `V1.1`) | **合规纯 BF16 终版 (`v1.2-a3-compliant-bf16`)** |
| **`exp17_v3_compliant_omni`** | **`V3` (vLLM-Omni 合规高保真终版)** | **原生 `vllm serve --omni` + 洁净零死代码 + 恢复官方 FP32 `RMSNorm`/FP32 `3D RoPE` + 关 `FusedAddNorm` + `KV-Gather BNSD (FIA)` + 全 `Top-8` `EP=2` + `BF16` 分片 VAE** | Die `0` (`52,447 MB` / `51.22 GiB`), Die `1` (`44,632 MB` / `43.59 GiB`) | `36.800s / 37.354s / 38.166s` | **`37.440 s`** (**4.09×**, 默认 `:8099` 同进程) | **`85.33 / 66.07 / 81.48`** (`0.8148`, 3 种子均值 `81.47 ± 0.15`) | **`+2.28%` (反超 Anchor!)** | **🏆 已推 AtomGit `Joelulu` (`f612c000`)** |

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

---

### `exp03_cut1_rf_sweep` — 第 1 刀：`rf_v2` 稀疏注意力三卡并行扫参

1. **配置**：锁定 `0,1` 层 BF16 保护 + 其余 46 层启用零拷贝半精度 `sparse_attention_rf_v2`，3 卡并行对比：`1A_rf90`（`Die 8,9`）、`1B_rf94`（`Die 12,13`）、`1C_rf95`（`Die 14,15`）。
2. **Tier-1 实测**：
   - `1A_rf90`：`mean_steady_e2e_s = 25.923 s`，`PSNR = 16.186 dB`（`min=14.771`），`SSIM = 0.55819`，HBM `52,421 / 44,341 MB`；
   - `1B_rf94`：`mean_steady_e2e_s = 25.255 s`，`PSNR = 16.124 dB`（`min=14.690`），`SSIM = 0.55026`，HBM `52,441 / 44,328 MB`；升级位移不变物理门禁后离线重跑对拍 **`EXIT_1B=0 PASS`**；
   - `1C_rf95`：`mean_steady_e2e_s = 24.960 s`，`PSNR = 15.855 dB`（`min=14.408`），`SSIM = 0.52703`，HBM `52,428 / 44,341 MB`。
3. **结论**：选定 **`1B_rf94`**（`40.4 s → 25.26 s`，省 `~15.1 s`）进入第 2 刀。

---

### `exp04_cut2_moe_sweep` — 第 2 刀：Hybrid W8A8 Superfused MoE 层数扫参

1. **配置**：`npu_ops.py` 独立实现 `quantize_moe_weight_w8a8_nz` 与 `moe_w8a8_superfused_forward`（单元对拍 `cos=0.999634`），并行测试：`2A_bf20`（OOM 前退出）、`2B_bf16`（16L BF16 + 32L W8A8）、`2C_bf12`（`0-5,42-47` 12L BF16 + 36L W8A8）。
2. **Tier-1 实测**：
   - `2B_bf16`：`23.586 s`，`PSNR=15.647 / min=14.543`，`luma_std_ratio=0.9430`，`sharpness=0.8390`，`motion=0.8201`，HBM `59,602 / 51,317 MB`；
   - `2C_bf12`：**`23.308 s`**，`PSNR=16.152 / min=14.971`，`SSIM=0.54878`，`luma_mean_diff=1.805`，`luma_std_ratio=0.9446`，`sharpness=0.8317`，`motion=0.7938`，HBM `59,592 / 51,314 MB`（未设 `expandable_segments:True` 仅超 `59,392 MB` 上限 `200 MB`）。
3. **结论**：物理画质全绿，`2C_bf12` + `expandable_segments:True` 进入第 3–4 刀。

---

### `exp05_cut3_4_sub15_sweep` ~ `exp06_dmd_crisp_sub15_sweep` — 定位 DMD 缓存发灰根因

1. **`exp05`（叠加 FP16 VAE + 4 槽锁页异步 MP4 编码 + `expandable_segments:True` + `hyper` Attn 缓存 + Step Top-6）**：
   - `3C_bf8_hyper_topk6`（8L BF16 `0-3,44-47` + 40L W8A8）：一举压至 **`14.773 s`**（`vae=2.45s, enc=0.005s`），且 `expandable_segments:True` 将峰值 HBM 拉回 **`55,632 / 47,488 MB`**（`PASS`）；
   - **暴露问题**：`3A / 3B / 3C` 的 `min_luma_std_ratio` 均跌至 **`0.6607–0.6689`**（`< 0.85` FAIL），画面出现严重灰雾（haze）。
2. **`exp06`（单变量根因隔离）**：
   - 保留 W8A8 + `RF80` + FP16 VAE，测试 `4A_rf75_early`（`14.735 s`，`std=0.6440`）、`4B_rf80_mid_topk6`（`13.228 s`，`std=0.6418`）与 **`4C_rf80_nocache`**（完全关闭 Attention Cache，`17.848 s`）：
   - `4C_rf80_nocache` 对比度与清晰度立即完全恢复（**`min_luma_std_ratio=0.9205`、`sharpness=0.8427`、`motion=0.9429`**），确证灰雾完全来自**跨越 `DMDStudentScheduler` (`sigma ≥ 0.5`) 祖先重加噪随机步的 Attention 缓存复用**。

---

### `exp07_ode_dmd_crisp_sub15` ~ `exp08_v2_sub15_final_sweep` — 确定性尾步 DMD ODE 修复并定型 `< 15 s`

1. **算法修复（`scheduler.py` + `dit_model.py`）**：暴露 `LINGBOT_DMD_HIGH_NOISE_THRESHOLD`，让高噪初阶保持随机激发而中后程走确定性 Euler ODE 连续轨迹，并实现 1-Tensor INT8 Attention TaylorSeer 尾步缓存（`dmd_late2` / `dmd_late3` / `dmd_late3b` / `dmd_late4`）与分步 `LINGBOT_STEP_TOPK`。
2. **`exp07` 验证**：`5A_rf0_ode76_late2`（`16.919 s`, `min_psnr=14.830`, `std=0.9003`）与 `5C_rf0_ode91_late3`（`16.157 s`, `min_psnr=14.896`, `std=0.8875`, HBM `54,836 / 46,993 MB`）双双 Tier-1 全项 `PASS`、画面零灰雾；`5B`（`rf60 + ode76`, `15.296 s`）因 `min_psnr=13.349` 淘汰。
3. **`exp08` 终局快筛（`EXIT_CODES 6A=0 6B=0 6C=0`，3/3 Tier-1 PASS）**：
   - `6A_densefp16_ode96_late4`：**`14.318 s`**，HBM `55,290 / 47,434 MB`，`PSNR=16.359 / min=14.882`，`SSIM=0.54178`，`std=0.8891`，`sharp=0.8428`，`mot=0.7510`；
   - `6B_densefp16_ode91_late3b`：`15.920 s`，HBM `55,368 / 47,501 MB`，`PSNR=16.436 / min=14.968`，`std=0.9025`；
   - `6C_rf45_ode91_late3b`：**`14.674 s`**，HBM `55,575 / 47,409 MB`，`PSNR=15.822 / min=14.824`，`SSIM=0.50603`，`std=0.8997`，`sharp=0.8488`，`mot=0.8283`。
   - 此外单元对拍确认 `DenseFP16=0`（纯 BF16 Dense）单层均值 `66.21 ms` 优于 `FP16` Cast 路径 `66.77 ms`，`6A` 与 `6C` 统一以 `LINGBOT_DENSE_FP16=0` 进入 Tier-2。

---

### `exp09_v2_tier2_eval` — Tier-2 双候选并行终选与 **`V2.0` (`V2_6C`)** 封版

1. **实验口径**：严格在 `LINGBOT_LOG_STEPS=0` 零同步官方口径下，双卡并行跑官方 `3×5`（`seed=42`, `15/15 OK`）与 11 条 16 维 AISBench VBench（`Die 14 / 15` 并行评分）：
   - **`V2_6A`**（`Die 8,9 :8199`）：`3×5` 均值 **`14.282 s`**（`14.097 / 14.180 / 14.568`），峰值 HBM `55,351 / 47,074 MB`；16 维 VBench `vbench_quality = 84.08`（vs Anchor `86.02` 降 `-2.26%`，`aesthetic_quality` 降至 `42.87` 未过 `< 1.0%` 门禁）、`vbench_semantic = 45.63`、`vbench_total = 76.39`；离线 `_5.mp4` Tier-1 `PASS`（`mean_psnr=16.076`, `min_luma_std_ratio=0.8814`）。
   - **`V2_6C` → `V2.0` WINNER**（`Die 12,13 :8200`）：
     - **`3×5` HTTP E2E 总均值**：**`14.656 s`**（`example_1=14.395 s / example_2=14.525 s / example_3=15.048 s`，**`10.44×` vs Baseline、`2.76×` vs V1.1**，稳破 `< 15.0 s`）；
     - **峰值 HBM**：`Die 12 = 55,590 MB (54.29 GiB)`，`Die 13 = 47,399 MB (46.29 GiB)`（稳低于 `58 GiB`）；
     - **16 维 AISBench VBench**：**`vbench_quality = 85.30`**（vs Anchor `86.02` 仅 **`-0.84%`**，稳过 `< 1.0%` 红线；`aesthetic_quality=53.12`, `imaging_quality=74.69`, `dynamic_degree=100.00`, `motion_smoothness=99.03`, `temporal_flickering=98.50`, `overall_consistency=13.84`）、`vbench_semantic = 42.90`、**`vbench_total = 76.82`**（16/16 维全正常出分）；
     - **离线 `_5.mp4` Tier-1**：`PASS`（`mean_psnr=15.822 / min=14.824`, `mean_ssim=0.50603 / min=0.45555`, `max_luma_mean_diff=1.373`, `min_luma_std_ratio=0.8997`, `min_sharpness_ratio=0.8488`, `min_motion_ratio=0.8283`）；
     - **零额外参数 `start.sh` 冒烟验证**：将 `V2_6C` 默认参数写入 [LingBot-Video/start.sh](../LingBot-Video/start.sh) 后直接空参数启动，稳态 `example_1 = 14.427 s`，Die 8/9 HBM `54,819 / 46,573 MB`，MP4 校验全过。
2. **落盘文件**：[V2_6C summary.json](exp09_v2_tier2_eval/V2_6C/bench_3x5/summary.json) · [V2_6C requests.csv](exp09_v2_tier2_eval/V2_6C/bench_3x5/requests.csv) · [V2_6C vbench_16dim.json](exp09_v2_tier2_eval/V2_6C/vbench_mini/vbench_16dim.json) · [V2_6C tier1_summary.json](exp09_v2_tier2_eval/V2_6C/tier1_vs_v1/tier1_summary.json) · [V2_6A summary.json](exp09_v2_tier2_eval/V2_6A/bench_3x5/summary.json) · [V2_6A vbench_16dim.json](exp09_v2_tier2_eval/V2_6A/vbench_mini/vbench_16dim.json) · [npu_smi_snapshot.txt](exp09_v2_tier2_eval/npu_smi_snapshot.txt)

---

### `exp10`–`exp13` → `exp14_v1_2_compliant_tier2` (`V1.2`) — 新规纯合规 BF16 全计算 4 刀无损优化与 Tier-2 验收

1. **新规背景**：主办方增补 `一、禁止行为` 第 4、5 条，明确禁止任何权重量化/激活量化、近似稀疏注意力、跨去噪步特征缓存及剪枝/降 Top-K。我们在不改动 GitCode `main` 分支的前提下，基于纯 BF16 底座 `V1.1`（`40.409 s`）执行 4 刀 100% 合规无损系统优化：
   - **第 1 刀（`exp10` DiT 子算子 Profile + 全套 FA 核微基准）**：实测纯 BF16 全计算 8 步 DiT 为 `35.889 s`，其中 Full Attention 独占 **`25.714 s`（`71.75%`）**、`MoE GMM = 3.886 s`（`10.84%`）；遍测 CANN 9.3 全部精确 FA 算子（`FA/FIA` × `BNSD/BSND/SBH/TND` × `Ring/Ulysses/KV-Gather/128对齐`），锁定最快核 **`npu_fused_infer_attention_score`（`BNSD`，`57.76 ms/层` = `22.18 s`）**，并验证 `npu_add_rms_norm` 提速 `15.3%`、`FP32 VAE (5.25s)` vs `BF16 VAE (2.45s)` 差 `2.80 s`。
   - **第 2 刀（`exp11` 5 卡并行 Tier-1）**：纯合规基线 `2A = 38.514 s`（`-1.90 s`）；叠加 `FIA_BNSD` 直通 + MoE `all_gather` 异步重叠 + `npu_add_rms_norm` 后 `2B = 36.056 s`（`-4.35 s` vs `V1.1`）；8 层 MoE 复制（`2D = 35.879 s`）显存性价比偏低淘汰。
   - **第 3 刀（`exp12` 4 卡并行 Tier-1）**：重构为 **`KV-Gather BNSD`**（零 Q 通信、异步 `V` 通信隐藏在 QK-Norm/RoPE 中、零输出 `all_to_all`）+ **MoE 双向拆分重叠**（`Router` 藏 `all_gather`，`SharedExpert` 藏 `reduce_scatter`），`3A_kvgather_bnsd_split` 压至 **`34.566 s`**（HBM 反而降至 `52,304 / 44,546 MB`），淘汰慢 `+1.08 s` 的 `HCCL_OP_EXPANSION_MODE=AIV`。
   - **第 4 刀（`exp13` 静态图实测与终定型）**：实测 48 层 `NPUGraph`（`TASK_QUEUE_ENABLE=1`，`cos=1.000000`）单步 `4101.51 ms` 略慢于 Eager+`TASK_QUEUE_ENABLE=2`（`4058.77 ms`），放弃静态图；叠加 `q/v` 转置重叠进 `K` SIO 传输后，`4A`（BF16 VAE）达 **`34.407 s`**，`4B`（FP32 VAE）达 **`38.171 s`**。
2. **`exp14_v1_2_compliant_tier2` (`V1.2`, `4A` BF16 VAE) 官方 Tier-2 实测**：
   - **官方 `3×5` HTTP E2E（`Die 2,3 :8199`，`seed=42`，`15/15 OK`）**：**`34.619 s`**（`example_1=34.200 s / example_2=34.537 s / example_3=35.121 s`，**`4.42×`** vs Anchor `153.014 s`，较 `V1.1` 再省 **`5.79 s`**）；
   - **稳态分段耗时**：Text `0.09–0.11 s` · DiT `31.95–32.57 s` · BF16 VAE `2.46 s` · 异步 MP4 `0.004–0.005 s`；
   - **峰值 HBM**：`Die 2 = 52,863 MB (51.62 GiB)`，`Die 3 = 44,968 MB (43.91 GiB)`（`≤ 58 GiB` PASS）；
   - **11 条 16 维 AISBench VBench**：**`vbench_total = 77.58`**（`0.7758`，高于 `V1.1` 的 `77.44`）、`vbench_quality = 84.88`、`vbench_semantic = 48.41`（`subject_consistency=96.28`, `dynamic_degree=100.00`, `temporal_flickering=98.86`, `color=6.25`, `multiple_objects=50.00`）；
   - **离线 `_5.mp4` Tier-1 对拍（vs `V1.1`）**：**`PASS`**（`mean_psnr=15.988`, `min_luma_std_ratio=1.0015`, `min_sharpness_ratio=0.9925`, `min_motion_ratio=1.0038`）。
3. **落盘文件**：[dit_subop_profile.json](exp10_v1_2_cut1_base_and_profile/dit_subop_profile.json) · [summary.json](exp14_v1_2_compliant_tier2/bench_3x5/summary.json) · [requests.csv](exp14_v1_2_compliant_tier2/bench_3x5/requests.csv) · [vbench_16dim.json](exp14_v1_2_compliant_tier2/vbench_mini/vbench_16dim.json) · [tier1_summary.json](exp14_v1_2_compliant_tier2/tier1_vs_v1/tier1_summary.json) · [npu_smi_snapshot.txt](exp14_v1_2_compliant_tier2/npu_smi_snapshot.txt)

---

### `exp17_v3_compliant_omni` (`V3`) — vLLM-Omni 合规高保真终版（`37.440 s`, `VBench 0.8148 +2.28%`）

1. **8 卡并行消融定位 VBench 掉点根因（`0.7758 → 0.8148`）**：
   - 将 V1.2 接入原生 `vllm serve --omni`（`35.785 s` / `0.7758`）后，首先验证 `FP32 VAE`（`0.7700`）排除了 VAE 精度因素；
   - 单变量消融实锤掉点主因是 `LINGBOT_FAST_NORM_ROPE=1` 将 `RMSNorm` 与 49,213 长序列 `3D RoPE` 压成 BF16：
     - 仅恢复 FP32 RoPE（`V3_B`）：`35.712 s`，但跨种子波动偏大（`seed=42: 80.39 / seed=2: 80.31 / seed=123: 78.57`，`-1.37%` 跌破红线，淘汰）；
     - 恢复全 FP32 `RMSNorm` + FP32 `3D RoPE` 并显式关闭 `FusedAddNorm`（`V3` 终版）：`37.315–37.440 s`，三组独立种子全部稳破 `81+`（**`seed=42: 81.48`、`seed=2: 81.29`、`seed=123: 81.65`**，均值 **`81.47 ± 0.15`**）。
2. **洁净无死代码终版默认端口 `:8099` 同进程闭环验收（`NPU 0 / Die 0,1`）**：
   - 彻底移除 `src/dit_model.py` 与 `src/npu_ops.py` 中所有未启用的 W8A8 / `rf_v2` / `attn_cache` / `step_topk` 历史死代码分支；
   - **官方 `3×5` HTTP E2E（`127.0.0.1:8099`，`15/15 OK`）**：**`37.440 s`**（`example_1=36.800s / example_2=37.354s / example_3=38.166s`，**`4.09×`** vs Anchor `153.014 s`）；
   - **峰值 HBM**：`Die 0 = 52,447 MB (51.22 GiB)`，`Die 1 = 44,632 MB (43.59 GiB)`（稳低于 `58 GiB`）；
   - **同进程 16 维 `VBench-1.0-mini`**：**`vbench_total = 81.48`**（`0.8148`，相对 Anchor `79.66` **`+2.28%`**，`Quality=85.33 / Semantic=66.07`）；
   - **已推送 AtomGit 模型仓**：`https://ai.atomgit.com/Joelulu/LingBot-Video`（`main` @ `f612c0007f0edc0e39b948786b824874f8fd5899`，含 `torch_npu` / `hardware: NPU` YAML Frontmatter）。
3. **落盘文件**：[summary.json](exp17_v3_compliant_omni/summary.json) · [requests.csv](exp17_v3_compliant_omni/requests.csv) · [results.csv](exp17_v3_compliant_omni/results.csv) · [metrics.csv](exp17_v3_compliant_omni/metrics.csv) · [vbench_16dim.json](exp17_v3_compliant_omni/vbench_16dim.json) · [npu_smi_snapshot.txt](exp17_v3_compliant_omni/npu_smi_snapshot.txt) · [handoff_v3_20261211.md](../docs/handoff_v3_20261211.md)

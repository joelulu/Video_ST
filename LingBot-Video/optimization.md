# LingBot-Video Ascend A3 优化报告（V2.0 亚 15s 双 Die 高保真交付版）

## 1. 演进脉络与阶段基线（`153.014 s → 40.409 s → 14.656 s`）

- **阶段 0 官方 BF16 基线（单 Die `Die 8`）**：官方 `3×5` HTTP E2E 均值 **`153.014 s`**（峰值 HBM `44,760 MB` / `43.71 GiB`），其中 DiT 8 步占 `135.702 s`（`87.8%`）、VAE 占 `17.399 s`（`11.3%`）、Text Encoder `1.053 s`、MP4 封装 `0.393 s`。
- **阶段 1 `V1.1` 双 Die SIO 无损底座（`Die 8,9`）**：消除 PCIe offload 并完成算子与空间分片无损融合后，E2E 降至 **`40.409 s`**（`3.79×`，DiT `36.85 s` / VAE `3.12 s`），16 维 VBench `vbench_quality = 85.66`（相对 Anchor `86.02` 仅 `-0.42%`）。
- **参考对照 `V1_A3_ref`（`Die 10,11`）**：虽运行 `15.470 s`，但误用 `FlowUniPCMultistepScheduler`、BF16 文本编码与激进全步缓存，导致画质崩塌（`PSNR=13.163 dB`，`dynamic_degree=0.00`，`vbench_quality=75.94` 跌幅 `-11.72%`，`vbench_color` 崩溃）。
- **阶段 2 `V2.0` 亚 15s 高保真交付版（`Die 12,13`）**：在正确 `DMDStudentScheduler` 与无损文本编码底座上逐刀消融并定位 **DMD 随机重加噪导致 Attention 缓存发灰（luma contrast haze）的物理根因**，最终以 **`14.656 s`**（**`10.44×` vs Baseline、`2.76×` vs V1.1**）同时守住双 Die HBM **`54.29 / 46.29 GiB ≤ 58 GiB`** 与 `vbench_quality = 85.30`（仅 **`-0.84%`**）。

## 2. `V1.1 → V2.0` 五项关键升级

1. **Hybrid W8A8 Superfused MoE + 段可扩展显存管理**：
   - 边界 `{0–3, 44–47}` 8 层保持 BF16 `EP=2`（保护输入与末层细节表征），中间 `{4–43}` 共 **40 层**全面启用 `W8A8` Superfused MoE（预量化 `FRACTAL_NZ` 权重复制至双 Die 以消除 83% 跨 Die MoE `all_gather`/`reduce_scatter`）：`npu_moe_init_routing_v2(quant_mode=1)` + `npu_grouped_matmul_swiglu_quant` + `npu_grouped_matmul` + `npu_moe_token_unpermute`（纯单元对拍 `cos_sim = 0.99964`）；
   - 开启 `PYTORCH_NPU_ALLOC_CONF="expandable_segments:True"`，消除连续请求下的 NPU 显存碎片尖峰，将峰值 HBM 稳定压至 `55,590 / 47,399 MB`。
2. **Radial-Focal 阶梯稀疏注意力（`rf_v2`）**：
   - 首尾敏感层 `{0, 1}` 锁死 Dense BF16，其余 46 层启用零拷贝半精度局部切片 `sparse_attention_rf_v2`；
   - 分步稀疏调度 `[0.45, 0.88, 0.90, 0.92, 0.94, 0.95, 0.95, 0.94]`，兼顾首步轮廓构建与中后程长序列注意力大幅减算。
3. **关键算法洞察：确定性尾步 DMD ODE（`threshold=0.91`）+ 单张量 INT8 Attention TaylorSeer 缓存（`dmd_late3b`）**：
   - **根因定位**：原生 `DMDStudentScheduler` 在 `sigma ≥ 0.5`（Step 0–4）执行带随机高斯噪声的祖先重加噪（ancestral re-noising）；若跨越随机跳变步复用 Attention 缓存，会造成信号幅值抵消与画面灰雾退化（`luma_std_ratio` 跌破 `0.70`）；
   - **V2.0 方案**：将 `LINGBOT_DMD_HIGH_NOISE_THRESHOLD` 设为 `0.91`（保留 Step 0 最高噪步随机激发以维持动态自由度，Step 1–7 走确定性 ODE 连续轨迹），配合仅跳过尾段 3 步 `[2, 4, 6]` 非关键中后步计算、单张量 INT8 驻留及保守外推系数 `alpha = 0.15` 的 `dmd_late3b` 缓存策略，彻底消除发灰并保持高动态 (`dynamic_degree=100.00`) 与美学质感 (`aesthetic_quality=53.12`)。
4. **分步动态 MoE Top-K 调度（`8,8,8,6,6,6,6,8`）**：
   - 前三步构型步与最后精修步保持完整 `Top-8` 专家路由，中间定型四步（Step 3–6）降至 `Top-6` 路由，进一步削减 25% 专家计算量且零构图损失。
5. **系统热路径精简与异步流式解码编码（`enc = 0.005 s`）**：
   - 保持纯 BF16 密集线性层（实测较额外 FP16 转换更快），在热路径下使用原生 BF16 `npu_rms_norm` 与 `npu_rotary_mul`（`cos_sim ≥ 0.999996`）；
   - 双 Die 空间分片 `Wan 3D VAE` 切换至 `FP16` 并融合 `WanRMS_norm` / `WanUpsample`；结合 NPU 侧 BT.601 YUV420p 与 **4 槽锁页内存环形缓冲 + 独立 Copy Stream + 后台 PyAV `libx264 ultrafast` 线程**，将 MP4 封装与 D2H 拷贝几乎完全重叠在计算尾部（`enc ≈ 0.005 s`），同时保持 `LINGBOT_LOG_STEPS=0` 零额外设备同步；
   - **合规声明**：所有推理缓冲严格限定于单次请求生命周期内，在请求入口、VAE 前及 `finally` 彻底清空，**零跨请求 prompt / latent / attention / MP4 缓存或复用**。

## 3. 优化前后实测对比（Atlas 900 A3 真机，`seed=42`，`3×5` 官方口径）

| 指标 | Stage 0 BF16 基线（Die 8） | V1.1 无损交付版（Die 8,9） | **V2.0 亚 15s 高保真版（Die 12,13 SIO）** | 相对基线变化 |
| :--- | :---: | :---: | :---: | :---: |
| `example_1`（后 3 次均值） | `151.517 s` | `40.106 s` | **`14.395 s`** | **`10.53×`** |
| `example_2`（后 3 次均值） | `152.236 s` | `40.216 s` | **`14.525 s`** | **`10.48×`** |
| `example_3`（后 3 次均值） | `155.288 s` | `40.906 s` | **`15.048 s`** | **`10.32×`** |
| **三例等权总均值 (HTTP E2E)** | **`153.014 s`** | **`40.409 s`** | **`14.656 s`** (`15/15 OK`) | **`10.44×` (-90.4% / 2.76× vs V1.1)** |
| Text Encoder | `1.053 s` | `0.088 s` | **`0.089 s`** | **`~11.8×`** |
| DiT (8 steps) | `135.702 s` | `36.85 s` | **`12.10 s`** | **`11.21×`** |
| VAE Decode + YUV | `17.399 s` | `3.12 s` | **`2.45 s`** | **`7.10×`** |
| MP4 Encode（尾流重叠） | `0.393 s` | `0.27 s` | **`0.005 s`** | **`~78×`** |
| 峰值 HBM（上限 `≤ 58 GiB`） | `44,760 MB` (`43.71 GiB`) | `52,901 / 45,077 MB` | **`55,590 MB` (`54.29 GiB`) / `47,399 MB` (`46.29 GiB`)** | **稳低于 58 GiB** |

## 4. 精度与物理门禁验证（AISBench 标准 16 维 + Tier-1 画质门禁）

- **标准 16 维 `VBench-1.0-mini`（1% 子集 11 视频，AISBench `6af96010`，16/16 维全部正常出分）**：
  - `vbench_quality`：**`85.30`**（vs 基线 `86.02` 仅 **`-0.84%`**，稳过 `< 1.0%` 门禁；其中 `aesthetic_quality = 53.12`、`imaging_quality = 74.69`、`dynamic_degree = 100.00`、`motion_smoothness = 99.03`、`temporal_flickering = 98.50`、`overall_consistency = 13.84`）；
  - `vbench_semantic`：`42.90`；`vbench_total`：**`76.82`**（详见 [metrics.csv](metrics.csv) 与 [logs/vbench_16dim.json](logs/vbench_16dim.json)）。
- **离线 `_5.mp4` 有参画质对拍（vs `V1.1` 无损参考，3 例全部 `PASS`）**：
  - `mean_psnr_db = 15.822 dB`（`min = 14.824 dB ≥ 14.0`），`mean_ssim = 0.50603`（`min = 0.45555 ≥ 0.45`）；
  - 物理保真项全绿：`max_luma_mean_diff = 1.373`（`≤ 10.0`），`min_luma_std_ratio = 0.8997`（`≥ 0.85`），`min_sharpness_ratio = 0.8488`（`≥ 0.78`），`min_motion_ratio = 0.8283`（`≥ 0.75`）。

## 5. 复现步骤

`start.sh` 已默认导出全部 `V2.0` 最优运行参数，零额外配置即可直接拉起服务：

```bash
ASCEND_RT_VISIBLE_DEVICES=0,1 \
MODEL_PATH=/data/mllm_test/lingbot-video-moe-dmd-30b-a3b \
HOST=127.0.0.1 PORT=8099 MASTER_PORT=29500 \
bash start.sh
```

服务就绪（`GET http://127.0.0.1:8099/health` 返回 `200`）后，向 `POST http://127.0.0.1:8099/v1/videos/sync` 连续发送 3 个官方 JSON case 各 5 次（`seed=42`, `832×480`, `121` 帧, `24fps`, `8` 步）即可完整复现 [results.csv](results.csv) 与 [logs/](logs/) 实测数据；同时已验证空额外 `LINGBOT_*` 参数下直接运行 `start.sh`（`Die 8,9`），稳态 E2E 为 `14.427 s`。

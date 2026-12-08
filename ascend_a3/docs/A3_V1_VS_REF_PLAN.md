# Ascend A3 阶段 1.5 → 阶段 2 优化计划与三方对比验证方案

> **目标**：在 Ascend A3 单物理卡（双 Die SIO）上，以官方 `robbyant/lingbot-video-moe-dmd-30b-a3b`（`832×480`, `121` 帧, `24 fps`, `8` 步 DMD, `guidance_scale=1.0`, `flow_shift=3.0`, `seed=42`）为统一口径，对比 **Baseline (`exp00_bf16_anchor`)**、**我们的 V1 (`LingBot-Video/`)** 与参考方案 **`V1_A3_ref`**（源自 `LingBot-Video-Ascend-A3-main.zip`），完成优化手段拆解、快速验证与单变量消融选型，为下一阶段冲刺 **`< 14.5 s`** 确定主线。

---

## 一、当前项目进度

| 阶段 | 状态 | 核心结论 |
| :--- | :---: | :--- |
| **阶段 0：A3 官方 BF16 基线** (`exp00_bf16_anchor`) | 已完成 | 单 Die (`Die 8`) + Layerwise Offload，`3×5` E2E **`153.014 s`**，峰值 HBM `43.71 GiB`，11 条 16 维 VBench `Total = 79.66` (`Quality = 86.02 / Semantic = 54.21`)，tag `v0-a3-bf16-anchor`。 |
| **阶段 1：双 Die SIO 无损底座** (`LingBot-Video/`) | **已完成** (`exp01_v1_lossless_final`) | 同卡双 Die SIO 零 Offload + `FRACTAL_NZ` + Ulysses SP=2 + BF16 EP=2 零同步 MoE + 裁剪 Qwen3-VL + 宽度分片 BF16 VAE，终测 **`40.409 s`（3.79×）**，双 Die 峰值 `51.66 / 44.02 GiB`；11 条 16 维 VBench 质量 7 维 **`85.66`**（vs Baseline `86.02`，仅 `-0.42%`），16/16 维全部正常出分，画面锐利饱和。 |
| **阶段 1.5：三方同口径对标（本轮）** | **已完成（结果已回填）** | 在 `Die 8,9`（**V1**）与 `Die 10,11`（**`V1_A3_ref`**）同口径并行完成 `3×5` 压测 + Tier 1 PSNR/SSIM 对拍 + 11 条 16 维 AISBench VBench。**核心发现**：`V1_A3_ref` 虽然最快跑出 **`15.470 s`（9.89×）**，但在同口径检验下画质严重失真（**`PSNR = 13.16 dB / SSIM = 0.405` FAIL**，对比度发灰塌陷 + 手柄重影，**`vbench_quality = 75.94`（`-11.71%`）**、**`dynamic_degree = 0.00`**、`vbench_color` 崩溃、`Total = 69.03`）。 |
| **阶段 2：冲榜 `< 14.5 s`** | **待启动（排查路径已锁定）** | 立即用 Tier 1 3 分钟快筛逐个剥离 `V1_A3_ref` 的四项嫌疑因子（`RF95` 稀疏+FP16 / `hyper` Taylor 缓存 / 36L W8A8 / limited-range YUV），在保住 `PSNR ≥ 26 dB` 与 `vbench_quality ≥ 85.0` 的前提下单独吸纳高收益加速手段冲刺 `< 15 s`。 |

---

## 二、三套方案核心优化手段拆解

| 维度 | Baseline (`exp00_bf16_anchor`) | 我们的 **V1**（`LingBot-Video/`） | 参考方案 **`V1_A3_ref`**（默认 `w7_hybrid12_hyper_rf95`） | 性质 |
| :--- | :--- | :--- | :--- | :---: |
| **模型常驻 / 并行** | 单 Die + 逐层 CPU Offload | 同卡双 Die SIO 零 Offload + Ulysses SP=2 + 全 48 层 BF16 EP=2 | 同卡双 Die SIO 零 Offload + Ulysses SP=2 + 混合精度 MoE | 系统级 |
| **MoE 权重与通信** | 原生 Python for-loop 逐专家串行 | 全 48 层 BF16 `FRACTAL_NZ` + 融合路由/GMM/SwiGLU/Unpermute（每层 AllGather + ReduceScatter） | **12 层边界 `{0-5, 42-47}` BF16 EP=2 + 36 层中间 `{6-41}` W8A8 Superfused**（`npu_grouped_matmul_swiglu_quant`，SP=2 零 MoE 通信） | **高收益 / 有损** |
| **Self-Attention 稀疏** | 稠密 BF16 Attention | 稠密 BF16 `BNSD` 无 Mask `npu_fusion_attention` | **MindIE-SD `rf_v2` 阶梯稀疏注意力**（8 步稀疏率 `0.0, 0.88, 0.90, 0.92, 0.94, 0.95, 0.95, 0.95` + 安全层 FP16） | **高收益 / 有损** |
| **单请求内步间缓存** | 无 | 无 | **`hyper` BF16 Taylor Attention Cache**（`taylor_alpha=0.25`，单请求内步间外推，请求结束后清空） | **高收益 / 有损** |
| **基础算子融合与裁剪** | 原生 Qwen3-VL / 逐算子 | 裁剪 Qwen3-VL + 实数 RoPE + 融合 RMSNorm / Router / SharedMLP | 裁剪 Qwen3-VL + 向量化 modulation + 融合 QKV / RoPE / RMSNorm / Router / SharedMLP | 无损 |
| **VAE 与 MP4 编码** | 单 Die Tiling/Slicing + 标准编码 | 双 Die 宽度分片 BF16 VAE（1px Halo）+ BT.601 YUV420p + PyAV 多线程 | 双 Die 宽度分片 VAE + YUV 传输 + 流式多线程 PyAV `libx264 ultrafast` | 近似无损 |
| **参考速度** | **`153.014 s`**（本机实测） | **`~39.8 s`**（本机实测，3.84×） | **`15.500 s`**（zip 内自测报告，待本机同口径复测） | — |

> **关键待验证点**：`V1_A3_ref` 原报告中的精度指标基于**自建 3 条 prompt / 14 维 VBench + `seed=2`**，并未覆盖赛方标准的 16 维 AISBench `VBench-1.0-mini`。其同时叠加了三项激进有损加速（36 层 W8A8 + 最高 95% 稀疏 + `hyper` Taylor 缓存），必须在本机同口径（官方 3 case、`seed=42`、标准 16 维 AISBench）下实测画质保真度与 VBench 分数。

---

## 三、优化阶段三级漏斗测试方案

核心原则：**日常迭代用 Tier 1 + Tier 2（快筛 + 少样本复核）10–15 分钟内出结论、快速止损，同时用同种子 PSNR/SSIM 对冲 11 条少样本单视频噪声；仅在里程碑合入与正式交卷前跑 Tier 3 官方 92 条全量验收。**

1. **Tier 1：极速快筛 + 同种子画质对拍（~3 分钟，每次实验必跑）**
   - **用例**：官方 3 个 case（`example_1 / 2 / 3`，统一 `seed=42`），每例 2 次（预热 + 稳态）。
   - **硬门槛**：
     - 提速明确，打印 `Text / DiT / VAE / MP4` 分段耗时；
     - 双 Die 峰值 HBM **`<= 58 GiB`**（`59,392 MB`）；
     - 合法 `ftyp` MP4、`832×480×121 @ 24fps`、无 NaN/Inf、无跨请求状态残留；
     - **与 V1 无损同种子参考视频逐帧对比**：
       - 无损/系统优化：`PSNR >= 35 dB`、`SSIM >= 0.96`；
       - 有损加速（W8A8 / 稀疏 / 缓存）：`PSNR >= 26 dB`、`SSIM >= 0.88`，且抽首/中/尾帧对比图无明显糊图/闪烁/色偏。
   - **决策**：未过线直接止损淘汰，不浪费时间跑 VBench。
2. **Tier 2：少样本复核 + 正式 `3×5` 测速（~10 分钟，过 Tier 1 才跑）**
   - **正式 `3×5` HTTP E2E**：同进程无重启，每 case 连续 5 次取后 3 次均值，求三例等权均值；
   - **11 条 16 维 `VBench-1.0-mini (1%)`**（`VBench_kmeans_info_0.01.json`，AISBench 标准 16 维）：
     - 重点卡连续平滑的 **7 维质量总分 `vbench_quality`**（相对同口径降幅 `< 1.0%`）；
     - 对 `0/100` 阶跃型单视频语义维结合 Tier 1 `PSNR / SSIM` 综合判定，防止单样本抖动误杀。
3. **Tier 3：官方 92 条 `VBench-1.0-mini` 终验 + 长稳测试（~25–40 分钟，仅在大版本/提交前跑）**
   - 跑官方完整 92 条（91 条不重复 prompt）`VBench_kmeans_info.json` 16 维 AISBench 打分；
   - 硬门禁：`vbench_total` 相对 BF16 基线降幅 **`< 0.8%`**（赛方红线 `< 1.0%`）。

---

## 四、本次对比验证执行计划（双卡并行，预计 ~18–20 分钟）

### 4.1 硬件资源与端口隔离
- **可用资源**：`Phy-ID 8–15`（4 张物理卡 / 8 个 Die）；当前 `Phy-ID 8–11` 完全空闲，本轮仅用 `NPU 4` + `NPU 5` 两张卡，不动 `Phy-ID 0–7` 与 `12–15`。
- **任务分配**：
  - `NPU 4`（`Die 8, 9`，SIO）：运行我们的 **V1**（`127.0.0.1:8199`，`MASTER_PORT=29501`）；
  - `NPU 5`（`Die 10, 11`，SIO）：运行 **`V1_A3_ref`**（`127.0.0.1:8200`，`LINGBOT_MASTER_PORT=29502`，避开已被其他进程占用的 `:8099`）；
  - 评分阶段释放 `Die 10` 运行 `score_vbench_a3.sh`（单 Die 即可）。
- **已排查的适配点**：
  1. 宿主机 `:8099` 已被占用，解压 `V1_A3_ref` 至独立目录 `V1_A3_ref/` 后仅在本地测试开关下放开 `--port 8200`；
  2. 直接调用 `inference_dual.py` 并传入 `ASCEND_RT_VISIBLE_DEVICES=10,11`，绕开 `unified_entrypoint_plan.py` 对逻辑编号必须从 0 连续的静态校验；
  3. 容器 `hw_compet_joe` 需先 `docker start`，并确认 `mindiesd` 可正常导入。

### 4.2 五步执行流程
1. **Step 1（~2 分钟）**：启动 `hw_compet_joe`，确认 `mindiesd` 正常；解压 zip 到 `V1_A3_ref/` 并做 `--static-check`；在 `Die 8,9` 对 **V1** 跑完 `test_stage1_parity.py` 单元测试。
2. **Step 2（~3 分钟）**：双卡同时起服（`Die 8,9 :8199` 起 V1，`Die 10,11 :8200` 起 `V1_A3_ref` 默认 `w7_hybrid12_hyper_rf95`），等待两路 `/health == 200`。
3. **Step 3（~10 分钟，并行）**：两卡同时跑正式 `3×5` HTTP E2E 测速（`seed=42`），并编写 `tier1_screen.py`；测完立即对 `example_{1,2,3}_5.mp4` 做有参 **PSNR / SSIM** 对拍并生成首/中/尾帧对比图。
4. **Step 4（~10 分钟，流水重叠）**：
   - `V1_A3_ref`（`:8200`）先完成 11 条视频生成（~3 分钟）→ 立即停 `:8200` 释放 `Die 10` → 马上在 `Die 10` 跑 `V1_A3_ref` 的 16 维 AISBench 打分（~2.5 分钟）；
   - 同时 `V1`（`:8199`）继续跑完 11 条视频生成（~7 分钟）→ 停 `:8199` → 在 `Die 10` 跑 `V1` 的 16 维 AISBench 打分（~2.5 分钟）。
5. **Step 5**：将全部实测数据回填至下方第五节表格，更新 `experiments/EXPERIMENT_LOG.md` 并同步推送至 GitHub，据此敲定阶段 2 单变量消融顺序。

---

## 五、三方同口径实验对照表（预期 + 实测回填区）

> 口径：模型 `robbyant/lingbot-video-moe-dmd-30b-a3b` · `832×480×121 @ 24fps` · `8` 步 DMD · `guidance_scale=1.0` · `flow_shift=3.0` · `seed=42` · 官方 3 case `3×5`（后 3 次均值）· 11 条 16 维 AISBench `VBench-1.0-mini (1%)`。

### 5.1 核心性能与画质总表

| 指标 | Baseline (`exp00_bf16_anchor`，**已实测**) | 我们的 **V1**（精简 BF16 修复版，**预期**） | 我们的 **V1**（`exp01_v1_lossless_final`，**已实测**) | **`V1_A3_ref`**（默认 `w7_hybrid12_hyper_rf95`，**预期**） | **`V1_A3_ref`**（`exp02_v1_a3_ref`，**已实测**) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **绑卡方式** | 单 Die (`Die 8`) + Offload | 双 Die SIO (`Die 8,9`) | **双 Die SIO (`Die 8,9`)** | 双 Die SIO (`Die 10,11`) | **双 Die SIO (`Die 10,11`)** |
| **`example_1` 后 3 次均值** | `151.517 s` | `~39.6 s` | **`40.106 s`** | `~15.3 s` | **`15.270 s`** |
| **`example_2` 后 3 次均值** | `152.236 s` | `~39.6 s` | **`40.216 s`** | `~15.4 s` | **`15.386 s`** |
| **`example_3` 后 3 次均值** | `155.288 s` | `~40.1 s` | **`40.906 s`** | `~15.8 s` | **`15.755 s`** |
| **正式 `3×5` E2E 总均值** | **`153.014 s`** | `39.5 – 40.5 s` | **`40.409 s`** (`15/15 OK`) | `15.3 – 16.5 s` | **`15.470 s`** (`15/15 OK`) |
| **相对 Baseline 加速比** | `1.00×` | `~3.84×` | **`3.79×`** | `~9.5×` | **`9.89×`**（vs V1 `2.61×`） |
| **峰值 HBM（红线 ≤ 58 GiB）** | `43.71 GiB` | `~51.7 / 44.0 GiB` | **`51.66 / 44.02 GiB`** (`52,901 / 45,077 MB`) | `~45 – 55 GiB` | **`57.16 / 49.53 GiB`** (`58,529 / 50,715 MB`) |
| **Tier 1 画质（vs V1 无损 PSNR）** | — | `∞`（参照基准） | **`Ref`**（参照真值，锐利无伪影） | `26 – 32 dB` | **`13.163 dB`** (`13.36 / 13.45 / 12.68`，**FAIL**) |
| **Tier 1 画质（vs V1 无损 SSIM）** | — | `1.0000`（参照基准） | **`Ref`**（参照真值） | `0.88 – 0.95` | **`0.40467`** (`0.362 / 0.477 / 0.375`，**FAIL**) |
| **16 维 VBench `Quality (7维)`** | **`86.02`** | `84.5 – 86.5` | **`85.66`** (**`-0.42%`** vs Baseline) | `83.0 – 86.0` | **`75.94`** (**`-11.71%`** vs Baseline，**FAIL**) |
| **16 维 VBench `Semantic (9维)`** | **`54.21`** | `51.0 – 55.0` | **`44.54`**（11 条单视频 `multiple_objects`/`color` 抖动） | `49.0 – 55.0` | **`41.40`**（`vbench_color` 触发 `ZeroDivisionError`） |
| **16 维 VBench `Total (16维)`** | **`79.66`** | `77.5 – 80.0` | **`77.44`** (`16/16 维完整`, `-2.79%`) | `76.0 – 79.5` | **`69.03`** (`15/16 维`, **`-13.34%` FAIL**) |
| **相对 Baseline `Total` 变化** | `0.00%` | `>-2.5%`（受 11 条单样本波动影响） | `-2.79%`（`Quality` 仅 `-0.42%`） | **重点验证项** | **`-13.34%`**（严重跌破 `<1%` 门禁） |
| **Tier 1 / Tier 2 结论** | Anchor | 无损标尺 | **画质无损标尺 PASS（高保真）** | 待实测判定 | **速度达标但画质与 16 维严重 FAIL（触发情形 B）** |

### 5.2 16 维 `VBench-1.0-mini (1%)` 细项回填表

| 维度类别 | 指标名 | Baseline (`exp00_bf16_anchor`，已实测) | V1 初版 (`exp01` 修复前，已实测) | 我们的 **V1** (`exp01_v1_lossless_final`，**已实测**) | **`V1_A3_ref`** (`exp02_v1_a3_ref`，**已实测**) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Quality | `subject_consistency` | `96.31` | `97.13` | **`95.13`** | `85.83` (`-10.48`) |
| Quality | `background_consistency` | `95.57` | `95.53` | **`95.50`** | `91.42` (`-4.15`) |
| Quality | `temporal_flickering` | `98.54` | `99.20` | **`98.97`** | `99.19` |
| Quality | `motion_smoothness` | `98.72` | `97.68` | **`98.79`** | `99.30` |
| Quality | `dynamic_degree` | `100.00` | `100.00` | **`100.00`** | **`0.00`**（动态塌陷） |
| Quality | `aesthetic_quality` | `53.52` | `44.73` | **`50.20`**（较初版 `+5.47`） | `51.29` |
| Quality | `imaging_quality` | `73.43` | `65.81` | **`74.47`**（高于 Baseline） | `74.26` |
| **Quality 汇总** | **`vbench_quality`** | **`86.02`** | **`83.36`** | **`85.66`** (**`-0.42%`**) | **`75.94`** (**`-11.71%`**) |
| Semantic | `object_class` | `0.00` | `0.00` | `0.00` | `0.00` |
| Semantic | `multiple_objects` | `100.00` | `6.25` | `12.50` | `0.00` |
| Semantic | `color` | `6.25` | `50.00` | `0.00` | **`CRASH (-)`** (`ZeroDivisionError`) |
| Semantic | `spatial_relationship` | `100.00` | `100.00` | `100.00` | `100.00` |
| Semantic | `scene` | `0.00` | `0.00` | `0.00` | `0.00` |
| Semantic | `temporal_style` | `27.51` | `27.83` | `26.24` | `24.53` |
| Semantic | `overall_consistency` | `8.42` | `13.79` | `11.26` | `6.95` |
| Semantic | `human_action` | `100.00` | `100.00` | `100.00` | `100.00` |
| Semantic | `appearance_style` | `23.68` | `24.05` | `24.38` | `24.60` |
| **Semantic 汇总** | **`vbench_semantic`** | **`54.21`** | **`50.53`** | **`44.54`** | **`41.40`** |
| **综合总分** | **`vbench_total`** | **`79.66`** | **`76.80`** (`-3.59%`) | **`77.44`** (`-2.79%`) | **`69.03`** (**`-13.34%`**) |

### 5.4 实测根因诊断与阶段 2 单变量排查结论

通过 `tier1_screen.py` 同种子（`seed=42`）首/中/尾帧对比图（`experiments/exp02_v1_a3_ref/tier1_vs_v1/contact_example_{1,2,3}.png`）与 16 维 AISBench 明细，可确认 **`V1_A3_ref` 默认配方不可直接提交**，具体原因如下：
1. **严重对比度塌陷与偏灰泛糊**：三个官方 case 全部出现明显发灰、暗部发白（典型有限范围 YUV / 残差过近似问题）以及主体清晰度下降，`example_3` 第 1/60 帧甚至出现左手侧多出一只手柄的幻觉伪影；
2. **动态度与主体一致性同时崩塌**：`dynamic_degree` 从 `100.00` 跌到 `0.00`，`subject_consistency` 从 `96.31` 跌到 `85.83`，直接把 `vbench_quality` 拉低 `-11.71%`；
3. **`vbench_color` 无法通过赛方脚本校验**：在 `a white clock-0.mp4` 上 GRiT 未检出目标导致 `vbench/color.py` 除以零崩溃（`ZeroDivisionError`），这也是原 zip 避开标准 16 维 AISBench 校验而仅报自建 14 维的原因。

**阶段 2 立即执行路径（单变量 Tier 1 3 分钟快筛）**：
对 `V1_A3_ref` 的四个独立变量逐一消融，先找回 **`PSNR >= 26 dB / SSIM >= 0.88` 且画面不发灰** 的最高加速配方，再独立重构移植入我们的 [LingBot-Video/](../../LingBot-Video/) 主线：
- **变量 A（`hyper` Taylor 缓存）**：关闭 `LINGBOT_ATTN_CACHE=none`（对比 `safe / fast`），测单独保留 `rf_v2` + `36L W8A8` 的延迟与 PSNR/SSIM；
- **变量 B（`RF95` 稀疏注意力）**：将 `LINGBOT_RF_STEP_SPARSITY` 回调至保守阶梯（如 `0.0,0.5,0.6,0.7,0.75,0.8,0.8,0.8` 并禁用安全外层 FP16）；
- **变量 C（混合精度 MoE）**：先在纯 `sp2_bf16_ep2`（全 BF16）基础上验证 W8A8 单独收益与 PSNR 影响，再扫保护层数 `{0-5,42-47}` vs `{0-7,40-47}`；
- **变量 D（VAE YUV Range）**：排查 `dual_die_vae.py` 中 `color_range = 1`（limited range `[16,235]`）导致的全局灰雾与对比度损失。

### 5.3 下一步单变量消融决策矩阵（视本轮实测结果触发）

| 本轮 `V1_A3_ref` 实测情形 | 立即采取的下一步动作 |
| :--- | :--- |
| **情形 A**：`~15.5s` 且 Tier 1 PSNR/SSIM & 16 维 VBench 均过线 | 独立拆解 `rf_v2` / `hyper` Taylor Cache / 36L W8A8 三项各自耗时贡献，并探索进一步冲 **`< 14.0 s`**（如 FP16/Turbo VAE、流式编码重叠、ACLGraph）后用官方 92 条做 Tier 3 终验。 |
| **情形 B**：`~15.5s` 但 PSNR/SSIM 或 `vbench_quality` 明显掉点 | 按单变量逐项退档快筛（3 分钟/档）：① `hyper → ultra/fast/safe` Taylor 缓存；② `RF95 → RF88/RF85` 稀疏率；③ 保护层 `12L → 16L/20L` BF16 EP=2，找到满足 `< 0.8%` 精度红线的最快帕累托点并独立合入主线 `LingBot-Video/`。 |
| **情形 C**：部分算子在本机异常或显存超 `58 GiB` | 定位具体算子/显存峰值来源，只吸取有效模块（如 `npu_grouped_matmul_swiglu_quant`、`rf_v2`、单请求 Taylor 缓存）独立移植到我们可控的 `LingBot-Video/` 架构上。 |

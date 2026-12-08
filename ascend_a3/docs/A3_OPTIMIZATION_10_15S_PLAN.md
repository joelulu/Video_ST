# LingBot-Video Ascend A3 冲刺 10–15s 优化总计划与收益台账

> **适用环境**：Atlas 900 A3（`Ascend910 9382`，单卡双 Die SIO，仅使用空闲物理卡 `Phy-ID 8–15`），镜像 `quay.io/ascend/vllm-omni:v0.34.0-a3`（CANN `9.3.0`、`torch_npu 2.10.0.post7`、`mindiesd`）。  
> **基准底座**：**`V1.1`**（`exp01_v1_lossless_final`，GitCode `main` 提交 `2475a0b` / tag `v1.1-a3-lossless-submit`），官方 `3×5` E2E **`40.409 s`**（`3.79×`），双 Die HBM `51.66 / 44.02 GiB`，16 维 VBench `vbench_quality = 85.66`（仅 `-0.42%` vs Baseline `86.02`）。  
> **目标**：分两阶稳步冲刺——先保质量过线进入 **`13.5 – 15.5 s`**（`V2.x`），再靠 MoE 减算 / 静态图 / 块级外推深入 **`10 – 13 s`**（`V3.0`），确保官方 92 条 `VBench-1.0-mini` 16 维总分降幅 `< 0.8%`、双 Die HBM `<= 58 GiB`。

---

## 一、`V1.1` 已用优化手段与实测收益表（`153.014 s → 40.409 s`，提速 `3.79×`）

> 以下全部为**无损 / 数学等价优化**，已按比赛 10 项规范打包推送至 GitCode 私有仓 `main` 分支（`v1.1-a3-lossless-submit`），`15/15` 官方请求全部通过，双 Die 峰值 `52,901 / 45,077 MB`（`51.66 / 44.02 GiB`），11 条 16 维 VBench `vbench_quality = 85.66`（相对 Baseline `86.02` 仅 `-0.42%`）。

| 所属阶段 | 已用优化手段 | 解决的原瓶颈 | 实测耗时变化（收益） | 画质 / 显存表现 |
| :--- | :--- | :--- | :---: | :--- |
| **DiT 整体** (`135.70s → ~36.9s`) | **同卡双 Die SIO 零 Offload 常驻 HBM + `FRACTAL_NZ` 权重新排 + BF16 EP=2 融合 MoE**（`npu_moe_gating_top_k` + `init_routing_v2` + `grouped_matmul` + `swiglu` + 精简 BF16 `unpermute`）+ **Ulysses SP=2（`BNSD` 无 Mask FA）** | 消除每请求 `448 GiB` PCIe offload、消除 49,152 次 Python MoE 循环与 AICPU ArgSort、消除 `2.4 GiB × 384` 全尺寸 Attention Mask | **`-98.8 s`**（DiT 提速 **`3.68×`**；其中单项 `BNSD` 无 Mask 已实测省 **`9.62 s`**） | MoE `cos_sim=0.999991`；精简 BF16 combine 释放 `~5 GiB` HBM |
| **DiT 算子与对齐** | 实数 `int64` 3D RoPE (`npu_rotary_mul`)、QKV/SharedMLP 融合、`npu_rms_norm`、48 层调制向量化、**对齐官方 BF16 `sigma` 时间步** | 规避 NPU `complex64`/`int32` 限制、消除小算子下发并对齐官方采样数值 | 已计入上方 DiT 收益 | 与下方 JSON 透传合力将 `vbench_quality` 从 `83.36` 拉至 **`85.66`** |
| **Text Encoder** | **Rank 0 裁剪 `Qwen3-VL`**（去掉 `visual` 塔与 `lm_head`、保持 FP32 buffer 与**原始 JSON 透传**）+ HCCL 广播至 Rank 1 | 消除冗余视觉分支与双 Die 重复编码 | `1.053 s → 0.07–0.10 s`（**`-0.96 s`，`~12×`**） | 与官方特征 `max_abs_diff = 0.0`；Rank 1 零文本显存 |
| **VAE 解码** | **双 Die 宽度分片 BF16 Wan 3D VAE**（逐 3×3 卷积 1px 精确 Halo P2P + NPU 侧直接转 BT.601 YUV420p） | 消除单 Die FP32 全宽串行解码与 CPU 侧色彩转换 | `17.399 s → 3.12 s`（**`-14.28 s`，`5.58×`**） | 对比未分片 FP32 `PSNR = 60.51 dB`，接缝零伪影 |
| **MP4 编码** | 多线程 PyAV `libx264` 内存直接封装 | 消除落盘 I/O 与单线程编码 | `0.393 s → 0.25–0.31 s`（**`-0.12 s`**） | `15/15` 通过 `ftyp` 与 `832×480×121@24fps` 校验 |
| **合计（`V1.1`）** | **以上全栈无损组合** | — | **`153.014 s → 40.409 s`**（**`-112.6 s`，`3.79×`**） | **双 Die 峰值 `51.66 / 44.02 GiB`，`Q=85.66` (`-0.42%`)** |

---

## 二、参考方案根因审计 & 后续优化手段清单（`40.41 s → 15 s → 10–13 s`）

### 2.1 `V1_A3_ref` 画质崩塌根因审计（实测 `15.470 s` 但 `Q=75.94` / `PSNR=13.16 dB` FAIL）
阅读 `V1_A3_ref` 核心工作进程（`src/dual_die_worker.py` L51–57）定位出两个关键根因：
1. **Scheduler 用错**：`V1_A3_ref` 加载的是原版 **`FlowUniPCMultistepScheduler`**，未使用官方针对 8 步蒸馏定制的 **`DMDStudentScheduler`**，且加载 `Qwen3VL` 使用了 `dtype=torch.bfloat16`。再叠加 `RF95` 95% 稀疏与 `hyper` 缓存，导致 8 步去噪欠收敛、`dynamic_degree=0.00`、全片发灰与 `example_3` 手柄重影，且 `vbench_color` 因物体未检出触发 `ZeroDivisionError`。
2. **瓶颈转移规律**：当稀疏与缓存把 Self-Attention 压至 `~2–3 s` 后，**MoE 计算会占到 `15 s` 中的 60% 以上（~9–10 s）**。`V1_A3_ref` 每步 48 层 MoE 仍然 100% 重算且未做静态图捕获，因此下探止步于 `15.5 s`；冲击 **`10–13 s`** 必须在 `DMDStudentScheduler` 正确底座上叠加 **ACLGraph 静态图 + MoE 算力深度削减**。

### 2.2 后续计划使用手段表（M0–M8）

> 以下收益为分段工程估算，全部基于 **`V1.1` 正确的官方 `DMDStudentScheduler` + 零误差 TextEncoder** 底座独立实现，最终以真机单变量实测为准。

| 编号 | 计划采用的优化手段 | 来源 / 性质 | 针对瓶颈 | 预期单项收益 | 累计预期 E2E | 核心风险与防线 |
| :--- | :--- | :--- | :--- | :---: | :---: | :--- |
| **M0** | **前置诊断**：`V1.1` DiT 子算子 Profile + `V1_A3_ref` 换回 `DMDStudentScheduler` 验证 | 诊断摸底 | 测清 `36.9s` 里 Attn/MoE/HCCL 精确占比及参考配方真实质量天花板 | 不改主线（~0.5h） | `40.4 s` | 零风险，避免盲目调参 |
| **M1** | **MindIE-SD `rf_v2` 阶梯稀疏注意力（+ 安全层 FP16）** | 吸收 `mindiesd` / 近似加速 | DiT Self-Attn（49K 长序列 $O(N^2)$） | **`-10 ~ -12 s`** | `~29 s` | Step 0 与 `{0,1}` 层锁死 Dense BF16；Step 1–7 扫 `0.75→0.92` 防崩 |
| **M2** | **混合精度 MoE**：边界 `{0-5,42-47}` BF16 EP=2 + 中间 `{6-41}` **W8A8 Superfused 零通信** | 吸收 CANN 9.3 算子 / 近似加速 | 48 层 MoE 计算 & 消除 75% MoE 跨 Die AllGather/ReduceScatter | **`-6 ~ -8 s`** | `~21–23 s` | 用 `npu_moe_init_routing_v2(quant_mode=1)` + `npu_grouped_matmul_swiglu_quant`；守住双 Die HBM `≤ 58 GiB` 与 FP32 Router |
| **M3** | **FP16 空间分片 VAE + 6 槽 Pinned Ring 异步流式编码** | `V1.1` VAE 升级 / 近似无损 | VAE (`3.12s`) + 隐藏 MP4 编码 (`0.27s`) | **`-0.9 ~ -1.2 s`** | `~20–22 s` | 校验 FP16 不溢出 & BT.601 色彩范围正确不发灰 |
| **M4** | **边界层 SharedExpert 与 HCCL 双流重叠 + 调制瘦身** | **自研系统优化** / 无损 | EP=2 通信等待与 launch 杂项 | **`-0.8 ~ -1.2 s`** | `~19–21 s` | 数学完全无损；独立 Compute Stream 与通信并行 |
| **M5** | **面向 DMD 8 步轨迹定制的单请求内 Attention TaylorSeer 缓存** | 前沿算法定制 / 近似加速 | 剩余稀疏 Self-Attn 计算 | **`-4.0 ~ -5.5 s`** | **`~15.0–16.5 s`** | **不照抄 `hyper`**：先测 8 步各层漂移，避开 Step 0/1/4 关键动态步；请求完清空 |
| **M6** | **突破 `<15s` 创新 #1：NPU `ACLGraph`（`NPUGraph`）静态图捕获 + Token 分桶** | **自研新增**（`V1_A3_ref` 未做）/ 无损 | 384 层 Python/ACL Kernel Launch 抖动 | **`-1.5 ~ -2.5 s`** | **`~13.0–14.0 s`** | 将 joint seq 对齐少量固定桶（如 `49,408` / `50,176`），验证动态 MoE 图捕获兼容性 |
| **M7** | **突破 `10–13s` 创新 #2：MoE 深度减算三板斧**（**M7a** 后半程动态 Top-8→6 / **M7b** 末步 Block 级 TaylorSeer 外推 / **M7c** W4A8 探测） | **前沿+自研**（突破 `15s` MoE 占比 >60% 墙）/ 近似加速 | **`15s` 下的最大瓶颈（MoE >9s）** | **`-2.0 ~ -3.5 s`** | **`~10.0–12.0 s`** | 逐项单变量严卡 `PSNR ≥ 26 dB`、`SSIM ≥ 0.88` 与 `dynamic_degree` 不掉 |
| **M8** | **中间层 Dense Linear（QKV / `to_out` / SharedMLP）动态 W8A8** | 新增算子量化 / 近似加速 | 剩余非 MoE 密集矩阵乘 | **`-0.8 ~ -1.5 s`** | **巩固 `< 12 s`** | 仅作用于 `{10..37}` 非敏感层 |

---

## 三、测试方案、合规边界与进度安排（2026-12-08 至 12-15 截止）

### 3.1 三级漏斗测试门槛（严控画质、提速迭代）
- **Tier 1 快筛（每次改完必跑，~3 分钟）**：官方 3 case（`seed=42`）各跑 2 轮（预热 + 稳态），用 `ascend_a3/scripts/tier1_screen.py` 自动对拍 `V1.1` 无损参考视频——卡 **提速 + 双 Die HBM `≤ 58 GiB` + `PSNR ≥ 26 dB / SSIM ≥ 0.88` + 对比图肉眼无偏灰重影 + 合法 `ftyp` MP4**；不过线 3 分钟直接止损淘汰。
- **Tier 2 少样本复核（过 Tier 1 才跑，~10 分钟）**：同进程不重启跑官方 **`3×5` 测速** + **11 条（1%）16 维 AISBench VBench**——卡 **16/16 维全正常出分无报错、`vbench_quality` 降幅 `< 1.0%`**。
- **Tier 3 全量终验（大版本 & 交卷前跑，~20–25 分钟）**：四卡（`Die 8,9 + 10,11 + 12,13 + 14,15`）并行生成官方完整 **92 条（91 条不重复）`VBench-1.0-mini`**（12–15s 速度下出片仅 ~5–6 分钟）+ 单 Die 16 维打分——硬红线 **完整 92 条 `vbench_total` 相对 Stage 0 BF16 Anchor 降幅 `< 0.8%`**（赛方红线 `< 1.0%`）+ 无重启长稳压测。

### 3.2 参赛合规铁律
- 严禁跨请求 prompt / latent / attention / MP4 缓存或回放；所有推理态缓冲在请求入口、解码前与 `finally` 清空；
- 所有优化均独立干净实现在 `LingBot-Video/src/`，并保持开关参数化便于回退；
- 实验硬件严格仅使用空闲 `Phy-ID 8–15`，截止（2026-12-15）前保持私有仓私密。

### 3.3 四阶段时间线（2026-12-08 至 12-14 封版）

| 阶段 | 时间窗口 | 核心任务与叠加内容 | 验收与交付节点 |
| :--- | :---: | :--- | :--- |
| **Phase A：拆解与稳步入 20s** (`V2.0`) | **Day 1（12-08 晚 ~ 12-09 早，~4h）** | 跑 **M0** 摸底 → 在 `V1.1` 独立实现 **M1 (`rf_v2`) + M3 (FP16 VAE 异步编码) + M2 (混合 W8A8 MoE)**。 | 目标 **`19 – 21 s`**，`PSNR ≥ 26 dB`，过 Tier 1+2 锁 **`V2.0`**。 |
| **Phase B：稳步打入 15s 内** (`V2.1`) | **Day 2（12-09，~4–5h）** | 叠加 **M4（双流重叠 + 调制向量化） + M5（DMD 定制 Attention TaylorSeer） + M6（`ACLGraph` 静态图）**。 | 目标 **`13.5 – 15.5 s`**，`vbench_quality` 降幅 `< 0.8%`，跑 **92 条 Tier 3 终验** 并推 GitCode 冲榜版！ |
| **Phase C：突破上限冲刺 10–13s** (`V3.0`) | **Day 3–4（12-10 ~ 12-11）** | 多卡并行消融 **M7（动态 Top-K / 末步 Block 级 TaylorSeer / W4A8 探测） + M8（Dense W8A8）**。 | 只合入 Tier 1 + Tier 2 严格双 PASS 项，目标 **`10.0 – 13.0 s`**（`11.5×–15×`）。 |
| **Phase D：全量终验、长稳与封版** | **Day 5–6（12-12 ~ 12-14）** | 跑满官方 **92 条 `VBench-1.0-mini`** + 无重启混合 prompt 长稳压测 + 10 项规范文档/截图刷新 + GitCode 最终提交。 | 提前 1 天完成封版，避开 12-15 截止拥堵。 |

---

## 四、`V2.0` 亚 15s 里程碑实测结果（2026-12-09 封版，`v2.0-a3-sub15-submit`）

在 2026-12-08 晚至 12-09 凌晨的三卡并行逐刀消融（`exp03`–`exp09`）中，**`V2.0`（`V2_6C`）已提前突破 `15.0 s` 大关并完整通过 Tier-2 官方口径实测**（`LINGBOT_LOG_STEPS=0`，单卡双 Die `Die 12,13`）：

| 版本 / 实验 | 核心配置差异 | 官方 `3×5` E2E | 相对基线 | 峰值 HBM (Die 0 / 1) | 16 维 VBench `Quality`（降幅） | `Total` | 结论 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`exp00_bf16_anchor`** | 官方单 Die BF16 基线 | `153.014 s` | `1.00×` | `44,760 MB` (`43.71 GiB`) | `86.02` (`0.00%`) | `79.66` | Anchor |
| **`V1.1`** (`exp01`) | 双 Die SIO 无损底座 | `40.409 s` | `3.79×` | `52,901 / 45,077 MB` | `85.66` (`-0.42%`) | `77.44` | 高保真标尺 |
| **`V1_A3_ref`** (`exp02`) | 参考仓默认配方 | `15.470 s` | `9.89×` | `58,529 / 50,715 MB` | `75.94` (`-11.72%`, `color` 崩溃) | `69.03` | 画质 FAIL |
| **`V2_6A`** (`exp09`) | `ODE>=0.96` + `dmd_late4` + `TopK=8,8,6×5,8` | `14.282 s` | `10.71×` | `55,351 / 47,074 MB` | `84.08` (`-2.26%`) | `76.39` | 美学跌破 `<1%` |
| **`V2.0` (`V2_6C`)** | **40L W8A8 MoE + `RF45..94` + `ODE>=0.91` + `dmd_late3b(INT8, a=0.15)` + `TopK=8,8,8,6×4,8` + FP16 VAE/4 槽流式封装** | **`14.656 s`** (`14.395 / 14.525 / 15.048 s`) | **`10.44×`** (`2.76×` vs `V1.1`) | **`55,590 / 47,399 MB`** (`54.29 / 46.29 GiB`) | **`85.30` (`-0.84%`)** | **`76.82`** | **全门禁 PASS 封版** |

- **关键科学发现（DMD 缓存灰雾根因与修复）**：通过 `exp05` vs `exp06` 单变量隔离实验证明，直接跨越 `DMDStudentScheduler` (`sigma ≥ 0.5`) 祖先重加噪随机步进行 Attention 缓存会引出显著对比度灰雾（`min_luma_std_ratio ~ 0.66`）。`V2.0` 引入可控 `LINGBOT_DMD_HIGH_NOISE_THRESHOLD=0.91`（Step 0 保留随机激发，Step 1–7 切换确定性尾步 ODE）与保守 3 步 INT8 外推缓存 `dmd_late3b`，配合 `expandable_segments:True` 与 4 槽锁页流水线编码（`enc=0.005s`），将 `3×5` 时延稳定压入 **`14.656 s`** 且保住 **`aesthetic_quality=53.12 / dynamic_degree=100.00 / imaging_quality=74.69`**。
- **下一步冲刺 `10–13 s`（`V3.0`）**：在 `V2.0`（`DiT=12.10s, VAE=2.45s`）基础上，继续推进 `ACLGraph` 静态图捕获消除 launch 抖动（M6）、`torch_npu` 算子融合 / 边界层共享专家与 HCCL 重叠（M4）以及安全非边界层 Dense Linear 动态 W8A8（M8）+ 92 条全量 Tier-3 `VBench-1.0-mini` 终验。

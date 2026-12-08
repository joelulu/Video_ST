# LingBot-Video Ascend A3 优化报告（阶段 1 快照）

## 1. 基线瓶颈分析（阶段 0 官方 BF16 基线）

在 Atlas 900 A3 单 Die（`vllm-omni:v0.34.0-a3` + `DMDStudentScheduler` + 实数 `int64` RoPE + layerwise offload）上，官方 `3×5` HTTP E2E 均值为 **`153.014 s`**（单 Die 峰值显存 `44,760 MB` / `43.71 GiB`），分段占比如下：

- **DiT（8 步合计）**：`135.702 s`（**`87.8%`**）
  - 原生 MoE 路径判定 `device.type != "cuda"` 回退到 Python `for`-loop（128 experts × 48 layers × 8 steps = `49,152` 次串行小矩阵乘）；
  - `int64` `ArgSort` 触发 AICPU 回退；
  - 逐层 CPU offload 每条视频经 PCIe 搬运 `56 GiB × 8 = 448 GiB`。
- **VAE Decode**：`17.399 s`（**`11.3%`**），单 Die FP32 全宽度串行解码。
- **Text Encoder**：`1.053 s`（`0.7%`）；**MP4 封装等**：`0.393 s`（`0.3%`）。

## 2. 阶段 1 核心优化方法（同卡双 Die SIO 常驻 HBM 底座）

1. **双 Die 零 CPU Offload 常驻 HBM + `FRACTAL_NZ`**：
   - 将 48 层 128 专家按 `EP=2` 均分至同卡双 Die（每 Die 64 专家，DiT 约 `29.2 GiB`/Die），彻底消除 PCIe offload；
   - 开启 `allow_internal_format=True` 与 `jit_compile=False`，将 2D/3D BF16 GEMM 权重预转为 `FRACTAL_NZ`（format `29`）；
   - Rank 0 裁剪 `Qwen3-VL` 无关的 `visual` 塔与 `lm_head`，编码后经 HCCL 广播至 Rank 1（Rank 1 零文本编码器显存开销）。
2. **Tier 0 无损算子融合与 FP32 敏感路径保护**：
   - 实数 `int64` 3D RoPE + `npu_rotary_mul(..., rotary_mode="interleave")`；
   - 修复 `temb6` 广播不变量并将 48 层 `scale_shift_table` 向量化预计算；
   - QKV 合并、Shared Expert Gate+Up 合并 + `npu_swiglu`、`npu_rms_norm`；
   - 保持 `time_embedder`、`time_modulation`、`scale_shift_table`、`norm*` 与 `router` 全链路 FP32。
3. **Tier 1 双 Die DiT 并行（Ulysses SP=2 + BF16 EP=2）**：
   - Attention 采用 Ulysses SP=2，打包单次 `all_to_all_single` 传输 QKV，并采用 **`BNSD` 布局 + 有效序列切片无 Mask** `npu_fusion_attention`（消除奇数序列下 `2.4 GiB × 384` 全尺寸 mask 分配，单次优化节省 `9.62 s` 与 `2.4 GiB` HBM）；
   - MoE 采用 Local-Half FP32 `npu_moe_gating_top_k` + 静态形状 `all_gather`/`reduce_scatter`（较 8× 展开通信量缩小 4×）+ 零同步 `npu_moe_init_routing_v2` + `npu_grouped_matmul` + `npu_swiglu` + `npu_moe_token_unpermute`；
   - 输出先在本地完成 `proj_out`，再 gather 64 通道 patch（通信量缩小 32×）。
4. **Tier 3 双 Die 空间分片 Wan 3D VAE + NPU 侧 BT.601 YUV420p**：
   - 沿宽度维将 Wan 3D VAE 解码切分至双 Die，逐空间 3×3 卷积执行 1px 边界 Halo P2P 交换（与未分片 FP32 参考对比 `PSNR = 60.51 dB`，接缝零伪影），中层全局 Attention 局部 gather/slice；
   - 每 Die 在 NPU 侧直接完成 BT.601 limited-range YUV420p 转换再汇聚至 Rank 0，由多线程 PyAV `libx264` 直接封装为 `ftyp` MP4。
5. **合规声明**：
   - 严格无跨请求 prompt / latent / attention / MP4 缓存或回放，每次请求入口、VAE 前与 `finally` 均清空临时工作区与 VAE causal cache。

## 3. 优化前后实测对比（Atlas 900 A3 真机）

| 指标 | 阶段 0 官方 BF16 基线（Die 8） | 阶段 1 双 Die 优化版（Die 8,9 SIO） | 变化 |
| :--- | :---: | :---: | :---: |
| `example_1`（后 3 次均值） | `151.517 s` | **`39.667 s`** | **3.82×** |
| `example_2`（后 3 次均值） | `152.236 s` | **`39.637 s`** | **3.84×** |
| `example_3`（后 3 次均值） | `155.288 s` | **`40.129 s`** | **3.87×** |
| **三例等权总均值 (HTTP E2E)** | **`153.014 s`** | **`39.811 s`** | **3.84× (-74.0%)** |
| Text Encoder | `1.053 s` | `0.07–0.09 s` | **~13×** |
| DiT (8 steps) | `135.702 s` | `36.1–36.6 s` | **3.74×** |
| VAE Decode + YUV | `17.399 s` | `3.12 s` | **5.58×** |
| MP4 Encode | `0.393 s` | `0.24–0.28 s` | **1.5×** |
| 峰值 HBM（上限 `≤ 58 GiB`） | `44,760 MB` (`43.71 GiB`) | Die 8 `52,944 MB` (`51.70 GiB`) / Die 9 `45,036 MB` (`43.98 GiB`) | 均达标 |

## 4. 精度状态说明（WIP）

- 当前快照在 16 维标准 `VBench-1.0-mini` 上实测为 `vbench_quality=83.36` / `vbench_semantic=50.53` / `vbench_total=76.80`（相对阶段 0 Anchor `79.66` 降幅 `-3.59%`，暂未满足赛方 `< 1%` 硬门禁）。
- 本次提交为阶段 1 私有库阶段性归档快照；下一步将优先修复 `text_encoder.py` JSON prompt 预处理一致性及 48 层 DiT 单步数值对齐，将 16 维 VBench 降幅压回 `< 0.5%` 后再冻结保底提交版并推进阶段 2（`< 15 s` 冲刺）。

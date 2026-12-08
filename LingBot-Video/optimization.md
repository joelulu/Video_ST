# LingBot-Video Ascend A3 优化报告（V1.1 无损双 Die SIO 交付版）

## 1. 基线瓶颈分析（阶段 0 官方 BF16 基线）

在 Atlas 900 A3 单 Die（`quay.io/ascend/vllm-omni:v0.34.0-a3` + 官方 8 步 `DMDStudentScheduler` + 实数 `int64` RoPE + layerwise CPU offload）上，官方 `3×5` HTTP E2E 均值为 **`153.014 s`**（单 Die 峰值显存 `44,760 MB` / `43.71 GiB`），分段占比如下：

- **DiT（8 步合计）**：`135.702 s`（**`87.8%`**）
  - 原生 MoE 路径判定 `device.type != "cuda"` 回退至 Python `for`-loop（128 experts × 48 layers × 8 steps = `49,152` 次串行小矩阵乘）；
  - `int64` `ArgSort` 触发 AICPU 回退；
  - 逐层 CPU offload 每条视频经 PCIe 搬运 `56 GiB × 8 = 448 GiB`。
- **VAE Decode**：`17.399 s`（**`11.3%`**），单 Die FP32 全宽度串行解码。
- **Text Encoder**：`1.053 s`（`0.7%`）；**MP4 封装等**：`0.393 s`（`0.3%`）。

## 2. V1.1 核心优化方法（同卡双 Die SIO 零 Offload 无损底座）

1. **同卡双 Die 零 CPU Offload 常驻 HBM + `FRACTAL_NZ` 权重排布**：
   - 将 48 层 128 专家按 `EP=2` 均分至同一张 A3 物理卡的相邻双 Die（SIO 直连，每 Die 64 专家，DiT 权重约 `29.2 GiB`/Die），彻底消除 PCIe offload；
   - 开启 `allow_internal_format=True` 与 `jit_compile=False`，将 2D/3D BF16 GEMM 权重预转为 `FRACTAL_NZ`（format `29`）；
   - Rank 0 裁剪 `Qwen3-VL` 无关的 `visual` 塔与 `lm_head`，保持原始结构化 JSON 字符串原样透传（与官方 `vllm-omni` 文本特征 `max_abs_diff = 0.0`），编码后经 HCCL 广播至 Rank 1（Rank 1 零文本编码器显存开销）。
2. **Tier 0 无损算子融合与数值对齐**：
   - 实数 `int64` 3D RoPE + `npu_rotary_mul(..., rotary_mode="interleave")`；
   - 修复 `temb6` 广播不变量并将 48 层 `scale_shift_table` 向量化预计算；
   - 对齐官方 `vllm-omni` 的 BF16 `sigma` 时间步舍入口径（`pipeline.py`）；
   - QKV 合并、Shared Expert Gate+Up 合并 + `npu_swiglu`、`npu_rms_norm`；
   - 保持 `time_embedder`、`time_modulation`、`scale_shift_table`、`norm*` 与 `router` 全链路 FP32。
3. **Tier 1 双 Die DiT 并行（Ulysses SP=2 + BF16 EP=2 零同步 MoE）**：
   - Attention 采用 Ulysses SP=2，打包单次 `all_to_all_single` 传输 QKV，并采用 **`BNSD` 布局 + 有效序列切片无 Mask** `npu_fusion_attention`（消除奇数序列下 `2.4 GiB × 384` 全尺寸 mask 分配，单次优化节省 `9.62 s` 与 `2.4 GiB` HBM）；
   - MoE 采用 Local-Half FP32 `npu_moe_gating_top_k` + 静态形状 `all_gather`/`reduce_scatter`（较 8× 展开通信量缩小 4×）+ 零同步 `npu_moe_init_routing_v2` + `npu_grouped_matmul` + `npu_swiglu` + 精简 BF16 `npu_moe_token_unpermute`（与精确参考 `cos_sim = 0.999991`，释放 ~5 GiB 显存余量）；
   - 输出先在本地完成 `proj_out`，再 gather 64 通道 patch（通信量缩小 32×）。
4. **Tier 3 双 Die 空间分片 Wan 3D VAE + NPU 侧 BT.601 YUV420p**：
   - 沿宽度维将 Wan 3D VAE 解码切分至双 Die，逐空间 3×3 卷积执行精确 1px 边界 Halo P2P 交换（与未分片 FP32 参考对比 `PSNR = 60.51 dB`，接缝梯度 `0.04208 vs 0.04210` 零伪影），中层全局 Attention 局部 gather/slice；
   - 每 Die 在 NPU 侧直接完成 BT.601 YUV420p 转换再汇聚至 Rank 0，由多线程 PyAV `libx264` 直接封装为 `ftyp` MP4。
5. **合规声明**：
   - 严格零跨请求 prompt / latent / attention / MP4 缓存或回放；每次请求入口、VAE 前与 `finally` 均清空临时工作区与 VAE causal cache。

## 3. 优化前后实测对比（Atlas 900 A3 真机，`seed=42`，`3×5` 官方口径）

| 指标 | 阶段 0 官方 BF16 基线（Die 8） | **V1.1 双 Die 无损交付版（Die 8,9 SIO）** | 变化 |
| :--- | :---: | :---: | :---: |
| `example_1`（后 3 次均值） | `151.517 s` | **`40.106 s`** | **3.78×** |
| `example_2`（后 3 次均值） | `152.236 s` | **`40.216 s`** | **3.79×** |
| `example_3`（后 3 次均值） | `155.288 s` | **`40.906 s`** | **3.80×** |
| **三例等权总均值 (HTTP E2E)** | **`153.014 s`** | **`40.409 s`** (`15/15 OK`) | **3.79× (-73.6%)** |
| Text Encoder | `1.053 s` | `0.07–0.10 s` | **~12×** |
| DiT (8 steps) | `135.702 s` | `36.5–37.4 s` | **3.68×** |
| VAE Decode + YUV | `17.399 s` | `3.12 s` | **5.58×** |
| MP4 Encode | `0.393 s` | `0.25–0.31 s` | **~1.4×** |
| 峰值 HBM（上限 `≤ 58 GiB`） | `44,760 MB` (`43.71 GiB`) | Die 8 **`52,901 MB` (`51.66 GiB`)** / Die 9 **`45,077 MB` (`44.02 GiB`)** | 均稳低于 58 GiB |

## 4. 精度验证与单元对拍（AISBench 标准 16 维）

- **模块单元对拍（`test_stage1_parity.py`）**：
  - `TextEncoder` vs 官方 `vllm-omni`：`max_abs_diff = 0.000000e+00`；
  - `Attention (BNSD)`：`cos_sim = 0.999998`；`MoE EP=2 (BF16 FRACTAL_NZ)`：`cos_sim = 0.999991`；
  - `Sharded BF16 VAE` vs 未分片 FP32：`PSNR = 60.51 dB`，`seam_grad = 0.04208`（参考 `0.04210`）。
- **标准 16 维 `VBench-1.0-mini`（1% 快速子集，AISBench `6af96010`，16/16 维全部正常出分）**：
  - `vbench_quality`：**`85.66`**（vs 阶段 0 Anchor `86.02`，仅 **`-0.42%`**；其中 `imaging_quality = 74.47`、`dynamic_degree = 100.00`、`motion_smoothness = 98.79`、`temporal_flickering = 98.97`、`aesthetic_quality = 50.20`）；
  - `vbench_semantic`：`44.54`；`vbench_total`：**`77.44`**（`16/16` 维全部有效无崩溃；详见 [metrics.csv](metrics.csv) 与 [logs/vbench_16dim.json](logs/vbench_16dim.json)）。

## 5. 复现步骤

```bash
ASCEND_RT_VISIBLE_DEVICES=0,1 \
MODEL_PATH=/data/mllm_test/lingbot-video-moe-dmd-30b-a3b \
HOST=127.0.0.1 PORT=8099 MASTER_PORT=29500 \
bash start.sh
```
服务就绪（`GET http://127.0.0.1:8099/health` 返回 `200`）后，按官方规格向 `POST http://127.0.0.1:8099/v1/videos/sync` 连续发送 3 个官方 JSON case 各 5 次即可完整复现 `results.csv` 与 `logs/` 实测指标。

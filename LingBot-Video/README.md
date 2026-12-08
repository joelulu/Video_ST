# LingBot-Video Ascend A3 优化推理交付包（V2.0 亚 15s 双 Die 高保真版）

本目录为 `robbyant/lingbot-video-moe-dmd-30b-a3b` 在 **Atlas 900 A3（Ascend 910C `9382`，单卡双 Die SIO 互联）** 上的独立自包含推理服务实现（**V2.0**：官方 `3×5` HTTP E2E **`14.656 s`**，相对官方 BF16 基线 `153.014 s` 提速 **`10.44×`**，相对无损 `V1.1` `40.409 s` 再提速 **`2.76×`**；双 Die 峰值 HBM **`54.29 / 46.29 GiB`**；16 维 `VBench-1.0-mini` **`vbench_quality = 85.30`**，相对基线仅 **`-0.84%`**）。

## 1. 运行环境

- **硬件**：Atlas 900 A3（Ascend 910C `9382`，同卡双 Die SIO 互联，单 Die 64 GiB HBM）
- **基础镜像**：`quay.io/ascend/vllm-omni:v0.34.0-a3`
- **关键软件版本**：CANN `9.3.0` + `nnal`、`torch 2.10.0`、`torch_npu 2.10.0.post7`、`diffusers 0.42.0`、`transformers 5.19.0`、`av 19.0.2`、`mindiesd`

## 2. 目录结构

```text
LingBot-Video/
├── README.md            # 环境准备、V2.0 默认参数说明、启动与复现说明
├── start.sh             # 统一启动入口（默认内置 V2.0 参数并监听 127.0.0.1:8099，支持环境变量覆盖）
├── inference.py         # FastAPI + HCCL 双 Die 推理服务实现
├── src/                 # 独立实现的 A3 算子适配、DiT 并行、分片 VAE、DMD Scheduler 与编码模块
│   ├── npu_ops.py       # A3 算子融合（FRACTAL_NZ、BF16 RMSNorm/RoPE、RF_v2 稀疏 BNSD FA、W8A8 Superfused MoE）
│   ├── scheduler.py     # 8 步 DMDStudentScheduler（支持高噪阈值可控确定性尾步 ODE）
│   ├── text_encoder.py  # Rank 0 裁剪版 Qwen3-VL 文本编码器 + HCCL 广播
│   ├── dit_model.py     # 双 Die Ulysses SP=2 + Hybrid W8A8/BF16 EP=2 + 步自适应 Top-K + 1-Tensor INT8 Attention TaylorSeer
│   ├── vae_sharded.py   # 双 Die 宽度分片 FP16 Wan 3D VAE + NPU 算子融合 + BT.601 YUV420p + 4 槽锁页流水线编码
│   ├── video_encode.py  # PyAV 多线程 libx264 MP4 封装
│   └── pipeline.py      # 端到端无状态流水线编排（严格杜绝跨请求缓存）
├── results.csv          # V2.0 官方 3×5 E2E 性能测试报告（14.656 s）
├── metrics.csv          # V2.0 16 维 VBench-1.0-mini 精度测试报告（Q=85.30）
├── optimization.md      # 瓶颈分析、DMD ODE 定性根因发现与 V2.0 全栈优化说明
├── result.png           # Baseline / V1.1 / V2.0 性能与分段耗时对比图
├── npu_device_call.png  # NPU 真实设备与显存调用快照（Die 12,13）
└── logs/                # 服务启动、3×5 压测明细、显存快照与 VBench 日志
```

## 3. 启动服务

`start.sh` 已内置全部经 Tier-2 实测锁定的 `V2.0` 默认运行参数（仍可通过环境变量按需覆盖），默认监听 `http://127.0.0.1:8099`。通过 `ASCEND_RT_VISIBLE_DEVICES` 绑定同一物理卡的相邻双 Die（如 `0,1` 或 `12,13`）即可直接以零额外环境变量启动：

```bash
ASCEND_RT_VISIBLE_DEVICES=0,1 \
MODEL_PATH=/data/mllm_test/lingbot-video-moe-dmd-30b-a3b \
HOST=127.0.0.1 \
PORT=8099 \
MASTER_PORT=29500 \
bash start.sh
```

> 说明：若仅可见单个 Die，[start.sh](start.sh) 将自动回退为单进程模式；所有优化开关（如 `LINGBOT_MOE_MODE`、`LINGBOT_RF_SPARSITY`、`LINGBOT_ATTN_CACHE`、`LINGBOT_DMD_HIGH_NOISE_THRESHOLD`、`LINGBOT_STEP_TOPK`、`LINGBOT_VAE_DTYPE`）均可通过环境变量覆盖以便回退或消融。

## 4. 接口校验与复现

1. **健康检查**：
   ```bash
   curl -s http://127.0.0.1:8099/health
   # {"status":"healthy","model":"lingbot-video-moe-dmd-30b-a3b"}
   ```
2. **模型列表**：
   ```bash
   curl -s http://127.0.0.1:8099/v1/models
   ```
3. **同步视频生成（`POST /v1/videos/sync`）**：
   使用 `multipart/form-data` 提交结构化 JSON `prompt` 及固定规格参数（`width=832`, `height=480`, `num_frames=121`, `fps=24`, `num_inference_steps=8`, `guidance_scale=1.0`, `flow_shift=3.0`），同步返回以 `ftyp` box 开头的完整 `video/mp4` 二进制响应体。

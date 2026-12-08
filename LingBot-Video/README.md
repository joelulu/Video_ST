# LingBot-Video Ascend A3 优化推理交付包（V1.1 无损双 Die SIO 版）

本目录为 `robbyant/lingbot-video-moe-dmd-30b-a3b` 在 **Atlas 900 A3（Ascend 910C，单卡双 Die SIO 互联）** 上的独立自包含推理服务实现（**V1.1**：官方 `3×5` HTTP E2E **`40.409 s`**，相对官方 BF16 基线 `153.014 s` 提速 **`3.79×`**，双 Die 峰值 HBM **`51.66 / 44.02 GiB`**，16 维 VBench 质量总分 **`85.66`** 仅 `-0.42%`）。

## 1. 运行环境

- **硬件**：Atlas 900 A3（Ascend 910C `9382`，同卡双 Die SIO 互联，单 Die 64 GiB HBM）
- **基础镜像**：`quay.io/ascend/vllm-omni:v0.34.0-a3`
- **关键软件版本**：CANN `9.3.0` + `nnal`、`torch 2.10.0`、`torch_npu 2.10.0.post7`、`diffusers 0.42.0`、`transformers 5.19.0`、`av 19.0.2`

## 2. 目录结构

```text
LingBot-Video/
├── README.md            # 环境准备、启动与复现说明
├── start.sh             # 统一启动入口（默认监听 127.0.0.1:8099，支持双 Die / 单 Die 回退）
├── inference.py         # FastAPI + HCCL 双 Die 推理服务实现
├── src/                 # 独立实现的 A3 算子适配、DiT 并行、分片 VAE、DMD Scheduler 与编码模块
│   ├── npu_ops.py       # A3 原生融合算子探测与回退（FRACTAL_NZ、RoPE、BNSD FA、MoE 融合算子）
│   ├── scheduler.py     # 官方对齐 8 步 DMDStudentScheduler
│   ├── text_encoder.py  # Rank 0 裁剪版 Qwen3-VL 文本编码器 + HCCL 广播
│   ├── dit_model.py     # 双 Die Ulysses SP=2 + BF16 EP=2 DiT 推理实现
│   ├── vae_sharded.py   # 双 Die 宽度分片 Wan 3D VAE（精确 1px Halo 交换 + NPU 侧 BT.601 YUV420p）
│   ├── video_encode.py  # PyAV 多线程 libx264 MP4 封装
│   └── pipeline.py      # 端到端无状态流水线编排（严格杜绝跨请求缓存）
├── results.csv          # 官方 3×5 E2E 性能测试报告
├── metrics.csv          # 16 维 VBench-1.0-mini 精度测试报告
├── optimization.md      # 瓶颈分析与优化方法说明
├── result.png           # 性能与分段耗时对比图
├── npu_device_call.png  # NPU 真实设备与显存调用快照
└── logs/                # 服务启动、压测明细、显存快照与 VBench 日志
```

## 3. 启动服务

默认监听 `http://127.0.0.1:8099`，通过 `ASCEND_RT_VISIBLE_DEVICES` 绑定同一物理卡的相邻双 Die（如 `0,1` 或 `8,9`）：

```bash
ASCEND_RT_VISIBLE_DEVICES=0,1 \
MODEL_PATH=/data/mllm_test/lingbot-video-moe-dmd-30b-a3b \
HOST=127.0.0.1 \
PORT=8099 \
MASTER_PORT=29500 \
bash start.sh
```

> 说明：若仅可见单个 Die，[start.sh](start.sh) 将自动回退为单进程模式。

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

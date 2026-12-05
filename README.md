# Video_ST · LingBot-Video

当前阶段是补齐 H100 上 Omni + DMD 的 HTTP 基线。已验证单张 H100、Omni 0.34.0、原版 DMD、DiT 逐层 CPU offload 和 VAE tiling 可以生成 832×480、121 帧、24 fps 的 `example_1`。离线生成 35.277 秒，峰值预留显存 18.72 GiB。HTTP 时延待测。

## 服务器目录

把本仓库检出到已有 `~/LMM/gaohl/project/Video_ST` 下面的 `repo/`。脚本默认复用同级的 `LingBot_910C_Competition/`，包括 `.venv-omni`、本地模型、`lingbot-video` 官方源码和 `datasets/t2v/example_1.json` 至 `example_3.json`。已验证的 Robbyant 提交为 `dd5c231e793406c6a8893e9e4307008a9c2adfe4`，CUDA 13 位于 `~/LLM/cuda-13.0`。如有路径差异，启动脚本支持 `VIDEO_ST_PROJECT`、`OMNI_ENV`、`MODEL_DIR`、`LINGBOT_REPO`、`CUDA13_ROOT`。

## 启动 H100 基线

从仓库根目录运行。默认用物理 7 号卡和本机 8099 端口。启动脚本从已安装的 Omni 0.34.0 生成隔离副本，并复用服务器上的原版 DMD scheduler。

```bash
nvidia-smi -i 7
bash scripts/start_h100_baseline.sh
```

另开终端，回到仓库根目录。先验证 `example_1` 的同步 HTTP 接口，成功后再正式跑三例。

```bash
PROJECT="$HOME/LMM/gaohl/project/Video_ST/LingBot_910C_Competition"
python3 scripts/bench_baseline.py --prompts "$PROJECT/datasets/t2v" \
  --case example_1 --repeats 1 --output "$PROJECT/outputs/http_smoke_$(date +%Y%m%d_%H%M%S)"

python3 scripts/bench_baseline.py --prompts "$PROJECT/datasets/t2v" \
  --output "$PROJECT/outputs/http_baseline_$(date +%Y%m%d_%H%M%S)"
```

默认 seed 42 用于 H100 本地复现，通过 `--seed` 可替换。正式 A3 测试使用赛方指定的 seed、镜像和环境。计时从发出请求到完整读取 HTTP 响应，落盘和 ffprobe 校验在计时之后。每例 5 次成功才计算后 3 次均值。明细、均值和视频保存在指定输出目录。

当前仓库提交的 HTTP 启动和计时入口待在 H100 上验证。已跑通的 35.277 秒来自原先的离线路径。比赛画质准入使用赛方 VBench-1.0-mini，速度对照使用同一 A3 上的官方 BF16 Omni 基线。

[实验进度](https://github.com/joelulu/joelulu-note/blob/main/项目/LingBot-Video/README.md) · [官方赛规](https://competition.gitcode.com/competition/2128369618091094017/intro)

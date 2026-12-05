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

## H100 诊断与 AISBench 1% 画质回归

当前 H100 对照组是单张 H100、Omni 0.34.0 + 原版 8 步 DMD、DiT 逐层 CPU offload + VAE tiling。三条官方性能用例的 HTTP 基线是 15/15 有效 MP4、三例后 3 次均值 30.079 秒。三条视频的 custom_input 预检为主体一致性 0.925141、背景一致性 0.933958、动作平滑度 0.988370。

诊断时单独启动 `bash scripts/start_h100_baseline.sh --enable-diffusion-pipeline-profiler`，用正式规格请求读取响应头 `X-Inference-Time-S` 和 `X-Stage-Durations`，再按需用 Nsight Systems 区分 GPU 计算和关键路径上的 H2D 等待。正式时延轮保留默认启动参数。

用普通基线服务批量生成公开 1% 子集：

```bash
PROJECT="$HOME/LMM/gaohl/project/Video_ST/LingBot_910C_Competition"
MINI="$PROJECT/eval_vbench/datasets/VBench-1.0-mini"
test -d "$MINI" || git clone https://modelers.cn/AISBench/VBench-1.0-mini.git "$MINI"
python3 scripts/generate_vbench_mini.py \
  --dataset "$MINI/VBench_kmeans_info_0.01.json" \
  --output "$PROJECT/eval_vbench/results/aisbench_mini01_omni_baseline"
```

生成脚本把原文完整放入 LingBot 的场景描述字段，不增加镜头语义。固定 seed 42，并保存生成清单。重新运行同一命令会验证并复用已经完成的视频。优化组另用新的输出目录。

用 [AISBench Standard 评测](https://ais-bench-benchmark.readthedocs.io/zh-cn/latest/extended_benchmark/lmm_generate/vbench.html)。先准备其评测环境和小模型权重，使用上游的 `eval_vbench_standard.py` 配置，把 `DATA_PATH` 指向生成目录下的 `videos/`，把 `full_json_dir` 指向同一生成目录中的 `VBench_kmeans_info_0.01.json`。按 [昇腾 1% 子集案例](https://www.hiascend.com/en-sg/document/detail/en/mindstudio/2620/TITools/msModelSlim/docs/en/best_practices/wan2_2_w4a4f4_new_dit_quantization_case.md) 汇总 Quality、Semantic、Total，并记录有样本的维度。不要把缺样本的维度填成零。11 条覆盖 11 个维度，这个 Total 用于 H100 本地回归，正式成绩用赛方指定 A3 套件。

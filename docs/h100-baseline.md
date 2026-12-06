# H100 基线复现与计时口径

单张 H100 上已完成 Omni + 原版 8 步 DMD 的 HTTP 时延和 AISBench Mini 1% 画质基线。下一步先对基线做分段 profile，再根据耗时瓶颈选择优化项。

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

该 HTTP 路径已在 H100 上跑出 15/15 份有效 MP4，三例后 3 次的平均端到端时延为 30.079 秒。另一次离线生成的 35.277 秒单独记录。比赛画质准入使用赛方 VBench-1.0-mini，速度对照使用同一 A3 上的官方 BF16 Omni 基线。

[实验进度](https://github.com/joelulu/joelulu-note/blob/main/项目/LingBot-Video/README.md) · [官方赛规](https://competition.gitcode.com/competition/2128369618091094017/intro)

## H100 诊断与 AISBench 1% 画质回归

当前 H100 对照组是单张 H100、Omni 0.34.0 + 原版 8 步 DMD、DiT 逐层 CPU offload + VAE tiling。三条官方性能用例的 HTTP 基线是 15/15 有效 MP4、三例后 3 次均值 30.079 秒。三条视频的 custom_input 预检为主体一致性 0.925141、背景一致性 0.933958、动作平滑度 0.988370。

诊断时，在 7 号卡释放后，用一个终端启动带 profiler 的基线服务。

```bash
CUDA_VISIBLE_DEVICES=7 bash scripts/start_h100_baseline.sh --enable-diffusion-pipeline-profiler
```

服务就绪后，在另一终端运行三例。每例串行发送 5 次相同请求，前 2 次作为热身，取后 3 次均值。

```bash
PROJECT="$HOME/LMM/gaohl/project/Video_ST/LingBot_910C_Competition"
python3 scripts/profile_h100.py \
  --prompts "$PROJECT/datasets/t2v" \
  --output "$PROJECT/outputs/h100_stage_profile_$(date +%Y%m%d_%H%M%S)"
```

`requests.jsonl` 保存逐请求的服务端原始分段与客户端时延，`summary.json` 保存各例和总体均值，MP4 单独落盘。DiT 为 8 步 transformer forward 的累计值。服务端时间覆盖视频编码等环节，`other_server_s` 为服务端时间减去三段已测时间的差值。HTTP 端到端耗时从发请求到读完整 MP4。`http_minus_server_s` 是两种计时的差值。Profiler 包含设备同步，A/B 正式时延使用关闭 profiler 的基线命令。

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

用 [AISBench Standard](https://ais-bench-benchmark.readthedocs.io/zh-cn/latest/extended_benchmark/lmm_generate/vbench.html) 给已生成的 11 条视频评分。复用 `eval_vbench/AISBench`、`eval_vbench/.venv` 和已补齐的评测权重缓存。基线使用 AISBench 提交 `6af960100be4ba9e41c26f9676284bd3d77c7557`。脚本默认用物理 7 号卡，可通过 `CUDA_VISIBLE_DEVICES` 选择空闲卡。

```bash
PROJECT="$HOME/LMM/gaohl/project/Video_ST/LingBot_910C_Competition"
bash scripts/score_vbench_mini.sh \
  "$PROJECT/eval_vbench/results/aisbench_mini01_omni_baseline"
```

### H100 画质基线（2026-12-06）

| 指标 | 分数 |
|---|---:|
| VBench Quality | 83.19 |
| VBench Semantic | 61.93 |
| VBench Total | **78.93** |

11 条 prompt，每条生成一条视频，覆盖 16 个评分维度。基线评分任务耗时约 3 分 08 秒。[各维度与汇总 CSV](../benchmarks/h100_omni_dmd_vbench_mini01.csv)

CSV 按 H100 终端的实际评分输出记录。原始逐视频结果、评分日志和汇总位于服务器 `eval_vbench/results/aisbench_mini01_omni_baseline/scoring.uhw2u8/work/20261206_023659/`。其中 `object_class` 和 `scene` 汇总为 0.00，逐视频识别输出仍待核对。该分数用于 H100 同口径回归，赛事成绩以赛方 A3 上的评测为准。

### H100 分段耗时实测（2026-12-06）

单张 H100，Omni + 原版 8 步 DMD，开启 DiT 逐层 CPU offload 与 VAE tiling。三例共 15 次请求，每例前 2 次热身，后 3 次计入均值。时长单位为秒。

| 用例 | 文本编码 forward | DiT forward 合计 | VAE 解码 | 服务端其余 | 服务端合计 | HTTP 端到端 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| example_1 | 0.135 | 22.283 | 6.962 | 0.373 | 29.753 | 29.757 |
| example_2 | 0.135 | 22.474 | 6.951 | 0.380 | 29.940 | 29.943 |
| example_3 | 0.136 | 23.001 | 6.962 | 0.383 | 30.481 | 30.485 |
| 三例平均 | 0.135 | 22.586 | 6.958 | 0.379 | 30.058 | 30.061 |

DiT 和 VAE 分别占服务端时延的 75.1% 和 23.1%。当前采样只测出阶段总耗时，DiT 内 CPU→GPU 搬运、等待和 GPU 计算各占多少仍需用时间线确认。正式 A/B 仍沿用关闭 profiler 的 **30.079 秒** HTTP 基线。下面的 CSV 按 H100 终端给出的真实 `summary.json` 数值记录。

[分段耗时 CSV](../benchmarks/h100_omni_dmd_stage_profile.csv)

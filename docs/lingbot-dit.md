# LingBot-Video DiT 诊断与优化

H100 基线 vLLM-Omni 0.34.0 + 原版 8 步 DMD，832×480、121 帧、24 fps，guidance 1.0，shift 3.0。DiT 8 步累计 22.586 秒，VAE 解码 6.958 秒。分段探针的 HTTP 端到端为 30.061 秒，正式速度对照用此前关闭 profiler 测得的 30.079 秒。[原始分段汇总](../benchmarks/h100_omni_dmd_stage_profile.csv)

## 采集 H100 DiT 逐步时间线

释放 7 号卡和端口 8099 后，在一个终端启动。需要系统已有 NVIDIA Nsight Systems CLI（`nsys`）。脚本在已有的 DMD overlay 里加 NVTX 标记，覆盖单卡、guidance 1.0 的单次 transformer forward 分支。

```bash
cd "$HOME/LMM/gaohl/project/Video_ST/repo"
git pull --ff-only
PROJECT="$HOME/LMM/gaohl/project/Video_ST/LingBot_910C_Competition"
TRACE="$PROJECT/outputs/dit_nsys_$(date +%Y%m%d_%H%M%S)"
printf '%s\n' "$TRACE"
CUDA_VISIBLE_DEVICES=7 bash scripts/trace_h100_dit.sh "$TRACE"
```

另开终端，服务就绪后只发 `example_1` 的两次热身和一次正式请求。请求完成后保留服务进程，先显式停止 Nsight 会话以生成报告。

```bash
cd "$HOME/LMM/gaohl/project/Video_ST/repo"
PROJECT="$HOME/LMM/gaohl/project/Video_ST/LingBot_910C_Competition"
python3 scripts/profile_h100.py \
  --prompts "$PROJECT/datasets/t2v" --case example_1 --warmups 2 --repeats 1 \
  --output "$PROJECT/outputs/dit_nsys_http_$(date +%Y%m%d_%H%M%S)"
```

在第二个终端执行，传入第一个终端打印的 `TRACE` 路径。它使用启动时记录的 `nsys` 绝对路径，所以两个终端的虚拟环境可以不同。看到表格后再关闭第一个终端中的服务。

```bash
TRACE="/实际的/dit_nsys_时间戳目录"
bash scripts/trace_h100_dit.sh --finish "$TRACE"
```

`analysis/summary.md` 和 `steps.csv` 记录最后 8 个 NVTX 区间的 wall time、GPU kernel 忙碌时间、H2D 忙碌时间、重叠、无 kernel 重叠的 H2D、未归因间隔和 H2D 传输量。`kernels.csv` 按核函数名称给出累计耗时与调用次数。GPU 活动按 CUDA API correlation 与进程归属匹配，线程外提交、缺失的 graph 活动或未采集的活动可能不在归因中。H2D 包含该区间内捕获的各类主机到设备复制，不能仅凭字节数将每笔复制归到权重。无重叠 H2D 是时间线观察值，未做依赖分析。Kernel 累计值受并行影响，跨步骤时间也可能重叠。该诊断运行带 profiler，正式 A/B 使用常规基线脚本。

## H100 时间线实测（2026-12-06）

`example_1` 两次热身后采集一次，使用单卡 H100 和 DiT 逐层 offload。下表是测量请求的 8 个标记区间的单步均值，原始数值来自服务器终端输出。

| 指标 | 单步均值 |
| --- | ---: |
| NVTX 区间 wall time | 2,814.61 ms |
| GPU kernel 忙碌时间 | 2,796.09 ms |
| H2D 忙碌时间 | 1,092.57 ms |
| H2D 与 GPU kernel 重叠 | 1,089.92 ms |
| H2D 无 GPU kernel 重叠 | 2.65 ms |
| 未归因时间 | 15.47 ms |
| H2D 传输量 | 55.97 GiB |

超过 99.7% 的已归因 H2D 时间与至少一个 GPU kernel 同时发生。搬运量大，但观察到的无 kernel 覆盖时段很短。时间重叠仍可能造成资源争用，也可能覆盖局部权重依赖。现有 kernel CSV 的 `device_kernel` 短名合计 13.069 秒，合并了多个 CUDA 实例，需看完整符号后分类。`triton_poi_fused_floor_divide_index_4` 累计 2.970 秒、384 次，与源码里专家重排时的 `sorted_positions // top_k` 和 token gather 匹配。逐步 CSV 记录的是单次请求的 timeline 区间汇总，正式 A/B 仍以关闭 profiler 的 HTTP 基线 30.079 秒为对照。

[逐步时间线 CSV](../benchmarks/h100_omni_dmd_dit_nsys.csv)

同一份 SQLite 可重新汇总出包含 CUDA 完整符号的 `kernels_full.csv`，无需重新采集：

```bash
python3 scripts/summarize_dit_trace.py "$TRACE/lingbot_dit.sqlite" --output "$TRACE/analysis"
```

### 首个 MoE 单变量 A/B

`LINGBOT_MOE_GATHER=index_select` 只在 overlay 中把专家重排 gather 从高级索引改成 `torch.index_select`。输入索引来自路由位置整除 `top_k`，处于合法范围。对照组用默认的 `advanced`，两组均保持 layerwise offload、原 DMD 和相同输入，关闭 profiler 后按三例各五次的基线口径取后 3 次均值。两种 Python 写法有可能落到相同的 Inductor kernel，这一组用于实测确认。切组前停止当前基线服务。

```bash
# A：启动后在另一终端运行 bench_baseline.py
CUDA_VISIBLE_DEVICES=7 LINGBOT_MOE_GATHER=advanced bash scripts/start_h100_baseline.sh
# B：停止 A 后启动，再用同样的命令测到另一输出目录
CUDA_VISIBLE_DEVICES=7 LINGBOT_MOE_GATHER=index_select bash scripts/start_h100_baseline.sh
```

#### H100 MoE gather 首轮结果（2026-12-06）

单张 H100，关闭 profiler，`example_1` 每组 5 次请求，取后 3 次平均完整 MP4 HTTP 时延。

| 方案 | 后 3 次平均时延 | 相对 A 的时延变化 |
| --- | ---: | ---: |
| A · 高级索引 | 29.741 s | — |
| B · `torch.index_select` | 29.819 s | +0.078 s（+0.26%） |

本轮未观察到端到端收益，默认保留高级索引。B 后 3 次为 29.813、29.828、29.816 秒；单例单轮结果不足以判定稳定回退，两种写法的 kernel 是否相同也尚待核对。服务端结果目录为 `outputs/moe_gather_ab_20261206_091024/`。下一步用已有 SQLite 的完整符号拆解累计 13.069 秒的 `device_kernel`。

## 去噪代码入口

| 位置 | 作用 |
| --- | --- |
| [Omni LingBot pipeline](https://github.com/vllm-project/vllm-omni/blob/v0.34.0/vllm_omni/diffusion/models/lingbot_video/pipeline_lingbot_video.py#L711-L817) | 取 timestep，送入当前 latent 和 prompt 条件，更新 latent |
| [Omni LingBot transformer](https://github.com/vllm-project/vllm-omni/blob/v0.34.0/vllm_omni/diffusion/models/lingbot_video/lingbot_video_transformer.py#L806-L995) | token 化与位置编码、逐 block 去噪、输出投影 |
| [Omni LingBot block](https://github.com/vllm-project/vllm-omni/blob/v0.34.0/vllm_omni/diffusion/models/lingbot_video/lingbot_video_transformer.py#L654-L698) | 调制、joint attention、MoE 或 dense FFN、残差 |
| [Robbyant DMD scheduler](https://github.com/Robbyant/lingbot-video/blob/dd5c231e793406c6a8893e9e4307008a9c2adfe4/lingbot_video/scheduling_dmd_student.py#L142-L180) | 采用高噪声 DDIM ancestral / 低噪声 Euler 更新 |
| [本项目 DMD overlay](../scripts/prepare_dmd_overlay.py) | 将已安装 Omni 管线切换到比赛学生 checkpoint 对应的 scheduler，并可选插桩 |

单卡 T2V 且 guidance 1.0 时，每步做一次 DiT forward，取预测速度 `v` 后让 scheduler 更新：

```python
# Pseudocode for the current conditional-only path.
for timestep in scheduler.timesteps:
    velocity = dit(latent, timestep_batch(timestep), prompt_embedding, prompt_mask)
    latent = scheduler_update(velocity, timestep, latent, request_generator)
```

## 免训练缓存的接入位置

先试 [Cache-DiT](https://docs.vllm.ai/projects/vllm-omni/en/v0.34.0/design/feature/cache_dit/) 的 block 残差复用方向。命中依赖 block adapter 和实际跳过的 block 数。Omni 0.34.0 的 LingBot transformer 声明了 `blocks` 用于 offload，但没有声明 Cache-DiT adapter，Omni 会回退到 Cache-DiT 的内置注册表。参数启动仅用于验证能否注册和命中。若失败，再针对 LingBot block 的单张量输入/输出接 adapter，保持 DMD scheduler 和 RNG 路径一致。

[MeanCache 公开实现](https://github.com/UnicomAI/MeanCache) 用区间平均速度减少逐点预测复用时的误差，公开目录覆盖 Qwen-Image、Z-Image。LingBot 的 8 步、shift 3.0 配置中前 7 个 sigma 起点达到 0.5，高噪声步都取独立噪声样本。最后一步是 Euler。不能把含随机创新的 `(z_next - z) / (sigma_next - sigma)` 直接作为可跨步复用的平均速度，且本配置没有连续两个纯 Euler 区间供朴素迁移。若做 scheduler-aware MeanCache，先在真实 8 步轨迹上固定 seed 收集 `v`、`sigma` 和 DDIM 的 `prev_mean` / `std`，离线比较预测误差。再单独试一次有上限的复用，保留原 scheduler 和同样的随机数消费。每组用同一份 11 条 Mini 1% 做质量回归。

## 优化顺序

| 优先级 | 方案 | 当前版本结论和验证点 |
| --- | --- | --- |
| 1 | 模块级 CPU offload | v0.34.0 可选。用下面的命令做单变量 A/B；正式规格是否放得进单卡需要实测。 |
| 2 | Dense attention 后端 | 检查默认实际选中的后端和 kernel。比较只在不同后端确实生效时进行。 |
| 3 | Cache-DiT 参数 smoke | `--cache-backend cache_dit --enable-cache-dit-summary`。看到兼容注册、有非零跳过、时延下降后再跑 11 条质量。TeaCache/MagCache/SeaCache 当前未验证 LingBot 的探针与阈值。 |
| 4 | 量化 | 当前 Omni LingBot 构造函数显式拒绝 quantization。需要适配投影和稀疏专家权重加载。若 H2D 占优，先验证权重压缩是否减少实际传输；若 MoE/GEMM 占优，再量测量化核。 |
| 5 | 稀疏注意力 | 若 attention 占比足够，再验证 joint text/video、RoPE、packed mask 和时间跨度的适配。Ascend RainFusion 的 Wan 示例与 LingBot 兼容性需分别验证。 |

当前 LingBot 构造函数也显式拒绝 `resident_layers` 或 allgather 所触发的 distributed layerwise offload。模块级 CPU offload 候选可这样启动，启动和请求确认为正式规格后，用 `bench_baseline.py` 跑相同的三例：

```bash
CUDA_VISIBLE_DEVICES=7 LINGBOT_OFFLOAD_MODE=module bash scripts/start_h100_baseline.sh
```

[Omni 0.34 CLI](https://docs.vllm.ai/projects/vllm-omni/en/v0.34.0/cli/serve/) · [Dense/Sparse Attention](https://docs.vllm.ai/projects/vllm-omni/en/v0.34.0/user_guide/diffusion/attention_backends/) · [Ascend RainFusion](https://docs.vllm.ai/projects/vllm-omni/en/v0.34.0/user_guide/diffusion/attention_backends/rainfusion/)

[外部方案参考：A3 单物理卡双 Die、混合量化和双 Die VAE](ascend-a3-dual-die-reference.md)

# A3 单物理卡双 Die 方案参考

记录日期：2026-12-06。来源是公开的 LingBot-Video-Ascend-A3 参赛目录，逐项记录已披露的方案和证据。原仓固定提交为 `e58482075423036bc8130c2b59dd133ef8b6dd0b`。

## 核心思路

| 环节 | 对方做法 | 可借鉴点 |
| --- | --- | --- |
| 启动和硬件 | 一张 A3 物理卡暴露两个逻辑 NPU Die。启动入口探测设备，双 Die 时启动两个 HCCL rank。Rank 0 处理请求和文本编码，另一 rank 协同推理。 | 进入赛事容器后，先核对可见 Die 数、HBM 和 HCCL，再决定并行方案。 |
| DiT 和 MoE | attention 使用 Ulysses 序列并行。48 层 MoE 中，前 6 层、后 6 层保留 BF16 和 EP=2；中间 36 层用 SP=2、W8A8 和融合 MoE，每个 Die 计算本地 token。 | 逐层看量化敏感性。将专家通信、W8A8、融合 router 各做独立对照，区分收益来源。 |
| Attention | 首步全量计算。后续按去噪步提高 RainFusion 稀疏率，并在单个请求内对部分层和步骤复用 BF16 attention 输出，结合 Taylor 一阶外推。 | 将稀疏和近似复用分开评估，固定已验证的采样轨迹。正式启用请求内缓存前确认赛规口径。 |
| VAE 和 MP4 | 沿空间维分片在双 Die 上解码，走 YUV420p/PyAV 编码路径。 | 单独测 VAE 和编码，保留从发请求到读完 MP4 的统一总时延。 |

## 基线与端到端时延记录（2026-12-07）

| 来源 | 对照项 | example_1 | example_2 | example_3 | 三例均值或报告值 | 计时口径 |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| 我方 H100 | 单卡 Omni + 原版 8 步 DMD 基线 | 29.752 s | 29.964 s | 30.521 s | **30.079 s** | HTTP 请求发出到完整 MP4 返回，每例 5 次取后 3 次 |
| 赛题说明 | A3 参考时延 | — | — | — | 约 135 s | 赛题给出的参考值 |
| 对方 A3 自测 | 纯 BF16 + FP32 VAE 对照 | — | — | — | 92.240 s | 离线 pipeline E2E |
| 对方 A3 自测 | 单物理卡双 Die 优化候选 | 15.284 s | 15.421 s | 15.796 s | **15.500 s** | HTTP 完整 MP4 返回，每例 5 次取后 3 次，单服务进程 |
| 我方 A3 | BF16 基线 | — | — | — | 待实测 | 按赛题统一 HTTP 口径 |

A3 候选相对于 135 秒参考值和 92.240 秒离线对照，数值上分别是 8.71× 和 5.95×。A3 同硬件、同 HTTP 计时边界下的 BF16 加速比待测。对方的画质数字来自自定义 14 维自测，官方 16 维准入未核实。

[我方 H100 基线](h100-baseline.md)

## 自测结果与复核点

| 项目 | 来源仓披露 |
| --- | --- |
| 画质自测 | 14 维自测 Total **0.766685 → 0.773185**；使用三条性能 prompt，排除了 human_action 和 color。赛事要求的官方 16 维准入尚未确认。 |
| 采样器 | 源码加载 DMD 蒸馏权重并执行 8 步，默认双 Die 路径初始化的是 `FlowUniPCMultistepScheduler`。我方 A3 基线应先核对赛题要求和原版 DMD 的实际采样序列，再比较优化结果。 |
| 平台状态 | 已核对公开仓内的代码、成绩文件和测试材料。正式投稿状态、平台评分以及 `15.500` 秒对应版本的独立复跑均未核实。 |

我方进入 A3 环境后可优先复现 **BF16 + 双 Die**，锁定同一采样器和计时边界。后续按 MoE 并行与量化、attention、VAE 分项记录实际收益，画质以赛方套件和 BF16 基线为准。H100 实验当前保持暂停。

[原仓部署与成绩](https://gitcode.com/weixin_47449709/LingBot-Video-Ascend-A3/blob/e58482075423036bc8130c2b59dd133ef8b6dd0b/LingBot-Video/README.md) · [优化与消融说明](https://gitcode.com/weixin_47449709/LingBot-Video-Ascend-A3/blob/e58482075423036bc8130c2b59dd133ef8b6dd0b/LingBot-Video/optimization.md) · [双 Die worker](https://gitcode.com/weixin_47449709/LingBot-Video-Ascend-A3/blob/e58482075423036bc8130c2b59dd133ef8b6dd0b/LingBot-Video/src/dual_die_worker.py) · [作者自测结果](https://gitcode.com/weixin_47449709/LingBot-Video-Ascend-A3/blob/e58482075423036bc8130c2b59dd133ef8b6dd0b/LingBot-Video/results.csv)

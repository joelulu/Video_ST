# 昇腾视频生成大模型调优大赛 · Atlas A3 真机开发与冲榜任务书

> **给容器内 Agent 的说明**：请先通读本任务书，确认本机已升级为 **Atlas 900 A3（8 卡 16 Die）真机环境**，且**后续全部代码、实验配置、压测日志、VBench 评测结果与交付产物统一落盘至 GitHub 仓库 `https://github.com/joelulu/Video_ST`**。容器就绪后，从**阶段 0**开始按顺序推进；每完成一个阶段或一次单变量实验，按第五节格式汇报实测数据并同步提交至 `Video_ST`。

---

## 一、项目目标与赛规红线

- **赛事**：昇腾视频生成大模型调优与 AI 创意应用大赛（线上模型调优赛道，**2026-12-15 截止**，每日最多提交 3 次）。
- **固定模型**：`robbyant/lingbot-video-moe-dmd-30b-a3b`
  - 架构：30B 总参 / 3B 激活，48 层 MoE（128 routed experts + 1 shared expert，Top-8，hidden 2048，expert intermediate 768），BF16 权重约 `65.8 GiB`，8 步 DMD 蒸馏。
  - Wan latent `[1, 16, 31, 60, 104]`，patch `[1, 2, 2]` → `48,360` 视频 tokens + 文本 tokens（joint sequence 约 `49,213–49,996`）。
- **固定生成规格**：
  - `width=832`、`height=480`、`num_frames=121`、`fps=24`（≈ 5.04s）
  - `num_inference_steps=8`、`guidance_scale=1.0`、`flow_shift=3.0`
  - **必须接收结构化 JSON prompt**（`caption.comprehensive_description.scene_content_description` + `camera_movement_description` + `duration`），纯文本会静默出花图。
- **核心评审口径**：
  1. **质量准入（硬门禁）**：`VBench-1.0-mini`（**覆盖完整 16 维**），`vbench_total` 相对官方 BF16 基线的降幅 **必须 `< 1%`**（阶段 1 目标 `< 0.5%`，阶段 2 严守安全余量 `< 0.8%`）。
  2. **性能排名**：官方固定 3 个 case（`assets/cases/t2v/{example_1,example_2,example_3}/prompt.json`），**同一服务进程无重启**，每 case 连续跑 5 次取**后 3 次均值**，再求三 case 等权均值；计时从发出 HTTP 请求到完整收到以 `ftyp` 开头的 `mp4` 响应体（E2E 秒）。
  3. **绝对红线**：
     - 严禁跨请求 prompt / latent / attention / MP4 缓存或回放；严禁替换或篡改评测用例；
     - 参赛 AtomGit 模型仓在 **2026-12-15 截止前必须保持私密**；同时请确认主开发仓 `https://github.com/joelulu/Video_ST` 在截止前同样保持 **Private（私密）**，避免冲榜代码泄露；
     - **不得照搬他人公开仓库代码**，必须独立干净实现，确保赛后人工复审与可复现性通过。
- **HTTP 接口规范**（默认监听 `http://127.0.0.1:8099`）：
  - `GET /health`：就绪返回 `200` + `{"status":"healthy","model":"lingbot-video-moe-dmd-30b-a3b"}`（未就绪返回 `503`）。
  - `GET /v1/models`：返回 `{"object":"list","data":[{"id":"lingbot-video-moe-dmd-30b-a3b"}]}`。
  - `POST /v1/videos/sync`：`multipart/form-data` 提交结构化 `prompt` 与上述固定生成参数，同步返回完整 `video/mp4` 二进制体（以 `ftyp` box 开头）。
- **最终提交目录结构**（赛方要求根目录固定 `LingBot-Video/`，在 `Video_ST` 中独立维护，提交时直接同步至 AtomGit）：
  ```text
  LingBot-Video/
  ├── README.md            # 环境准备、启动命令、复现步骤
  ├── start.sh             # 统一启动入口（接收模型目录/输出目录），提供 POST /v1/videos/sync
  ├── inference.py         # 完整推理适配与优化实现，默认监听 127.0.0.1:8099
  ├── results.csv          # 性能报告（case + e2e_latency_seconds）
  ├── metrics.csv          # 精度准入申报（model,dataset,metric,value）
  ├── logs/                # 服务启动、就绪检查、接口调用、压测命令与每次请求明细日志
  ├── optimization.md      # 瓶颈分析、优化方法、优化前后 E2E 变化、复现步骤
  ├── result.png           # 真实运行结果截图（模型标识、E2E 时延、运行环境）
  ├── npu_device_call.png  # 真实 NPU 设备调用截图（型号、编号、进程、显存/利用率）
  └── src/                 # 框架优化代码或补丁
  ```

---

## 二、本机实测环境与四条开发硬约束

### 2.1 本机硬件与软件实测配置（2026-12-07 实测）

| 维度 | 实测规格 | 对开发的意义 |
| :--- | :--- | :--- |
| **NPU 型号与数量** | **8 × Ascend 910 A3 (`9382`, Board `0xb1`)，每卡双 Die，共 16 个逻辑/物理 Die（Phy-ID `0–15`）** | **本机即官方评测同款 A3 真机**，可直接 1:1 实测真实 A3 时延与算子，无需先在 910B2 模拟再盲迁 |
| **HBM 显存** | 每 Die **64 GiB**（`65536 MB`, 1600 MHz），总计 `1 TiB` HBM，全部空闲 | 实测仍须将单 Die 峰值控制在 `≤ 57–58 GiB`（对齐官方 A3 单 Die `61.27 GiB` 可用上限） |
| **互联拓扑** | 同卡双 Die `(0,1),(2,3),…,(14,15)` 为 **SIO** 直连；跨卡为 **HCCS_SW** | 单卡双 Die 推理必须绑定**同一张物理卡的相邻双 Die**（如 `0,1`），走真实 SIO 带宽 |
| **CPU / 内存** | `aarch64` **320 核**（8 NUMA 节点 × 40 核）；**2.0 TiB RAM**（可用 `1.9 TiB`） | CPU 编码（PyAV/`libx264`）与多路并发数据预处理完全无瓶颈 |
| **系统与容器基础** | Huawei Cloud EulerOS 2.0 (`5.10.0-182`, `aarch64`)；`npu-smi 25.5.1` / Firmware `7.8.0.6.201`；宿主机 `CANN 8.5.2`、`Docker 27.2.0`、`Ascend-Docker-Runtime` | 建议容器镜像直接使用官方评测同源 **`quay.io/ascend/vllm-omni:v0.34.0-a3`**（阶段 0 核验实际容器镜像 tag 与库版本） |
| **存储** | NFS `/data/mllm_test/joe/tools`（`49T` 总量 / `46T` 可用）；本地 `/dev/sda2`（`1007G` / `885G` 可用） | 足够同时存放 65.8 GiB BF16 权重、W8A8 量化权重与多轮 VBench 中间视频 |

### 2.2 八卡十六 Die 分工规划（最大化迭代吞吐）

- **NPU 0（Die `0,1`，SIO）**：**基准性能压测专用卡**——保持完全独占无干扰，所有进入主线的 3×5 HTTP E2E 官方口径测速均在此卡复测。
- **NPU 1–3（Die `2,3` / `4,5` / `6,7`，各自 SIO）**：**并行单变量 A/B 消融实验组**——可同时对比不同 W8A8 层配比、稀疏注意力阈值、请求内缓存步策略。
- **NPU 4–7（Die `8,9` / `10,11` / `12,13` / `14,15`，各自 SIO）**：**并行 VBench-1.0-mini 16 维评测池**——将 VBench-1.0-mini prompt 集拆片并行出片与 AISBench 评分，大幅缩短每次实验的完整 16 维质检周期。

### 2.3 四条开发硬约束

1. **环境隔离**：所有代码、补丁、实验与输出全部放在容器挂载的 `Video_ST` 工作目录内；**严禁直接修改镜像内 `/vllm-workspace/vllm-omni` 源码目录**（通过 `PYTHONPATH` overlay 或启动期 monkey-patch 注入）；不要向 `/root` 写持久化文件或配置。
2. **双 Die 规格严格对齐官方单卡**：所有参赛性能与显存验收实验均严格锁定**同卡双 Die**（如 `ASCEND_RT_VISIBLE_DEVICES=0,1`，2 HCCL ranks 走 SIO）；**单 Die 峰值显存严格控制在 `≤ 57–58 GiB`**；同时保留 `NPU==1` 单 Die 回退路径。
3. **代理作用域隔离**：容器内本地代理仅在 `git pull/push` 或拉取外网依赖时**按单条命令**传入 `HTTP_PROXY=http://127.0.0.1:17890 HTTPS_PROXY=http://127.0.0.1:17890 NO_PROXY=localhost,127.0.0.1,::1`，**禁止全局 `export` 代理变量**，避免干扰 HCCL、NPU 通信或本地 `127.0.0.1:8099` 压测。
4. **算子探测与健壮回退**：对 CANN / A3 融合算子（如 `npu_moe_gating_top_k`、`npu_moe_init_routing_v2`、`npu_grouped_matmul`、`mindiesd.sparse_attention`）做运行时 `hasattr` / `try-except` 探测与 fallback，保证在 A3 上自动启用满血融合算子，同时兼容镜像或 CANN 小版本波动。

### 2.4 参考资料

- **我方主开发与沉淀仓库**：`https://github.com/joelulu/Video_ST`
  - 已有 H100 单卡基线（layerwise offload 均值 `30.079s`，其中 DiT `22.586s` / `75.1%`、VAE `6.958s` / `23.1%`；AISBench 16 维 VBench-1.0-mini Total `78.93`）、overlay 工具与 16 维 VBench 评测脚本。
- **公开对手参考**（仅用于理解 A3 双 Die 瓶颈、CANN 避坑及必要时用我方 16 维 VBench 摸底验证，**严禁复用或照搬代码**）：
  - `https://gitcode.com/weixin_47449709/LingBot-Video-Ascend-A3`
  - 其报告在 A3 双 Die 自测 HTTP E2E `15.500s`，但存在两点关键风险：① 仅在 3 条性能 prompt 上自测 14 维，未过标准 16 维 VBench-1.0-mini 门禁（且 `aesthetic_quality` 跌 2.23%、`appearance_style` 跌 3.76%）；② 其 `dual_die_worker.py` 疑似使用 `FlowUniPCMultistepScheduler` 而非官方 DMD scheduler，须以官方 pipeline 原生口径为准。

---

## 三、`Video_ST` 仓库落盘规划与 Git 规范

所有代码、实验脚本、单变量实验数据与最终提交包统一落到 **`https://github.com/joelulu/Video_ST`**。

### 3.1 仓库目录规划（兼容已有 H100 资产，不破坏原有路径）

```text
Video_ST/
├── (保留现有 H100 基线脚本 / overlay 工具 / VBench 评测代码)
├── LingBot-Video/                  # 赛方 §5 规范交付目录（独立自包含，可直接同步至 AtomGit 提交）
│   ├── README.md
│   ├── start.sh
│   ├── inference.py
│   ├── results.csv
│   ├── metrics.csv
│   ├── optimization.md
│   ├── result.png
│   ├── npu_device_call.png
│   ├── logs/                       # 最终基线与终版服务启动/压测明细日志
│   └── src/                        # 我方独立干净实现的 A3 优化代码与补丁
├── ascend_a3/                      # 本次 A3 调优专属工程脚本（不污染 LingBot-Video 提交目录）
│   ├── scripts/                    # 容器环境盘点、3x5 HTTP 压测脚本、多卡并行 VBench 调度脚本、Profiler 脚本
│   ├── configs/                    # 各单变量实验配置清单（YAML/JSON）
│   └── docs/                       # 阶段复盘、A3 算子调研、与本任务书同步的计划文档
└── experiments/                    # 全部实验账本与可复现结果（均入 Git）
    ├── EXPERIMENT_LOG.md           # 总实验汇总表（Exp ID、改动、显存、3x5 E2E、16 维 VBench、结论、Commit）
    ├── exp00_bf16_anchor/          # results.csv, vbench_16dim.json, env_info.txt, run.log
    ├── exp01_dual_die_lossless/    # 阶段 1 无损底座完整实测数据
    ├── exp02_*/                    # 阶段 2 每个单变量 A/B 实验独立目录
    └── final_verification/         # 阶段 3 终版长稳压测与 SHA256 校验记录
```

### 3.2 Git 分支、标签与 `.gitignore` 规范

- **分支策略**：
  - `main`：始终保持**最新通过 16 维 VBench 门禁且显存 `≤ 58 GiB`** 的可交付主线；
  - `dev/a3-baseline`、`dev/a3-lossless`、`exp/<exp-id>-<topic>`：阶段开发与单变量实验分支，验收通过（E2E 下降且 16 维 VBench 达标）后合并回 `main`；未通过门禁的实验也保留 `experiments/expXX_*/` 实测记录并合入实验账本，避免重复踩坑。
- **里程碑 Tag**：
  - `v0-a3-bf16-anchor`（阶段 0 官方 BF16 基线 + 16 维 Anchor）
  - `v1-a3-lossless-submit`（阶段 1 保底合规提交版）
  - `v2-a3-speedup-best`（阶段 2 最优冲榜版）
  - `v3-a3-final-freeze`（阶段 3 终版冻结与交付校验版）
- **大文件防护（`.gitignore` 强制规则）**：
  - **禁止入库**：模型权重（`*.safetensors` / `*.bin` / `*.pt`）、批量生成的 VBench 中间视频（`*.mp4`）、大型 profiling trace 原始包、临时缓存；
  - **必须入库**：全部源码、配置、结构化结果（`*.csv` / `*.json`）、关键文本日志（`*.log`）、实验账本 `EXPERIMENT_LOG.md`、以及赛方要求的两张截图（`result.png`、`npu_device_call.png`）。
- **提交频率**：每完成一个阶段或一次单变量实验，立即更新 `experiments/EXPERIMENT_LOG.md` 并将代码与结果 `commit` + `push` 到 `https://github.com/joelulu/Video_ST`。

---

## 四、分阶段执行计划与时间表（2026-12-07 → 2026-12-15）

### 阶段 0：容器初始化、`Video_ST` 对接与 A3 官方 BF16 基线对齐（目标：12-07 晚 – 12-08 上午）
1. **资产与目录盘点**：核查容器内挂载路径中是否已有 `lingbot-video-moe-dmd-30b-a3b` 权重、`lingbot-video` 官方源码（含 `assets/cases/t2v/example_{1,2,3}/prompt.json`）、`VBench-1.0-mini` 数据集及 AISBench 评分环境。
2. **对接 `Video_ST` 仓库**：克隆/拉取 `https://github.com/joelulu/Video_ST`，盘点已有 H100 脚本与 16 维 VBench 评测工具；初始化 `.gitignore`、`ascend_a3/`、`experiments/EXPERIMENT_LOG.md` 和 `LingBot-Video/` 骨架，并将本计划同步入库。
3. **版本与算子基线核验**：记录容器实际镜像版本、CANN、`torch`、`torch_npu`、`vllm_omni`、`mindiesd`、`av` 版本；探测 A3 原生融合算子可用性；核查 `vllm_omni` 中 `LingBotVideoPipeline` 原生默认 scheduler 与 `routed_scaling_factor` / 权重加载行为，确保与赛方 100% 一致。
4. **拉通官方 BF16 Anchor**：
   - 在 **NPU 0（Die `0,1`）** 拉起官方 BF16 基线 HTTP 服务（`:8099`），验证 `/health`、`/v1/models`、`POST /v1/videos/sync`（确认返回 `ftyp` MP4 且画面正常）；
   - 跑通标准 3×5 E2E 测速，同时利用空闲卡（NPU 4–7）并行跑通 **完整 16 维 `VBench-1.0-mini`**，锁定 A3 **BF16 Anchor**（`vbench_quality`、`vbench_semantic`、`vbench_total`）。
5. **阶段 0 落库**：将环境指纹、基线日志、`results.csv`、`vbench_16dim.json` 写入 `experiments/exp00_bf16_anchor/`，提交并 push 到 `Video_ST`，打 tag `v0-a3-bf16-anchor`。

### 阶段 1：A3 双 Die 无损优化底座与保底合规交付（目标：12-08 下午 – 12-09）
独立设计并干净实现 `LingBot-Video/`（`start.sh`、`inference.py`、`src/`）：
1. **双 Die 零 CPU offload + 常驻 HBM**：锁定同卡双 Die（`0,1` 走 SIO，2 HCCL ranks）切分模型，权重转为 NPU 友好格式（如 `FRACTAL_NZ`）常驻 HBM，彻底消除逐层 CPU-NPU offload，同时保留单 Die 回退路径。
2. **Tier 0 无损 NPU 适配与算子融合**：
   - Real-valued 3D RoPE（`int64` 索引 + `npu_rotary_mul(..., rotary_mode="interleave")` 规避 `aclnnMaxDim` / `aclnnIndex` 报错）；
   - 修复 `temb6` 广播不变量 + 48 层向量化 step modulation；
   - `npu_rms_norm`、QKV / shared expert 合并、`npu_swiglu`、文本编码器裁剪（移除无用 visual tower 与 `lm_head`）；
   - `jit_compile=False`，消除冗余 host `synchronize()` 与解码后无谓 collective。
3. **Tier 1 双 Die DiT 并行**：
   - Attention 采用 Ulysses SP=2（保留每 head 完整 49.2K–50K 序列）；
   - MoE 全 48 层 **BF16 EP=2**：**Local-Half FP32 router（必须保留 FP32，防止 top-k 漂移）** + A3 原生 fused MoE router/grouped_matmul 算子（带版本探测 fallback）+ BF16 combine + 预分配 EP workspaces；
   - 输出先在本地投影，再 gather 64-channel patches（通信量缩小 32×）。
4. **Tier 3 双 Die 空间分片 VAE + 流式编码**：
   - Wan 3D VAE 按宽度在双 Die 分片（逐卷积交换真实边界 halo，保留 `npu_rms_norm`，全局 spatial attention gather/reshard）；
   - 每 Die 本地先转 BT.601 limited-range YUV420p 再 gather（像素通信量缩小 4×），配合 pinned ring 与多线程 `libx264` 流式返回 MP4 bytes。
5. **阶段 1 验收与保底落库**：
   - 在 NPU 0（Die `0,1`）完成 3×5 E2E 测速 + NPU 4–7 并行完成 16 维 VBench 验收：要求单 Die 峰值显存 `≤ 58 GiB`、16 维 VBench 降幅 `< 0.5%`；
   - 补齐 `LingBot-Video/` 全套交付件并 push 到 `Video_ST`（tag `v1-a3-lossless-submit`）；建议先向赛方提交 1 次保底版本，尽早验证官方评测链路与分数口径。

### 阶段 2：单变量 A/B 冲榜加速（目标：12-10 – 12-13，冲刺 A3 双 Die `< 15s`）
在阶段 1 无损底座上，依托 **NPU 0 独占测准 + NPU 1–3 并行消融 + NPU 4–7 并行 16 维 VBench** 逐项推进单变量实验，严格执行 **“时延明确下降 + 16 维 VBench 降幅 `< 0.8%` + 显存 `≤ 58 GiB`”** 准入原则：
1. **Exp 2.1 消除剩余隐式同步 & NPU 静态图（ACLGraph）**：
   - 用 Ascend Profiler + 逐模块打点（Text Encoder / DiT Attention / DiT MoE / DiT Comm / VAE / MP4）精确量化耗时分布；
   - 清理 DiT 384 层调用中的 `metadata CPU read`、`mask.all`、scheduler CPU fallback 等隐式同步点，验证 ACLGraph / 图捕获压榨纯无损 dispatch 开销。
2. **Exp 2.2 混合分层 W8A8 MoE**：
   - 采用“边界层保 BF16 EP=2 + 中间层复制 W8A8 做零通信本地 MoE”策略（显著削减 all-to-all 通信与权重访存带宽）；
   - 在 NPU 1–3 上并行扫描边界保护层配比（如首尾各 4 / 6 / 8 / 10 层）及量化粒度，结合 16 维 VBench 选出 Pareto 最优档位（同步关注显存不超 `58 GiB`）。
3. **Exp 2.3 稀疏注意力 + Scheduler-aware 请求内安全缓存**：
   - 接入 A3 原生 MindIE-SD `rf_v2` 阶梯稀疏（Step 0 dense、首 2 层保 dense BF16），扫描稀疏配置对 16 维 VBench（尤其是 `aesthetic_quality` / `appearance_style` / `subject_consistency`）的影响；
   - 结合扩散缓存方法（LeMiCa 路径搜索 / scheduler-aware Taylor 外推），针对 DMD 8 步高噪声特征设计请求内缓存策略——**硬约束：必须在每次请求入口、VAE 解码前、`finally` 块三处强制清零状态，绝对杜绝跨请求缓存**。
4. **Exp 2.4 VAE 与编码链路再挖潜**：
   - 针对剩余 `VAE + YUV + MP4` 耗时，排查分片通信开销、算子融合、精度安全边界，并评估 DVPP 硬件编码或最优 `libx264` preset / 线程参数（确保不损画质且 MP4 头部 `ftyp` 合规）。
5. **Exp 2.5（可选对照）**：在本机 A3 上用标准 16 维 VBench 摸底公开参考方案真实精度与速度，明确竞争水位（严禁复用代码）。
6. **每轮落库**：每个单变量实验无论是否合入主线，均将实测结果写入 `experiments/exp02_*/` 与 `experiments/EXPERIMENT_LOG.md` 并 push 到 `Video_ST`；阶段结束将最优组合合并至 `main` 并打 tag `v2-a3-speedup-best`。

### 阶段 3：终版冻结、稳定性核验与提交闭环（目标：12-14，留 12-15 缓冲）
1. **无重启长稳与红线核验**：在 NPU 0（Die `0,1`）单进程无重启连续执行多轮全量压测（含 3×5 官方口径 + 混合 prompt 顺序测试），确认无显存泄漏、无跨请求状态污染、每次输出独立稳定。
2. **全套交付物一致性审计**：核验 `LingBot-Video/` 下 `README.md`、`start.sh`、`inference.py`、`src/`、`results.csv`、`metrics.csv`、`logs/`、`optimization.md`、`result.png`、`npu_device_call.png` 的模型标识、数值、截图、日志与 SHA256 完全一致。
3. **双仓收口与最终提交**：
   - 冻结终版推送至 `https://github.com/joelulu/Video_ST`（打 tag `v3-a3-final-freeze`）；
   - 将 `LingBot-Video/` 干净同步至赛方私密 AtomGit 仓，完成最终线上提交与复现确认。

### 里程碑总览

| 日期 | 阶段 | 核心产出 | `Video_ST` Tag |
| :--- | :--- | :--- | :--- |
| **12-07 – 12-08 上午** | 阶段 0 | A3 环境盘点、官方 BF16 3×5 E2E 基线 + 16 维 VBench Anchor | `v0-a3-bf16-anchor` |
| **12-08 下午 – 12-09** | 阶段 1 | A3 双 Die 无损底座 + 合规保底版 `LingBot-Video/`（显存 `≤ 58 GiB`, VBench 降幅 `< 0.5%`） | `v1-a3-lossless-submit` |
| **12-10 – 12-13** | 阶段 2 | 静态图/W8A8 MoE/稀疏注意力/请求内缓存/VAE 单变量 A/B 冲榜（目标 `< 15s`, VBench 降幅 `< 0.8%`） | `v2-a3-speedup-best` |
| **12-14（12-15 缓冲）** | 阶段 3 | 长稳压测、交付物一致性校验、AtomGit 最终提交 | `v3-a3-final-freeze` |

---

## 五、单变量实验记录与汇报规范

每次向用户汇报阶段进度或单个实验结果，统一附上以下 **6 项实测信息**，并同步记录到 `Video_ST/experiments/EXPERIMENT_LOG.md`：

1. **改动点与开关**：修改的模块/文件、环境变量及实验编号（`expXX`）；
2. **显存占用**：`npu-smi` 实测同卡双 Die 峰值显存（明确标注使用的 Die 编号及是否 `≤ 58 GiB`）；
3. **HTTP E2E 时延**：NPU 0（Die `0,1`）实测 `example_1` / `example_2` / `example_3`（每例 5 次取后 3 次均值）及三例总均值（单位：秒），附分段耗时（Text / DiT / VAE / MP4）；
4. **VBench 精度**：标准 **16 维 `VBench-1.0-mini`** 的 `vbench_quality`、`vbench_semantic`、`vbench_total` 及相对 A3 BF16 Anchor 的降幅（%），并标注跌幅最大的前 2 个子维度；
5. **Git 落盘记录**：已提交至 `https://github.com/joelulu/Video_ST` 的分支、Commit SHA 及对应的结果/日志文件路径；
6. **结论**：是否合入 `main` 主线 + 下一步单变量实验计划。

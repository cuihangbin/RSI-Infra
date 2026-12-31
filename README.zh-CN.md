<div align="center">

<a href="https://cuihangbin.github.io/RSI-Infra/"><img src="site/assets/banner.svg" width="100%" alt="RSI-Infra · Multi-agent optimization for LLM inference"></a>

**[English](README.md) · [项目官网](https://cuihangbin.github.io/RSI-Infra/?lang=zh) · [实验回放](https://cuihangbin.github.io/RSI-Infra/?lang=zh#demo) · [排行榜](https://cuihangbin.github.io/RSI-Infra/?lang=zh#benchmark) · [接入指南](docs/runners.zh-CN.md) · [Apache 2.0](LICENSE)**

</div>

# RSI-Infra

**让四个专家协同优化 SGLang 和 vLLM 推理。** 一台实例缓存了大部分输入，但排队很长。另一台几乎空闲，却要重新计算前缀。RSI-Infra 让网关、调度、引擎和算子专家提出方案，再以符合延迟要求的有效吞吐量筛选组合。

## 推理实验手记

[**02 · 单独调参都不达标，哪两层一起改才行？**](https://cuihangbin.github.io/RSI-Infra/notes.html?lang=zh) 并排回放两轮 CPU 模拟。复用历史后，优胜组合从第 8 次提前到第 6 次出现。两轮都评估了全部 14 个候选。[分享你的反例](https://github.com/cuihangbin/RSI-Infra/issues/new?template=workload.yml)。

### 01 · 单卡 H20 案例 · DMTP 推测解码

为什么每轮接受了更多 Token，每秒输出的 Token 却更少？RSI-Infra 维护者在 [vLLM #71185](https://github.com/vllm-project/vllm/pull/71185) 中用 Qwen3.8-27B（BF16、TP1）在 GSM8K 上对比了两种推测解码方法。DMTP 和 DFlash2 每轮都起草 7 个 Token。下表给出输出吞吐量和两个基线下的相对表现。

| 并发 | 仅目标模型 (tok/s) | DFlash2 (tok/s) | DMTP (tok/s) | DMTP 相对仅目标模型 | DMTP 相对 DFlash2 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 52.80 | 273.48 | 258.79 | 4.90× | −5.4% |
| 8 | 359.34 | 1184.89 | 1150.06 | 3.20× | −2.9% |
| 32 | 1032.59 | 1247.66 | 1184.53 | 1.15× | −5.1% |

并发为 1 时，恢复 MTP 残差后，平均接受长度从 6.018 升至 6.324，略高于 DFlash2 的 6.264。原生 MTP 步骤仍以 eager 模式运行。下一步可以单独对比该步骤在 CUDA Graph 捕获前后的耗时，检验它对吞吐差距的影响。

[交互查看准确率和消融实验](https://cuihangbin.github.io/RSI-Infra/dmtp.html?lang=zh) · [查看 12 行汇总数据](site/dmtp-h20.csv)

数据来自 PR 中的解码方法对比。由于缺少 P99 延迟数据和独立复测报告，本案例暂不参与排名。

## 31 秒看懂一次内核实验

[![从性能分析、C 内核生成到复测与本地预发布的 CPU 轨迹](site/assets/demo.gif)](https://cuihangbin.github.io/RSI-Infra/?lang=zh#demo)

上图根据一次本机 RMSNorm 实验记录制作，省略计时数据。[交互版](https://cuihangbin.github.io/RSI-Infra/?lang=zh#demo)可以暂停、拖动或逐步查看实际补丁。

## 参数搜索快速开始

CPU 演示只需 Python 3.9 及以上版本的标准库，无需 GPU、模型权重或 API 密钥。

```bash
git clone https://github.com/cuihangbin/RSI-Infra.git
cd RSI-Infra
python3 -m rsi_infra examples/dual-tp4.json --out runs/first.json
python3 -m rsi_infra examples/dual-tp4.json --history runs/first.json --out runs/second.json
```

双 TP4 示例使用合成负载，仅用于检查协调逻辑，不参与公开排名。每次使用新的报告路径。

## MoE 并行策略搜索与 GPU 性能分析

```bash
python3 -m rsi_infra plan examples/moe-8gpu.json --out runs/plan.json
python3 -m rsi_infra profile examples/gpu-window.csv
```

示例使用假设参数，离线仅估算显存与 Attention 通信量。接入外部压测后，按满足 SLO 的请求吞吐对比 TP、DP、EP 与独立实例数。每个复验种子都按 A→B→B→A 的顺序验证，同一候选在正反两种顺序下都达标才推荐。可加 `--profile-gpus 0,1` 采集本机 GPU 指标。详见[运行指南](docs/parallelism.md)。

## 0.2 新增源码和内核实验

[源码实验指南](docs/evolution.zh-CN.md)提供三种运行方式，分别使用本机 C 编译器、Triton GPU 环境，或模型接口与 Docker。两种策略在同一版源码上竞争，只有通过复测的经验才能用于下一次搜索。

```bash
python3 -m rsi_infra evolve --out runs/native --deploy runs/stage
python3 -m rsi_infra rollback runs/stage
```

本机示例改写 Python RMSNorm 算子，生成并编译 C 内核，再用不同形状的输入校验。预发布只切换本地目录中的版本，正在运行的推理服务不会被修改。

## 公开评测

| 赛道 | 核心指标 | 复现条件 |
| --- | --- | --- |
| 推理服务 | 满足延迟目标的有效吞吐量比 | 两组可比的真实引擎测量 |
| 本机 CPU | RMSNorm 加速比 | C 编译器及 Python |
| Triton GPU | RMSNorm 加速比 | CUDA、PyTorch 与 Triton |

[评测规则](benchmarks/README.zh-CN.md) · [提交可复现实验](https://github.com/cuihangbin/RSI-Infra/issues/new?template=benchmark.yml) · [浏览榜单](https://cuihangbin.github.io/RSI-Infra/?lang=zh#benchmark)

## 四个专家如何协作

```mermaid
flowchart LR
  A[基线回放] --> B[共享指标和延迟目标]
  B --> G[网关]
  B --> S[调度]
  B --> E[引擎]
  B --> K[算子]
  G & S & E & K --> C[协调器]
  C --> D[单项实验]
  D --> F[组合排序与联合实验]
  F --> H[用预留种子复测最优方案]
  H --> I[推荐方案或保留基线]
  F -. 搜索记录 .-> B
```

| 专家 | 负责参数 | 实验内容 |
| --- | --- | --- |
| 网关 | `cache_weight` | 权衡排队时间和前缀复用收益 |
| 调度 | `chunk_tokens` | 调整预填充分块或批次 Token 预算 |
| 引擎 | `memory_fraction` | 调整对应引擎的显存预算 |
| 算子 | `attention` | 从允许的 Attention 后端中选择 |

默认模式枚举配置中允许的值。接入[可选的模型接口](docs/runners.zh-CN.md#模型辅助提案)后，每个参与的角色读取同一份基线、约束和历史得分，从候选中选择一个值并说明预期收益和代价。协调器排除同一参数的冲突写入，串行运行各组实验，避免资源争用。

1. **单项实验**。各配置使用相同的搜索种子。`budget` 限制候选配置数量，基线和最终复测另外计算。`max_width` 设为 1 可只测单项，最多允许四层联动。
2. **组合排序**。对未测组合，按各单项有效吞吐量增益之和排序。已有组合实测记录时优先用该值。`interaction_rps` 等于组合增益减去各单项增益之和，受测量噪声影响。
3. **独立复测**。要求每轮请求零失败、质量通过、P99 首 Token 延迟和每输出 Token 耗时均达标。平均有效吞吐量须严格超过基线并达到 `min_gain`。只让搜索阶段最好的合格方案与基线在预留种子上复测。复测未通过就保留基线。
4. **经验复用**。使用 `--history` 读取此前的搜索成绩，调整下一轮顺序。配置、运行模式和测量脚本必须匹配。硬件、请求、模型或服务版本变化时需更新 `workload_id`。参数模式学习实验优先级。需要修改源码时使用独立的源码实验模式。

### 全局近似索引与局部精确索引

网关为每个实例维护一棵按 Token 块组织的前缀树。请求执行期间固定对应路径，容量不足时优先淘汰最久未使用且引用计数为零的叶节点。模拟器为每个实例另建独立的本地索引，只有本地命中才能跳过对应计算。连接真实实例时，网关始终发送完整输入，KV 缓存的实际复用与回收由引擎决定。

## 接入测试实例

[接入指南](docs/runners.zh-CN.md)包含双实例流式测量、外部脚本协议和模型辅助提案。示例客户端使用已部署的测试实例，启动参数需按本机引擎版本核对。CPU 模拟器假设单实例串行执行、只缓存完整输入块、解码耗时固定，未模拟连续批处理和生成阶段的 KV 增长。

## 参与开发

CPU 测试自动运行。在未关闭的 PR 下单独评论 `/ci run`、`/ci retry` 或 `/ci cancel`，可按权限重跑、重试失败项或取消当前提交的测试。`/benchmark run`、`/profile run` 和 `/rsi run` 仅创建申请，每次使用 GPU 前都需要仓库所有者单独确认。详见[命令权限及私有执行环境](docs/pr-commands.md)。

```bash
python3 -m unittest discover -s tests -v
```

可以从[专家角色](rsi_infra/agents.py)、[协调与验证](rsi_infra/coordinator.py)或[前缀缓存](rsi_infra/cache.py)开始。提交改动时请附复现测试、负载假设，并区分模拟结果和真实服务实测。请勿上传私有请求和密钥。

相关项目包括 [RSIBench-Infra](https://rsibench-infra.github.io/)、[SGLang](https://github.com/sgl-project/sglang) 和 [vLLM](https://github.com/vllm-project/vllm)。RSI-Infra 是独立开源项目。

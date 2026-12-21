# RSI-Infra

**面向 SGLang 和 vLLM 的多智能体推理优化框架** · [English](README.md) · [接入指南](docs/runners.zh-CN.md) · [Apache 2.0](LICENSE)

一台实例已经缓存了大部分输入，但排队很长。另一台几乎空闲，却需要重新计算前缀。下一条请求该发给谁？

RSI-Infra 让网关、调度、引擎和算子四个专家分别提出改动，再由协调器组合验证。它以**每秒满足延迟目标的请求数**衡量收益，输出推荐配置和 JSON 实验记录。发布决策由使用者掌握。

## 0.2 新增源码和内核实验

[源码实验指南](docs/evolution.zh-CN.md)提供三种运行方式，分别使用本机 C 编译器、Triton GPU 环境，或模型接口与 Docker。两种策略在同一版源码上竞争，只有通过复测的经验才能用于下一次搜索。

```bash
python3 -m rsi_infra evolve --out runs/native --deploy runs/stage
python3 -m rsi_infra rollback runs/stage
```

本机示例改写 Python RMSNorm 算子，生成并编译 C 内核，再用不同形状的输入校验。预发布只切换本地目录中的版本，正在运行的推理服务不会被修改。

## 参数搜索快速开始

CPU 演示只需 Python 3.9 及以上版本的标准库，无需 GPU、模型权重或 API 密钥。

```bash
git clone https://github.com/cuihangbin/RSI-Infra.git
cd RSI-Infra
python3 -m rsi_infra examples/dual-tp4.json --out runs/first.json
python3 -m rsi_infra examples/dual-tp4.json --history runs/first.json --out runs/second.json
```

每次运行使用新的报告路径。也可以在虚拟环境里执行 `python3 -m pip install .`，随后用 `rsi-infra` 替代 `python3 -m rsi_infra`。

**先看一个反直觉的结果。** [双 TP4 示例](examples/dual-tp4.json)模拟两个独立实例，每个随机种子生成 160 条请求。五种单项改动都至少有一轮超过了 100 毫秒的 P99 首 Token 延迟上限。把网关和算子的改动放在一起，结果就不同了。

| 搜索阶段的配置 | 各轮最差 P99 首 Token 延迟 | 判定 |
| --- | ---: | --- |
| 基线 | 456.88 毫秒 | 对照 |
| 前缀亲和权重调至 1 | 255.11 毫秒 | 超限 |
| 切换注意力耗时参数 | 145.52 毫秒 | 超限 |
| 两项同时启用 | 36.88 毫秒 | 通过 |

以上数据来自**合成队列模拟**。示例中两个后端的耗时是手工设定的。它没有测量 GPU、TP 通信、模型质量或真实算子性能，不能据此判断哪个后端更快。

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

```bash
python3 -m unittest discover -s tests -v
```

可以从[专家角色](rsi_infra/agents.py)、[协调与验证](rsi_infra/coordinator.py)或[前缀缓存](rsi_infra/cache.py)开始。提交改动时请附复现测试、负载假设，并区分模拟结果和真实服务实测。请勿上传私有请求和密钥。

相关项目包括 [RSIBench-Infra](https://rsibench-infra.github.io/)、[SGLang](https://github.com/sgl-project/sglang) 和 [vLLM](https://github.com/vllm-project/vllm)。RSI-Infra 是独立开源项目。

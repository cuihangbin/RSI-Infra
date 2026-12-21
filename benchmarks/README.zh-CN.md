# RSI-Infra 公开评测规则 · v1

[English](README.md) · [排行榜](https://cuihangbin.github.io/RSI-Infra/?lang=zh#benchmark) · [提交实验](https://github.com/cuihangbin/RSI-Infra/issues/new?template=benchmark.yml)

榜单从空表开始。维护者确认硬件、构建版本、负载与评测协议一致后，才会把提交放在同一环境分组。每个赛道只在组内排名。

| 赛道 | 固定对照条件 | 排名指标 |
| --- | --- | --- |
| 推理服务 | 相同引擎版本、模型、精度、TP、实例数、请求轨迹、到达速率和延迟目标 | 候选平均有效吞吐量 / 基线平均有效吞吐量 |
| 本机 CPU | 同一 CPU 和编译器，以内置 Python 实现为 FP32 RMSNorm 基线 | 基线延迟 / 候选延迟 |
| Triton GPU | 同一 GPU 和驱动栈，以内置 PyTorch 实现为 FP32 RMSNorm 基线 | 基线延迟 / 候选延迟 |

各赛道指标越大越好。单算子成绩只说明该算子的表现。CPU 和 GPU 的参考实现不同，不跨赛道比较。模拟数据、示例响应和源码模式的自定义任务均不入榜。

## 复现流程

固定 Git 版本，使用空闲设备并保持功耗设置一致。在仓库根目录选择对应命令，每次使用新目录。

```bash
python3 -m rsi_infra evolve --backend cpu --rounds 2 --out runs/native
python3 -m rsi_infra evolve --backend triton --rounds 2 --out runs/cuda
```

按[源码实验指南](../docs/evolution.zh-CN.md)使用默认 2% 最低延迟改善门槛。内核复测使用两个种子，宽度为 3073，每个种子运行七组，每组 20 次调用。先取各个种子的单次耗时中位数，再对两个种子取中位数。两个种子都要通过正确性与性能检查。提交生成的补丁、编译器或驱动版本及报告，单独采集性能分析数据。

推理服务请按[接入指南](../docs/runners.zh-CN.md)连接真实实例。提供公开且版本固定的负载和测量脚本、独立校验的参考输出、至少两个与搜索集不重叠的复测种子。基线有效吞吐量必须大于零。复测应更换输入内容，保持等量预热并交换执行顺序复跑，附上两次记录和稳定性说明。两条占位请求只用于连通性检查。候选每轮都需要零失败、质量通过、两项 P99 延迟达标。以相同种子下的均值比较。附准确的延迟门槛、模型、引擎版本、拓扑、工作负载摘要、命令和脱敏证据。

## 审核与更新

1. 填写[评测提交表](https://github.com/cuihangbin/RSI-Infra/issues/new?template=benchmark.yml)，附可复现证据。请删除密钥、客户数据和私有路径。
2. 审核者核对基线，复现实验，确认分组和原始日志。单独一份报告不足以证明数据来源。
3. 用以下命令生成候选记录。请将示例中的链接和标签替换为实际提交信息。

```bash
python3 benchmarks/board.py --report runs/native/report.json \
  --name "方法与版本" --environment "审核通过的环境分组" \
  --evidence "https://github.com/cuihangbin/RSI-Infra/issues/NUMBER"
```

脚本只打印一条记录。维护者通过 PR 将审核通过的记录写入 [leaderboard.json](../site/leaderboard.json)。运行 `python3 benchmarks/board.py` 校验索引。官网按指标降序排列，相同成绩并列。

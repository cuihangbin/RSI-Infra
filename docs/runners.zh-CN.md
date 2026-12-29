# 接入测试实例

[English](runners.md) · [返回首页](../README.zh-CN.md)

## 流式测量

请使用专用测试服务。客户端会发送请求并消耗推理资源，不会启动、重启、清空或扩缩容实例。

1. 激活虚拟环境后执行 `python -m pip install .`。示例脚本使用 PATH 中的 `python3`。
2. 将 [pool.json](../examples/pool.json) 复制到版本控制之外，填写模型服务名、各实例地址、分词后的输入与贪心解码的精确参考文本。示例两条输入仅为占位。请增加有代表性的请求样本，再将 [vllm-pool.json](../examples/vllm-pool.json) 中的 `replay.requests` 改为相同数量，避免用两条数据推断 P99。
3. 两个文件中的引擎、TP 规模和负载 ID 必须一致。测试 SGLang 时把两处引擎都改成 `sglang`。除网关权重外，每组不同的参数都需要一组已配置好的测试实例。示例只改变网关权重。
4. 在 Linux 或 macOS 的仓库根目录执行。

```bash
mkdir -p runs
cp examples/pool.json runs/my-pool.json
# 先按实际环境编辑 runs/my-pool.json 和实验配置
export RSI_POOL_MANIFEST="$PWD/runs/my-pool.json"
rsi-infra examples/vllm-pool.json --runner examples/pool_runner.py --out runs/live.json
```

客户端假设可信内网的 `/v1/completions` 接口无需鉴权，支持 Token ID 输入、SSE 文本流、包含 `prompt_tokens_details.cached_tokens` 的最终 usage 和 `[DONE]`。请核实服务版本是否返回这些字段。遥测缺失、输入长度变化或生成不足两个 Token 时中止实验。TPOT 根据首尾非空文本分片的时间估算，若非空分片数与输出 Token 数不符或首尾时间相同，脚本会中止。分片数相同也不能保证一一对应，合并输出建议使用带服务端计时的自定义脚本。TTFT 从计划到达时刻开始计算，包含客户端排队。

在清单中添加与搜索集等长的 `holdout_prompts` 可独立复测。脚本拒绝与搜索集完全相同的输入。未提供时只改变请求顺序。每次都会重建网关索引，服务端缓存需要自行控制预热。

外部任务通过 `phase` 区分搜索和复测。每个复测种子按基线、候选、候选、基线的顺序调用四次。两种顺序都满足质量、延迟与收益要求才推荐，结果不一致时保留基线。反向数据写入 `holdout.reverse`。模拟模式沿用原有流程。

两种引擎的 Token 预算与显存比例语义有差别，详情见 [SGLang 调优](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/hyperparameter_tuning.mdx)和 [vLLM 调度配置](https://docs.vllm.ai/en/stable/api/vllm/config/scheduler/)。

## 自定义测量脚本

通过 `--runner` 指定已审查的可执行文件。它以当前用户权限运行，搜索阶段每个配置和种子调用一次，复测阶段每个配置和种子调用两次，每次 `--timeout` 默认为 600 秒。标准输入接收一个 JSON 对象。以下为 vLLM 示例。

```json
{
  "workload_id": "local-calibration-v1", "engine": "vllm", "tp": 4,
  "replicas": 2, "requests": 2, "seed": 11,
  "config": {"attention":"flashinfer","memory_fraction":0.8,"chunk_tokens":2048,"cache_weight":0.0},
  "argv": ["--enable-chunked-prefill","--max-num-batched-tokens","2048","--gpu-memory-utilization","0.8","--attention-backend","FLASHINFER"],
  "slo": {"ttft_ms":1000,"tpot_ms":80}
}
```

标准输出只返回一个 JSON 对象。诊断信息写到标准错误，基础设施故障时以非零状态退出。返回值示例如下。

```json
{"requests":2,"failures":0,"quality_ok":true,"goodput":3.5,"ttft_ms":124,"tpot_ms":22,"hit_rate":0.5,"error_tokens":8}
```

依次填写包含失败在内的请求总数、失败数、独立质量校验结果、每秒满足延迟目标的请求数、P99 首 Token 延迟和每输出 Token 耗时（毫秒）、命中 Token 比例、每次请求命中长度预测绝对误差的平均值（Token）。协调器依赖测量脚本如实上报。报告会保存完整配置和测量返回值，请勿写入密钥或私有文本。外部清单或依赖变化后请更新负载 ID。

## 模型辅助提案

```bash
python3 -m rsi_infra examples/dual-tp4.json \
  --chat-url http://127.0.0.1:8080/v1/chat/completions \
  --model my-planner --out runs/model.json
```

如需鉴权可设置 `RSI_API_KEY`。接口会收到共享指标、候选值、角色、约束和历史得分。每个参与的角色需在消息正文返回 JSON，例如 `{"index":0,"reason":"缩小分块可能缓解阻塞，但会增加启动次数。"}`。非法选项会中止实验。模型只能选择白名单内的参数，无法调用命令行或部署工具。

# 源码与内核进化实验

[English](evolution.md) · [返回首页](../README.zh-CN.md)

## 在本机运行

在 Linux 或 macOS 上准备 Python 3.9 及以上版本、Git 和可通过 `cc` 调用的 C 编译器。以下命令在项目根目录执行，每次使用新的输出路径。

```bash
python3 -m rsi_infra evolve --out runs/cpu --rounds 2 --deploy runs/staging
python3 -m rsi_infra evolve --out runs/warm --experience runs/cpu/report.json
python3 -m rsi_infra rollback runs/staging
```

第一条命令分析不带权重的 FP32 RMSNorm，将 Python 循环改写为本地库调用，生成多个具有不同累加器数量的 C 归约内核。编译动态库后，用双精度参考值校验零输入、尾块和完整宽度。每组调用 20 次，报告记录七组单次平均耗时和中位数，单位为微秒。cProfile 在计时区间外单独采集热点。

打开 `report.json`，依次查看 `baseline`、`trials`、`lineage`、`holdout` 和 `health`。每个候选补丁都以原始源码为基准。复测通过后生成 `winner.patch`。单算子耗时不能直接换算成推理服务收益，端到端性能应另用[流式测量脚本](runners.zh-CN.md)验证。

## 系统如何迭代

- **代码搜索**。两种策略从同一版源码出发。CPU 模式在相邻展开宽度和距离已测值较远的位置生成候选。Triton 模式搜索 1、2、4、8 个 warp。源码模式把热点、指定文件和近期搜索结果发给模型，让它提出精确替换、修改理由和下一轮搜索指令。
- **策略竞争**。源码模式将现有指令与挑战指令配对。模型提出的新指令可以进入下一轮，只有当使用该指令的候选胜出后，才能取代原有指令。胜出的源码成为下一轮起点。每轮最多两个候选，达到轮数上限或没有可测候选就停止。
- **独立验证**。候选必须通过正确性检查，且在两个搜索种子下的延迟降幅都达到 `--min-gain`，默认 2%。最终方案重新构建，并在两个预留种子下分别与原始基线比较。内置算子的宽度从搜索阶段的 4096 改为复测的 3073，健康检查使用 1025。自定义脚本也应按阶段变更输入。没有方案达标时，正常结果是 `keep_baseline`。
- **跨轮复用**。`--experience` 只接受匹配且通过验证的报告，沿用策略和搜索中心，重新生成代码和二进制文件。签名包含后端、基线源码、源码模式的 Git 版本、模型、镜像、GPU 选择参数和验证脚本摘要。它无法识别物理机器。验证泛化效果时应更换测试输入。当前实现的是有限预算内的策略搜索，不训练模型权重，也不能据此证明长期递归改进。

## 生成 Triton 内核

准备匹配的 CUDA、PyTorch 和 Triton 环境。只有在已安装 NVIDIA Nsight Systems 且具备采集权限时才添加 `--nsys`。

```bash
python3 -m rsi_infra evolve --backend triton --out runs/gpu --nsys --timeout 600
```

系统生成带边界掩码的逐行归约内核，与 PyTorch 基线比较。在计时前后执行 CUDA 同步，单独调用 PyTorch Profiler。Nsight 对基线和验证通过的方案分别采集轨迹，解析 [cuda_gpu_kern_sum](https://docs.nvidia.com/nsight-systems/UserGuide/index.html) CSV。轨迹包括初始化与验证，评选使用的耗时不包含采集开销。GPU 模式不会自动切换到 CPU。

## 让模型改写指定仓库

下面用本项目的前缀索引演示。需要可信 Docker 环境和兼容 OpenAI Chat Completions 的接口。需要鉴权时设置 `RSI_API_KEY`。

```bash
python3 -m rsi_infra evolve --backend source --repo . \
  --file rsi_infra/cache.py --harness examples/prefix_probe.py \
  --image python:3.12-slim --chat-url http://127.0.0.1:8080/v1/chat/completions \
  --model my-coder --out runs/prefix
```

对真实引擎，请准备与源码版本匹配的开发镜像，预装对应引擎依赖和 PyTorch。[GPU 测量脚本](../examples/engine_rms_probe.py)显式加载修改后的层文件，在 CUDA 上测试 `RMSNorm.forward_native`。若引擎版本的模块路径或接口有变化，应先适配脚本。

```bash
python3 -m rsi_infra evolve --backend source --repo /path/to/vllm \
  --file vllm/model_executor/layers/layernorm.py --harness examples/engine_rms_probe.py \
  --image my-vllm-dev:local --gpus device=0 --timeout 600 \
  --chat-url http://127.0.0.1:8080/v1/chat/completions --model my-coder --out runs/vllm
```

测试 SGLang 时切换到对应仓库及镜像，指定 `--file python/sglang/srt/layers/layernorm.py`。其他算子可以自行提供只读验证脚本。容器执行 `python3 /probe.py PHASE SEED`，源码只读挂载到 `/src`。阶段为 `search`、`holdout` 或 `health`。本地编译工作应在容器的 `/tmp` 下完成，确保实际加载候选实现。标准输出最后一行须为 JSON，例如 `{"quality_ok":true,"latency_us":31.4,"hotspots":[{"name":"reduce","self_us":24}]}`。错误时以非零状态退出。正确性与计时依赖验证脚本。

## 隔离和回滚

- 只导出 Git HEAD 已提交的普通文件，跳过符号链接和子模块。每次回复只允许替换指定文件中唯一匹配的片段。最多指定八个文件，合计不超过 40 万字符。只向获准使用的模型发送源码和日志。私有项目的补丁和报告也应保密。
- 模型补丁在一次性非 root Docker 容器中运行。容器断网、源码与脚本只读，临时盘 4 GiB，内存上限 16 GiB。请使用专用测试设备和可信镜像。示例中候选与测量脚本共享进程，恶意代码可能伪造指标。正式上线前仍需代码审查和外部独立验证。
- 指定 `--deploy DIR` 后，通过原子切换符号链接，将验证后的本地算子或源码快照发布到 `DIR/current`。新进程执行健康检查，要求结果正确且耗时不超过原始健康基线的 125%。失败时恢复上一指针。首次部署保留原始基线。`rollback DIR` 交换当前和上一版本。每个目标应使用独立目录。已加载旧代码的进程需要重新加载才能感知切换。该命令不会修改上游 Git、重启集群或切换线上流量。

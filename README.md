<div align="center">

<a href="https://cuihangbin.github.io/RSI-Infra/"><img src="site/assets/banner.svg" width="100%" alt="RSI-Infra · Multi-agent optimization for LLM inference"></a>

**[简体中文](README.zh-CN.md) · [Website](https://cuihangbin.github.io/RSI-Infra/) · [Interactive demo](https://cuihangbin.github.io/RSI-Infra/#demo) · [Leaderboard](https://cuihangbin.github.io/RSI-Infra/#benchmark) · [Runner guide](docs/runners.md) · [Apache 2.0](LICENSE)**

</div>

# RSI-Infra

**Coordinate four specialists to optimize inference on SGLang and vLLM.** A warm replica has the right prefix but a long queue. An idle replica would need to recompute the prompt. RSI-Infra tests how routing, scheduling, memory and kernel decisions interact, then ranks configurations by requests per second that meet latency targets.

## Inference Notes

[**02 · Five changes missed the latency target. Which pair worked?**](https://cuihangbin.github.io/RSI-Infra/notes.html) Replay two synthetic searches side by side. History moved the winning pair from trial 8 to trial 6. Both runs still evaluated all 14 candidates. [Share a counterexample](https://github.com/cuihangbin/RSI-Infra/issues/new?template=workload.yml).

### 01 · GPU case study · DMTP on one H20

Why did accepting more tokens produce fewer tokens per second? In [vLLM #71185](https://github.com/vllm-project/vllm/pull/71185), the RSI-Infra maintainer compared DMTP and DFlash2 with seven draft tokens on Qwen3.8-27B (BF16, TP1, GSM8K). Both baselines matter when reading the output throughput.

| Concurrency | Target only (tok/s) | DFlash2 (tok/s) | DMTP (tok/s) | DMTP vs. target only | DMTP vs. DFlash2 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 52.80 | 273.48 | 258.79 | 4.90× | −5.4% |
| 8 | 359.34 | 1184.89 | 1150.06 | 3.20× | −2.9% |
| 32 | 1032.59 | 1247.66 | 1184.53 | 1.15× | −5.1% |

At concurrency 1, restoring the MTP residual raised mean acceptance length from 6.018 to 6.324, just above DFlash2’s 6.264. The native MTP step still ran eagerly. Timing that step with and without CUDA graph capture could help explain the throughput gap.

[Explore accuracy and ablations](https://cuihangbin.github.io/RSI-Infra/dmtp.html) · [View all 12 rows (CSV)](site/dmtp-h20.csv)

These PR measurements compare decoding methods. The case stays off the leaderboard pending P99 latency data and an independent rerun.

## A kernel experiment in 31 seconds

[![CPU trace from profiling and C kernel generation to verification and local staging](site/assets/demo.gif)](https://cuihangbin.github.io/RSI-Infra/#demo)

This replay follows a recorded native RMSNorm experiment with timings omitted. [Pause the interactive version](https://cuihangbin.github.io/RSI-Infra/#demo) to step through the patch and verification.

## Run a first configuration experiment

Python 3.9+ and the standard library are enough for the CPU demo. No model, API key or GPU is needed.

```bash
git clone https://github.com/cuihangbin/RSI-Infra.git
cd RSI-Infra
python3 -m rsi_infra examples/dual-tp4.json --out runs/first.json
python3 -m rsi_infra examples/dual-tp4.json --history runs/first.json --out runs/second.json
```

The dual TP4 fixture uses a synthetic queue model for testing coordination. It is excluded from the public board. Use a fresh path for each report.

## Plan MoE deployments and inspect GPU load

```bash
python3 -m rsi_infra plan examples/moe-8gpu.json --out runs/plan.json
python3 -m rsi_infra profile examples/gpu-window.csv
```

These offline examples use illustrative data. [Run the planner with a benchmark runner](docs/parallelism.md) to compare TP, DP, EP and replica layouts by measured goodput. External searches now verify in both execution orders per holdout seed. Add `--profile-gpus 0,1` to sample local devices while a runner executes.

## Source and kernel evolution · 0.2

[Run the source lab](docs/evolution.md) with a C compiler, a Triton GPU environment or a model endpoint and Docker. Two strategies compete on the same source revision. Only verified improvements can seed the next campaign.

```bash
python3 -m rsi_infra evolve --out runs/native --deploy runs/stage
python3 -m rsi_infra rollback runs/stage
```

The native example rewrites a Python RMSNorm operator, emits C, compiles it and checks new input shapes. The optional staging switch affects local files. Running inference servers remain unchanged.

## Open benchmarks

| Track | Metric | Setup |
| --- | --- | --- |
| Serving | SLO-compliant goodput ratio | Matched measurements on real engines |
| Native CPU | RMSNorm speedup | C compiler and Python |
| Triton GPU | RMSNorm speedup | CUDA, PyTorch and Triton |

[Read the protocol](benchmarks/README.md) · [Submit a reproducible run](https://github.com/cuihangbin/RSI-Infra/issues/new?template=benchmark.yml) · [Explore the board](https://cuihangbin.github.io/RSI-Infra/#benchmark)

## How the agents cooperate

```mermaid
flowchart LR
  A[Baseline replay] --> B[Shared metrics and SLOs]
  B --> G[Gateway]
  B --> S[Scheduler]
  B --> E[Engine]
  B --> K[Kernel]
  G & S & E & K --> C[Coordinator]
  C --> D[Measure individual changes]
  D --> F[Rank and test combinations]
  F --> H[Retest one winner on held-out seeds]
  H --> I[Recommend or keep baseline]
  F -. Search history .-> B
```

| Specialist | Owns | Experiment |
| --- | --- | --- |
| Gateway | `cache_weight` | Balance waiting time and predicted prefix reuse |
| Scheduler | `chunk_tokens` | Vary prefill chunks or the batched token budget |
| Engine | `memory_fraction` | Vary the engine-specific memory budget |
| Kernel | `attention` | Select an approved attention backend |

The offline planner enumerates allowed values. With [optional model calls](docs/runners.md#model-assisted-proposals), each active role gets the same baseline, constraints and prior scores, then selects one value and explains the expected tradeoff. Roles own separate knobs. The coordinator rejects conflicting writes and tests changes sequentially to avoid resource contention.

1. **Measure.** Run each candidate on the same search seeds. The budget counts configurations, excluding baseline and final verification. Singles come first. Set `max_width` to 1 for an ablation or up to 4 for joint trials.
2. **Coordinate.** Rank untested combinations by the sum of measured individual goodput changes. A previous joint measurement takes precedence. For valid combinations, `interaction_rps` is observed gain minus the sum of individual gains. This is descriptive and sensitive to noise.
3. **Verify.** Require zero failed requests, passing quality checks and both P99 limits on every seed. Mean goodput must improve by at least `min_gain` and strictly beat baseline. Retest only the strongest eligible candidate and the baseline on disjoint seeds. A failed retest keeps the baseline.
4. **Reuse evidence.** Pass the report as `--history` to prioritize future trials. The fingerprint covers the spec, mode and runner file. Change `workload_id` when hardware, prompts, model or server versions change. Only search scores inform ordering. This configuration mode learns trial priorities. Use the source lab for source edits.

### Cache ownership

The gateway tracks one approximate block trie per replica. It pins paths for in-flight requests and evicts unpinned least-recently-used leaves. The simulator maintains separate local indexes and uses only the selected replica's local match to skip prefill. A wrong prediction can waste time. Live engines always receive the whole prompt and control their own KV memory.

## Connect test servers

See [the runner guide](docs/runners.md) for a two-endpoint streaming example, the subprocess contract, and model-assisted proposals. The included client operates on preconfigured pools. Engine flags are suggestions to verify against your installed version. The CPU fixture models serial service per replica, full prompt blocks and a fixed decode cost. It omits continuous batching and generated-token KV growth.

## Develop

CPU CI runs automatically. On an open PR, use `/ci run`, `/ci retry` or `/ci cancel` to manage the latest PR run. Each `/benchmark run`, `/profile run` or `/rsi run` request requires separate owner approval before any GPU work. See [PR commands and private worker setup](docs/pr-commands.md).

```bash
python3 -m unittest discover -s tests -v
```

Start with [agent roles](rsi_infra/agents.py), [coordination and gates](rsi_infra/coordinator.py) or [the cache model](rsi_infra/cache.py). Contributions should include a reproducible test, workload assumptions and a clear distinction between simulation and measured serving results. Keep private prompts and credentials out of reports.

Related work includes [RSIBench-Infra](https://rsibench-infra.github.io/), [SGLang](https://github.com/sgl-project/sglang) and [vLLM](https://github.com/vllm-project/vllm). RSI-Infra is an independent project.

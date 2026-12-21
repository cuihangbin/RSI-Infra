# RSI-Infra benchmark protocol · v1

[简体中文](README.zh-CN.md) · [Leaderboard](https://cuihangbin.github.io/RSI-Infra/#benchmark) · [Submit a run](https://github.com/cuihangbin/RSI-Infra/issues/new?template=benchmark.yml)

The public board starts empty. Each track is ranked within an exact environment label. A maintainer assigns that label after matching hardware, build, workload and protocol. Comparisons across groups have no common rank.

| Track | Frozen comparison | Ranking metric |
| --- | --- | --- |
| Serving | Same SGLang or vLLM build, model, precision, TP, replicas, replay trace, arrival rate and SLOs | Mean candidate goodput / mean baseline goodput |
| Native CPU | FP32 RMSNorm compared with the bundled Python reference on the same CPU and compiler | Baseline latency / candidate latency |
| Triton GPU | FP32 RMSNorm compared with the bundled PyTorch reference on the same GPU and driver stack | Baseline latency / candidate latency |

Higher is better. Kernel numbers describe one operator. A CPU ratio against Python cannot be compared with a GPU ratio against PyTorch. Synthetic simulations, example response files and source-mode custom workloads do not qualify.

## Reproduce

Pin the Git revision and use a clean, idle machine with fixed power settings. Run the appropriate command from the checkout. Paths must be fresh.

```bash
python3 -m rsi_infra evolve --backend cpu --rounds 2 --out runs/native
python3 -m rsi_infra evolve --backend triton --rounds 2 --out runs/cuda
```

Use the [source lab protocol](../docs/evolution.md) with the default 2% minimum latency reduction. Kernel holdout uses two seeds, each with seven batches of 20 calls at width 3073. Compute the median time per seed and then the median across seeds for each side. Both seeds must pass the reference checks and required improvement. Include the generated patch, compiler or driver versions and report. Collect profiles separately.

For serving follow the [runner guide](../docs/runners.md) on real endpoints. Supply a public, versioned workload and runner, independently verified completions, two or more holdout seeds disjoint from search, and positive baseline goodput. Use separate evaluation content and equivalent warmup. Repeat the run in reverse order to check cache effects. Record both runs and flag unstable conclusions. The example with two placeholder prompts is a connectivity check only. Every challenger seed needs zero errors, valid output and both P99 SLOs. Compare means over identical seeds. Provide the exact SLOs, model, engine versions, topology, workload hash, test commands and redacted evidence.

## Review

1. Open a [benchmark issue](https://github.com/cuihangbin/RSI-Infra/issues/new?template=benchmark.yml) with reproducible evidence. Never submit credentials, customer data or private paths.
2. Reviewers verify the baseline, rerun the experiment, check the environment label and read the raw logs. A report alone cannot establish provenance.
3. Generate a proposed row locally. Replace the review URL and labels with the actual issue and environment.

```bash
python3 benchmarks/board.py --report runs/native/report.json \
  --name "Method and revision" --environment "Exact review group" \
  --evidence "https://github.com/cuihangbin/RSI-Infra/issues/NUMBER"
```

The tool prints one entry. It never publishes automatically. A maintainer adds reviewed entries to [leaderboard.json](../site/leaderboard.json) through a pull request. Run `python3 benchmarks/board.py` to check the index. The website sorts descending and ties share a rank.

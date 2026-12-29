# Verify a single-node vLLM MoE layout

## Offline planning

```bash
python3 -m rsi_infra plan examples/moe-8gpu.json --out runs/plan.json
python3 -m rsi_infra profile examples/gpu-window.csv --work-flops 1e14 --wall-s 2 --peak-tflops 250
```

Both inputs are illustrative. The planner needs no GPU. It returns `unmeasured` and never selects a winner without a runner. Replace the shape and storage inputs with your actual checkpoint, precision and workload. Use a fresh output path for each run.

- `replicas × tp × dp = gpus`. Each engine has one endpoint. DP ranks inside an engine share an EP domain of size `tp × dp`. With DP1 the planner also includes tensor-sharded experts (EP1). There is no pipeline or context parallelism. Head counts including `other_heads` must divide evenly across TP. KV heads may replicate. Only evenly placed experts are considered.
- `dense_gib` is TP-sharded storage per model, `expert_gib` is total routed expert storage, `replicated_gib` is per-device storage. Include quantization metadata. `reserve_gib` covers workspaces, recurrent states, padding and other unmodeled allocations. Set `device_gib` to the usable per-device budget, accounting for the server's memory limit. These estimates do not guarantee the model will fit.
- KV storage assumes balanced requests, full `context` length including generation, no prefix reuse and `kv_layers` GQA layers. Per-rank KV heads are `max(1, kv_heads // tp)`.
- The trial order uses the estimated per-rank Ring AllReduce time for attention, breaking ties by memory. It counts one output reduction per layer over `ceil(step_tokens / (replicas × dp))` rows at `bus_gbps` **GB/s** of effective one-way bus bandwidth. For the example TP8 sends 3360 MiB per device and two TP4 engines send 1440 MiB each per device. This excludes MoE communication, compute, startup, overlap and queueing. Zero attention traffic does not imply zero execution time.

## Measure candidates

Use an operator-controlled [external runner](runners.md) to provision the requested layout and restore the same initial cache state before timing. The planner never starts or stops servers. Freeze the four serving knobs and set `parallelism.allow` to the names of layouts you can actually test, for example:

```json
["1xTP8-DP1-EP8", "1xTP4-DP2-EP8", "2xTP4-DP1-EP4"]
```

Include the baseline. Without an allowlist, every eligible challenger up to `search.budget` is requested. Each task includes `config.topology` and top-level `tp`, `dp`, `ep`, `replicas`. The suggested `argv` is per engine. For the example pool runner, provide distinct preconfigured pools with exactly matching `pools[].config` including the topology (exclude `cache_weight`). Provide one URL per independent replica. On a shared eight-card host use a custom runner to redeploy between layouts.

```bash
python3 -m rsi_infra plan examples/moe-8gpu.json --runner /path/to/your-runner --out runs/live.json
```

The same seeds, request count, quality check and P99 SLOs apply to every candidate. Only the best eligible goodput is tested on holdout traffic in both orders. A failed or inconsistent comparison keeps the baseline. Cross-topology runs are excluded from the fixed-topology serving leaderboard.

## GPU profiling agent

Append `--profile-gpus 0,1` to either external search command for **local** physical GPUs. This runs `nvidia-smi` in a background thread approximately once per second and writes summaries to each sample's `local_gpu`. Include only participating devices. The window covers the runner process, including setup. Short invocations may yield only one reading. Use separate profiling runs for timing-sensitive work. A failed sampler stops an explicitly profiled campaign. No telemetry affects ranking.

For remote GPUs, export an equally spaced, single-window CSV as in [gpu-window.csv](../examples/gpu-window.csv). The four required fields are `gpu,busy_pct,used_mib,total_mib`. Optional normalized DCGM fields are `sm_pct,tensor_pct,dram_pct,tx_gbps,rx_gbps`. Convert activity fractions to percentages and byte rates to decimal GB/s. Include all GPUs. The rule-based agent flags a busy spread of at least 15 percentage points, 95% allocated memory, 80% DRAM activity or a 40-point SM/Tensor gap for investigation. These signals alone cannot identify the bottleneck.

MFU requires **total logical model FLOPs** across the entire window, elapsed seconds and the applicable dense peak TFLOP/s per homogeneous GPU. It is independent of GPU busy. The sample above yields 10%. For a matching workload, optionally attach Nsight Systems `cuda_gpu_kern_sum` CSV with `--nsys FILE` and Nsight Compute `--page details --csv` with `--ncu FILE`. The report retains the ten kernels with highest total time and NCU percentage rows. Summed kernel time can include overlapping work.

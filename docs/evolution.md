# Source and kernel evolution

[简体中文](evolution.zh-CN.md) · [Home](../README.md)

## Run a native experiment

On Linux or macOS with Python 3.9+, Git and a C compiler named `cc`, run from the checkout. Use new output paths for each invocation.

```bash
python3 -m rsi_infra evolve --out runs/cpu --rounds 2 --deploy runs/staging
python3 -m rsi_infra evolve --out runs/warm --experience runs/cpu/report.json
python3 -m rsi_infra rollback runs/staging
```

The first command profiles an unweighted FP32 RMSNorm implementation, replaces the Python loop with a native binding and generates C reduction loops with different numbers of independent accumulators. It compiles a shared library and tests zero, tail and full-width inputs against a double-precision reference. Each measured sample is a batch of 20 calls. The report stores seven per-call times and the median in microseconds. The CPU profile uses cProfile outside the timed section.

Compare `baseline`, `trials`, `lineage`, `holdout` and `health` in `report.json`. Each candidate patch is relative to the original base. A successful run writes `winner.patch`. A kernel microbenchmark cannot predict end-to-end serving gains. Use the [serving runner](runners.md) to measure those separately.

## How the loop learns

- **Inner loop.** Both policies receive the same parent. Native synthesis alternates nearby unroll factors and distant unexplored widths. Triton uses warp counts 1, 2, 4 and 8. Source mode asks a model for an exact replacement, rationale and a revised search instruction. It sends the measured hotspots, current allowed files and recent search outcomes to the configured endpoint.
- **Outer loop.** In source mode the incumbent instruction competes with a challenger. A proposed new instruction can enter the next contest. It replaces the incumbent only when its own child wins. The winning source becomes the next parent. Each round tests up to two children. Exhaustion or the round limit stops the loop.
- **Verification.** Each child must pass quality and reduce latency on both search seeds by at least `--min-gain` (default 0.02). A fresh build of the final winner must beat the original reference on both held-out seeds. Harnesses must vary inputs by phase. The built-in width changes from 4096 to 3073, then 1025 for health. Failed checks stop promotion. A completed search can legitimately return `keep_baseline`.
- **Transfer.** `--experience` accepts a matching verified or staged report. Only the learned strategy and search center carry over. Source files and binaries are rebuilt. The signature includes backend, base source, Git revision for source mode, model, image, GPU selector and harness digest. It does not identify the physical machine. Use fresh inputs when assessing generalization. This is bounded policy search. It does not retrain weights or prove long-term recursive improvement.

## Generate a Triton kernel

Use a compatible CUDA, PyTorch and Triton installation. Add `--nsys` only with NVIDIA Nsight Systems installed and profiling permissions.

```bash
python3 -m rsi_infra evolve --backend triton --out runs/gpu --nsys --timeout 600
```

This generates a masked Triton row reduction and compares it with PyTorch. CUDA synchronization brackets timing. PyTorch Profiler records kernel hotspots separately. Nsight runs a separate trace on the baseline and any verified winner, then parses [cuda_gpu_kern_sum](https://docs.nvidia.com/nsight-systems/UserGuide/index.html) CSV. The trace includes setup and verification. Timings used for selection exclude tracing. The built-in GPU path has no CPU fallback.

## Let a model edit a checkout

The following command exercises the repository's prefix index. Provide a trusted Docker host and an OpenAI-compatible chat endpoint. Set `RSI_API_KEY` if required.

```bash
python3 -m rsi_infra evolve --backend source --repo . \
  --file rsi_infra/cache.py --harness examples/prefix_probe.py \
  --image python:3.12-slim --chat-url http://127.0.0.1:8080/v1/chat/completions \
  --model my-coder --out runs/prefix
```

For an engine checkout, use an image with matching installed engine dependencies and PyTorch. The bundled [GPU harness](../examples/engine_rms_probe.py) loads the edited layer module explicitly and tests `RMSNorm.forward_native` on CUDA. Adapt the harness when an engine changes its import path or API. Match the image to the checkout before benchmarking.

```bash
python3 -m rsi_infra evolve --backend source --repo /path/to/vllm \
  --file vllm/model_executor/layers/layernorm.py --harness examples/engine_rms_probe.py \
  --image my-vllm-dev:local --gpus device=0 --timeout 600 \
  --chat-url http://127.0.0.1:8080/v1/chat/completions --model my-coder --out runs/vllm
```

For SGLang substitute its checkout and matching image, with `--file python/sglang/srt/layers/layernorm.py`. For other operators provide your own read-only harness. The harness receives `python3 /probe.py PHASE SEED` with `/src` mounted read-only, where PHASE is `search`, `holdout` or `health`. Compile any native changes under `/tmp` and import the candidate explicitly. End stdout with one JSON line such as `{"quality_ok":true,"latency_us":31.4,"hotspots":[{"name":"reduce","self_us":24}]}`. Errors must exit nonzero. The lab relies on the harness for correctness and timing.

### Boundaries and rollback

- Only committed regular files from Git HEAD are exported. Symlinks and submodules are omitted. Each model response can edit one unique span of one approved file. Up to eight files and 400,000 characters in total can be provided. Only send authorized code and logs to your chosen model. Keep artifacts private when targeting private projects.
- Model patches run in disposable, non-root Docker containers with no network, read-only mounts, a 4 GiB temporary filesystem and a 16 GiB memory limit. Use dedicated test hardware and trusted images. The candidate and harness share a process in these examples. A malicious candidate can falsify metrics. Review code and run independent checks before any real rollout.
- With `--deploy DIR`, a verified local artifact or source snapshot becomes `DIR/current` via an atomic symlink switch. A fresh health process checks output and a latency limit of 125% of the original health baseline. If health fails, the previous pointer is restored. The first deployment retains the original baseline. `rollback DIR` swaps the two pointers. Use a dedicated directory for each target. Existing processes need a reload to use a changed path. This command does not modify upstream Git, restart clusters or route production traffic.

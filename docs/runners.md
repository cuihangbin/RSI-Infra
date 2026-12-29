# Connect a test pool

[简体中文](runners.zh-CN.md) · [Home](../README.md)

## Streaming benchmark

Use dedicated test servers. This client sends prompts and consumes inference capacity. It does not start, restart, flush or resize instances.

1. Install the checkout in an active virtual environment with `python -m pip install .`. The example executable uses `python3` on PATH.
2. Copy [pool.json](../examples/pool.json) outside version control. Supply the served model name, an endpoint per replica, tokenized prompts and exact expected completions for greedy decoding. The included two rows are placeholders. Increase `replay.requests` in [vllm-pool.json](../examples/vllm-pool.json) to match your corpus. Use representative traces for P99 analysis.
3. Set the same engine, TP size and workload ID in both files. For SGLang set both engine fields to `sglang`. Each distinct combination of non-gateway knobs needs one matching pool already deployed. The example varies only gateway affinity.
4. Run from the repository root on Linux or macOS.

```bash
mkdir -p runs
cp examples/pool.json runs/my-pool.json
# Edit runs/my-pool.json and your experiment spec before invoking the runner.
export RSI_POOL_MANIFEST="$PWD/runs/my-pool.json"
rsi-infra examples/vllm-pool.json --runner examples/pool_runner.py --out runs/live.json
```

The client expects an unauthenticated, trusted OpenAI-compatible `/v1/completions` endpoint accepting token IDs, SSE text chunks, a final usage object with `prompt_tokens_details.cached_tokens`, and `[DONE]`. Verify these fields on your engine version. Missing telemetry, changed prompt length or fewer than two generated tokens stop the campaign. Streaming TPOT is a client estimate. The example rejects coincident first/last timestamps and nonempty text chunk counts that differ from the completion token count. Even equal counts cannot prove one chunk per token. For grouped speculative output use a custom runner with server token timing. TTFT includes client waiting time from the scheduled arrival.

The pool shuffles prompts by seed. For separate evaluation content, add a same-size `holdout_prompts` array to the manifest. Exact search duplicates are rejected. Otherwise only the order changes. The shadow index starts empty on each invocation. Remote engines may retain cached prompts. Use dedicated servers and equivalent cache preparation before each timed run.

## Order sensitivity

External tasks include `phase` (`search` or `holdout`). Search still measures each configuration once per search seed. Each holdout seed now costs **four** calls in baseline, challenger, challenger, baseline order. Both forward and reverse comparisons must independently pass the quality, latency and gain checks. The report keeps reverse samples under `holdout.reverse` and flags `order_disagreement` if verdicts differ. The board pools both orders. This controls order sensitivity but cannot reset a remote cache or repair a biased search shortlist. Simulation remains single-pass.

## Custom runner

Pass an executable file to `--runner`. It runs with your local permissions once per search configuration and seed, then twice per finalist and holdout seed. Use only reviewed code. `--timeout` defaults to 600 seconds per invocation. Read one JSON object from stdin. Example input for the vLLM fixture:

```json
{
  "workload_id": "local-calibration-v1", "engine": "vllm", "tp": 4,
  "replicas": 2, "requests": 2, "seed": 11,
  "config": {"attention":"flashinfer","memory_fraction":0.8,"chunk_tokens":2048,"cache_weight":0.0},
  "argv": ["--enable-chunked-prefill","--max-num-batched-tokens","2048","--gpu-memory-utilization","0.8","--attention-backend","FLASHINFER"],
  "slo": {"ttft_ms":1000,"tpot_ms":80}
}
```

Print exactly one JSON object to stdout. Send diagnostics to stderr and exit nonzero on infrastructure failure. Example response:

```json
{"requests":2,"failures":0,"quality_ok":true,"goodput":3.5,"ttft_ms":124,"tpot_ms":22,"hit_rate":0.5,"error_tokens":8}
```

Return completed workload size including failures, an independently checked quality verdict, SLO-compliant requests per wall second, P99 TTFT and TPOT in milliseconds, token hit fraction and mean absolute prefix prediction error in tokens. Reports include the full spec and returned rows. Keep credentials and private text out of both. The coordinator trusts the runner's measurements. Changing a manifest or external dependency requires a new workload ID.

## Model-assisted proposals

```bash
python3 -m rsi_infra examples/dual-tp4.json \
  --chat-url http://127.0.0.1:8080/v1/chat/completions \
  --model my-planner --out runs/model.json
```

Set `RSI_API_KEY` only if needed. The endpoint receives the shared metrics, options, role, limits and prior scores. Each active role must return JSON such as `{"index":0,"reason":"Shorter chunks may reduce stalls at the cost of launch overhead."}` in its message content. Invalid selections abort the run. Only approved values are applied. The model receives no shell or deployment tools.

#!/usr/bin/env python3
"""Opt-in streaming benchmark for preconfigured SGLang/vLLM test pools."""

import json
import os
import random
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from rsi_infra.cache import PrefixIndex
from rsi_infra.replay import percentile99


def stream(url, model, item, scheduled, timeout):
    payload = {
        "model": model,
        "prompt": item["tokens"],
        "max_tokens": item["max_tokens"],
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    request = urllib.request.Request(
        url.rstrip("/") + "/v1/completions",
        json.dumps(payload).encode(),
        {"Content-Type": "application/json"},
    )
    first = last = usage = None
    text = []
    done = False
    with urllib.request.urlopen(request, timeout=timeout) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                done = True
                break
            message = json.loads(data)
            if message.get("usage"):
                usage = message["usage"]
            for choice in message.get("choices", []):
                if choice.get("text"):
                    last = time.monotonic()
                    if first is None:
                        first = last
                    text.append(choice["text"])
    if not done or first is None or not usage or usage["completion_tokens"] < 2:
        raise ValueError(
            "need a complete stream with usage and at least two output tokens"
        )
    if usage["prompt_tokens"] != len(item["tokens"]):
        raise ValueError("prompt length changed; check tokenizer and special tokens")
    cached = usage["prompt_tokens_details"]["cached_tokens"]
    if type(cached) is not int or not 0 <= cached <= len(item["tokens"]):
        raise ValueError("invalid cached token count")
    # A text delta can contain several speculative tokens, or just part
    # of a decoded character. Never score an unobservable interval as zero.
    count = usage["completion_tokens"]
    if type(count) is not int or len(text) != count or last <= first:
        raise ValueError(
            f"unmeasurable TPOT: {len(text)} text chunks for {count} tokens; "
            "use a runner with server-side token timing"
        )
    return {
        "ttft": (first - scheduled) * 1000,
        "tpot": (last - first) * 1000 / (usage["completion_tokens"] - 1),
        "hit": cached,
        "quality": "".join(text) == item["expected"],
    }


def benchmark(task, manifest):
    cfg = task["config"]
    knobs = {k: v for k, v in cfg.items() if k != "cache_weight"}
    pools = [p for p in manifest["pools"] if p["config"] == knobs]
    if len(pools) != 1:
        raise ValueError(f"expected one matching test pool for {knobs}")
    keys = ["engine", "workload_id"]
    if "topology" not in cfg:
        keys.append("tp")
    for key in keys:
        if manifest[key] != task[key]:
            raise ValueError(f"mismatched {key}")
    urls = pools[0]["urls"]
    if len(set(urls)) != len(urls) or len(urls) != task["replicas"]:
        raise ValueError("expected distinct endpoints, one per replica")
    rows = list(manifest["prompts"])
    if "holdout_prompts" in manifest and task.get("phase") == "holdout":
        seen = {tuple(item["tokens"]) for item in rows}
        rows = list(manifest["holdout_prompts"])
        if any(tuple(item["tokens"]) in seen for item in rows):
            raise ValueError("holdout prompt overlaps search corpus")
    if len(rows) != task["requests"]:
        raise ValueError("workload length mismatch")
    random.Random(task["seed"]).shuffle(rows)
    indexes = [PrefixIndex(manifest["blocks"], manifest["block_size"]) for _ in urls]
    active = [0] * len(urls)
    lock = threading.Lock()

    def submit(item, scheduled):
        tokens = item["tokens"]
        with lock:
            hits = [index.match(tokens) for index in indexes]
            i = min(
                range(len(urls)),
                key=lambda j: (
                    active[j] * manifest["queue_cost_ms"]
                    - cfg["cache_weight"] * hits[j] * manifest["prefill_ms"],
                    j,
                ),
            )
            path = indexes[i].acquire(tokens)
            active[i] += 1
        try:
            result = stream(
                urls[i], manifest["model"], item, scheduled, manifest["timeout"]
            )
            result["error"] = abs(hits[i] - result["hit"])
            return result
        finally:
            with lock:
                active[i] -= 1
                indexes[i].release(path)

    futures = []
    with ThreadPoolExecutor(max_workers=manifest["clients"]) as executor:
        start = time.monotonic()
        for n, item in enumerate(rows):
            scheduled = start + n * manifest["interval_ms"] / 1000
            time.sleep(max(0, scheduled - time.monotonic()))
            futures.append(executor.submit(submit, item, scheduled))
        results = [future.result() for future in futures]
    elapsed = time.monotonic() - start
    slo = task["slo"]
    passed = sum(
        r["quality"] and r["ttft"] <= slo["ttft_ms"] and r["tpot"] <= slo["tpot_ms"]
        for r in results
    )
    return {
        "requests": len(rows),
        "failures": 0,
        "quality_ok": all(r["quality"] for r in results),
        "goodput": passed / elapsed,
        "ttft_ms": percentile99([r["ttft"] for r in results]),
        "tpot_ms": percentile99([r["tpot"] for r in results]),
        "hit_rate": sum(r["hit"] for r in results)
        / sum(len(r["tokens"]) for r in rows),
        "error_tokens": sum(r["error"] for r in results) / len(rows),
    }


if __name__ == "__main__":
    path = Path(os.environ["RSI_POOL_MANIFEST"])
    print(json.dumps(benchmark(json.load(sys.stdin), json.loads(path.read_text()))))

"""Deterministic FCFS teaching model. No GPU operations or quality measurements."""

import heapq
import math
import random

from .cache import PrefixIndex


def percentile99(values):
    return sorted(values)[math.ceil(len(values) * 0.99) - 1]


def trace(spec, seed):
    rng = random.Random(seed)
    for i in range(spec["requests"]):
        family = rng.randrange(spec["families"])
        prefix = [family] * spec["prefix_tokens"]
        suffix = [spec["families"] + i] * spec["suffix_tokens"]
        yield i * spec["interval_ms"], prefix + suffix, spec["output_tokens"]


def replay(spec, config, slo, seed):
    capacity = max(1, int(spec["blocks"] * config["memory_fraction"]))
    count = spec["replicas"]
    block = spec["block_size"]
    local = [PrefixIndex(capacity, block) for _ in range(count)]
    shadow = [PrefixIndex(spec["shadow_blocks"], block) for _ in range(count)]
    ready = [0.0] * count
    finishing = []
    ttft, tpot = [], []
    hits = errors = total = passed = 0
    profile = spec["profiles"][config["attention"]]
    for seq, (now, tokens, out) in enumerate(trace(spec, seed)):
        while finishing and finishing[0][0] <= now:
            _, _, path = heapq.heappop(finishing)
            PrefixIndex.release(path)
        predicted = [cache.match(tokens) for cache in shadow]
        costs = [
            max(ready[i] - now, 0)
            + (len(tokens) - config["cache_weight"] * predicted[i])
            * profile["prefill_ms"]
            for i in range(count)
        ]
        index = min(range(count), key=lambda i: (costs[i], ready[i], i))
        reservation = shadow[index].acquire(tokens)
        # Each replica executes in dispatch order. Only its local index can grant a hit.
        cache = local[index]
        actual = cache.match(tokens)
        path = cache.acquire(tokens)
        cache.release(path)
        hits += actual
        total += len(tokens)
        errors += abs(actual - predicted[index])
        remaining = len(tokens) - actual
        chunks = math.ceil(remaining / config["chunk_tokens"])
        first = (
            max(0, ready[index] - now)
            + remaining * profile["prefill_ms"]
            + chunks * spec["launch_ms"]
            + profile["decode_ms"]
        )
        per_token = profile["decode_ms"]
        ready[index] = now + first + (out - 1) * per_token
        heapq.heappush(finishing, (ready[index], seq, reservation))
        ttft.append(first)
        tpot.append(per_token)
        passed += first <= slo["ttft_ms"] and per_token <= slo["tpot_ms"]
    return {
        "goodput": passed * 1000 / max(ready),
        "ttft_ms": percentile99(ttft),
        "tpot_ms": percentile99(tpot),
        "hit_rate": hits / total,
        "error_tokens": errors / len(ttft),
        "quality_ok": True,  # fixture assumption, never a live quality verdict
        "failures": 0,
        "requests": len(ttft),
    }

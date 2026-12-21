"""Self-contained Docker campaign for the RSI-Infra prefix index."""

import cProfile
import json
import random
import statistics
import sys
import time

sys.path.insert(0, "/src")
from rsi_infra.cache import PrefixIndex


def run(phase, seed):
    rng = random.Random(seed)
    size = {"search": 16, "holdout": 8, "health": 4}[phase]
    index = PrefixIndex(256, size)
    tokens = list(range(128 * size))
    index.release(index.acquire(tokens))
    cases = []
    for _ in range(100):
        shared = rng.randrange(len(tokens) + 1)
        cases.append((tokens[:shared] + [-1], shared // size * size))

    def call():
        return [index.match(prompt) for prompt, _ in cases]

    expected = [length for _, length in cases]
    if call() != expected:
        raise ValueError("incorrect partial match")
    samples = []
    for _ in range(7):
        start = time.perf_counter_ns()
        result = call()
        samples.append((time.perf_counter_ns() - start) / 1000)
        if result != expected:
            raise ValueError("unstable prefix results")
    prof = cProfile.Profile()
    prof.runcall(call)
    return {
        "latency_us": statistics.median(samples),
        "quality_ok": True,
        "hotspots": [
            {
                "name": getattr(e.code, "co_name", str(e.code)),
                "self_us": e.inlinetime * 1e6,
            }
            for e in sorted(prof.getstats(), key=lambda x: -x.inlinetime)[:5]
        ],
    }


if __name__ == "__main__":
    print(json.dumps(run(sys.argv[1], int(sys.argv[2]))))

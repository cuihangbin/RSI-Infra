"""Run only the bundled operator templates, in a fresh interpreter per measurement."""

import cProfile
import importlib.util
import json
import math
import pstats
import random
import statistics
import sys
import time
from array import array
from pathlib import Path


def load_operator():
    spec = importlib.util.spec_from_file_location("candidate", Path.cwd() / "op.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.rms


def cpu_inputs(seed, width):
    rng = random.Random(seed)
    data = array("f", (rng.uniform(-3, 3) for _ in range(width)))
    if seed == 0:
        data = array("f", [0]) * width
    scale = 1.0 / math.sqrt(math.fsum(v * v for v in data) / width + 1e-6)
    return data, [v * scale for v in data]


def compare(actual, expected):
    if len(actual) != len(expected) or any(
        not math.isclose(v, ref, rel_tol=2e-5, abs_tol=2e-6)
        for v, ref in zip(actual, expected)
    ):
        raise ValueError("RMSNorm failed reference check")


def cpu_stats(call):
    profile = cProfile.Profile()
    profile.runcall(call)
    entries = sorted(pstats.Stats(profile).stats.items(), key=lambda pair: -pair[1][2])
    return [
        {"name": f"{Path(path).name}:{line}:{name}", "self_us": v[2] * 1e6}
        for (path, line, name), v in entries[:6]
    ]


def measure(backend, phase, seed):
    op = load_operator()
    width = {"search": 4096, "holdout": 3073, "health": 1025, "nsys": 4096}[phase]
    inputs = [(0, 1), (seed, 7), (seed, 511), (seed, width)]
    if backend == "cpu":
        for s, n in inputs:
            data, expected = cpu_inputs(s, n)
            compare(op(data), expected)

        def sync():
            pass
    else:
        import torch

        for s, n in inputs:
            torch.manual_seed(s)
            data = torch.randn((64, n), device="cuda", dtype=torch.float32)
            if s == 0:
                data.zero_()
            x = data.double()
            ref = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6)
            torch.testing.assert_close(op(data), ref.float(), rtol=2e-5, atol=2e-6)
        sync = torch.cuda.synchronize

    def call():
        for _ in range(20):
            op(data)

    call()
    sync()
    samples = []
    for _ in range(7):
        start = time.perf_counter_ns()
        call()
        sync()
        samples.append((time.perf_counter_ns() - start) / 20000)
    if phase == "nsys":
        hotspots = []
    elif backend == "cpu":
        hotspots = cpu_stats(call)
    else:
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CUDA]
        ) as prof:
            call()
            sync()
        events = sorted(prof.key_averages(), key=lambda e: -e.self_device_time_total)
        hotspots = [
            {"name": e.key, "self_us": e.self_device_time_total} for e in events[:6]
        ]
    return {
        "latency_us": statistics.median(samples),
        "quality_ok": True,
        "samples_us": samples,
        "hotspots": hotspots,
        "width": width,
    }


if __name__ == "__main__":
    print(
        json.dumps(measure(sys.argv[1], sys.argv[2], int(sys.argv[3])), allow_nan=False)
    )

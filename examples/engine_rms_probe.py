"""Docker harness for a single engine layer against a matching installed engine build."""

import importlib.util
import json
import statistics
import sys
import time
from contextlib import redirect_stdout
from pathlib import Path

import torch


def load():
    paths = {
        "sglang.srt.layers": "python/sglang/srt/layers/layernorm.py",
        "vllm.model_executor.layers": "vllm/model_executor/layers/layernorm.py",
    }
    matches = [
        (package, Path("/src") / relative)
        for package, relative in paths.items()
        if (Path("/src") / relative).is_file()
    ]
    if len(matches) != 1:
        raise ValueError("expected a single SGLang or vLLM checkout")
    package, path = matches[0]
    # Keep the image's compiled dependencies, but always execute the edited Python file.
    name = package + "._rsi_candidate"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module.RMSNorm


@torch.inference_mode()
def run(phase, seed):
    cls = load()
    torch.manual_seed(seed)
    rows, width = {"search": (128, 4096), "holdout": (87, 3072), "health": (17, 1024)}[
        phase
    ]
    layer = cls(width, eps=1e-6).cuda().float()
    layer.weight.copy_(torch.randn(width, device="cuda"))
    x = torch.randn((rows, width), device="cuda", dtype=torch.float32)
    x[0] = 0
    original = x.clone()
    ref = (
        original
        * torch.rsqrt(original.square().mean(-1, keepdim=True) + 1e-6)
        * layer.weight.clone()
    )

    def batch():
        for _ in range(30):
            layer.forward_native(x)

    def verify():
        y = layer.forward_native(x)
        torch.testing.assert_close(y, ref, rtol=3e-5, atol=1e-5)
        torch.testing.assert_close(x, original, rtol=0, atol=0)

    verify()
    batch()
    torch.cuda.synchronize()
    samples = []
    for _ in range(7):
        start = time.perf_counter_ns()
        batch()
        torch.cuda.synchronize()
        samples.append((time.perf_counter_ns() - start) / 30000)
    verify()
    with torch.profiler.profile(
        activities=[
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA,
        ]
    ) as prof:
        batch()
        torch.cuda.synchronize()
    events = sorted(prof.key_averages(), key=lambda e: -e.self_device_time_total)
    return {
        "latency_us": statistics.median(samples),
        "samples_us": samples,
        "quality_ok": True,
        "hotspots": [
            {"name": e.key, "self_us": e.self_device_time_total} for e in events[:8]
        ],
    }


if __name__ == "__main__":
    with redirect_stdout(sys.stderr):
        result = run(sys.argv[1], int(sys.argv[2]))
    print(json.dumps(result, allow_nan=False))

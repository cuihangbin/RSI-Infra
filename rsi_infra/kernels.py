"""Generate standalone RMSNorm implementations from bounded synthesis parameters."""

import subprocess
import sys
from pathlib import Path

CPU_BASE = """from array import array
from math import sqrt


def rms(x):
    scale = 1.0 / sqrt(sum(v * v for v in x) / len(x) + 1e-6)
    return array("f", (v * scale for v in x))
"""

CPU_BINDING = """import ctypes
from array import array
from pathlib import Path

native = ctypes.CDLL(str(Path(__file__).with_name("norm.so"))).rms
native.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
native.restype = None


def rms(x):
    if x.typecode != "f" or not x:
        raise ValueError("expected a nonempty float array")
    output = array("f", [0]) * len(x)
    native(x.buffer_info()[0], output.buffer_info()[0], len(x))
    return output
"""

GPU_BASE = """import torch


def rms(x):
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6)
"""


def native_source(width):
    if type(width) is not int or not 1 <= width <= 64:
        raise ValueError("invalid unroll factor")
    lanes = range(width)
    init = ", ".join(f"s{i} = 0" for i in lanes)
    body = "\n".join(f"        s{i} += (double)x[j+{i}] * x[j+{i}];" for i in lanes)
    reduction = " + ".join(f"s{i}" for i in lanes)
    return f"""#include <math.h>
#include <stddef.h>

void rms(const float *x, float *y, size_t n) {{
    double {init};
    size_t j = 0;
    for (; j + {width} <= n; j += {width}) {{
{body}
    }}
    double total = {reduction};
    for (; j < n; ++j) total += (double)x[j] * x[j];
    double scale = 1.0 / sqrt(total / n + 1e-6);
    for (j = 0; j < n; ++j) y[j] = (float)(x[j] * scale);
}}
"""


def triton_source(warps):
    if type(warps) is not int or warps not in (1, 2, 4, 8):
        raise ValueError("invalid warp count")
    return f"""import torch
import triton
import triton.language as tl


@triton.jit
def _rms(X, Y, N: tl.constexpr, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * N + tl.arange(0, BLOCK)
    mask = tl.arange(0, BLOCK) < N
    values = tl.load(X + offsets, mask=mask, other=0.0).to(tl.float32)
    scale = 1.0 / tl.sqrt(tl.sum(values * values, axis=0) / N + 1e-6)
    tl.store(Y + offsets, values * scale, mask=mask)


def rms(x):
    assert x.is_cuda and x.is_contiguous() and x.dtype == torch.float32
    n = x.shape[-1]
    assert 0 < n <= 8192
    y = torch.empty_like(x)
    _rms[(x.numel() // n,)](x, y, n, triton.next_power_of_2(n), num_warps={warps})
    return y
"""


def emit(backend, value=None):
    if backend == "cpu":
        if value is None:
            return {"op.py": CPU_BASE}
        return {"op.py": CPU_BINDING, "norm.c": native_source(value)}
    if backend == "triton":
        return {"op.py": GPU_BASE if value is None else triton_source(value)}
    raise ValueError("unknown kernel backend")


def compile_kernel(directory):
    if (directory / "norm.c").exists():
        subprocess.run(
            [
                "cc",
                "-O3",
                "-fPIC",
                "-dynamiclib" if sys.platform == "darwin" else "-shared",
                "norm.c",
                "-o",
                "norm.so",
                "-lm",
            ],
            cwd=directory,
            capture_output=True,
            check=True,
            timeout=60,
        )


def probe_command(backend, phase, seed):
    return [
        sys.executable,
        "-B",
        str(Path(__file__).with_name("probe.py")),
        backend,
        phase,
        str(seed),
    ]

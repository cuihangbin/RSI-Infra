"""Optional GPU profiling agent. Measurements are advisory, never ranking inputs."""

import argparse
import csv
import io
import json
import math
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean

from .profiling import parse_nsys

REQUIRED = ("gpu", "busy_pct", "used_mib", "total_mib")
OPTIONAL = ("sm_pct", "tensor_pct", "dram_pct", "tx_gbps", "rx_gbps")


def metric(value, name):
    number = float(value)
    if not math.isfinite(number) or number < 0 or (name.endswith("_pct") and number > 100):
        raise ValueError(f"invalid {name}")
    return number


def snapshot(ids):
    result = subprocess.run(
        ["nvidia-smi", "--id=" + ",".join(ids),
         "--query-gpu=index,utilization.gpu,memory.used,memory.total",
         "--format=csv,noheader,nounits"],
        text=True, capture_output=True, check=True, timeout=10,
    )
    rows = list(csv.DictReader(io.StringIO(result.stdout), REQUIRED, skipinitialspace=True))
    if sorted(row["gpu"] for row in rows) != sorted(ids):
        raise ValueError("missing or duplicate GPU in nvidia-smi snapshot")
    return rows


def diagnose(rows, work_flops=None, wall_s=None, peak_tflops=None):
    """One equally spaced series per device, for one measurement window."""
    groups = {}
    for row in rows:
        gpu = row["gpu"]
        if not gpu or not gpu.isdecimal():
            raise ValueError("expected numeric GPU index")
        values = {key: metric(row[key], key) for key in REQUIRED[1:]}
        values.update({k: metric(row[k], k) for k in OPTIONAL if row.get(k)})
        if not 0 <= values["used_mib"] <= values["total_mib"] or not values["total_mib"]:
            raise ValueError("invalid device memory")
        groups.setdefault(gpu, []).append(values)
    if not groups:
        raise ValueError("empty GPU sample window")
    devices = {}
    for gpu, samples in groups.items():
        if any(s.keys() != samples[0].keys() or s["total_mib"] != samples[0]["total_mib"]
               for s in samples):
            raise ValueError("inconsistent GPU fields or capacity")
        devices[gpu] = {
            "samples": len(samples),
            "mean_busy_pct": mean(s["busy_pct"] for s in samples),
            "peak_used_mib": max(s["used_mib"] for s in samples),
            "total_mib": samples[0]["total_mib"],
        }
        for key in OPTIONAL:
            if key in samples[0]:
                devices[gpu]["mean_" + key] = mean(s[key] for s in samples)

    busy = [d["mean_busy_pct"] for d in devices.values()]
    gap = max(busy) - min(busy)
    hints = []
    if gap >= 15:
        hints.append("Compare per-rank token counts and arrival times at collectives.")
    if any(d["peak_used_mib"] >= 0.95 * d["total_mib"] for d in devices.values()):
        hints.append("Check KV capacity, allocator reservations and preemptions.")
    if any(d.get("mean_dram_pct", 0) >= 80 for d in devices.values()):
        hints.append("Inspect DRAM throughput and arithmetic intensity of hot kernels.")
    if any(d.get("mean_sm_pct", 0) - d.get("mean_tensor_pct", 100) >= 40
           for d in devices.values()):
        hints.append("Inspect non-matrix work and synchronization on the GPU timeline.")
    report = {"devices": devices, "busy_spread_pp": gap, "investigate": hints}
    if any(x is not None for x in (work_flops, wall_s, peak_tflops)):
        if not all(x is not None and math.isfinite(x) and x > 0
                   for x in (work_flops, wall_s, peak_tflops)):
            raise ValueError("MFU needs positive total work, wall time and per-GPU peak")
        report["mfu_pct"] = 100 * work_flops / wall_s / len(devices) / peak_tflops / 1e12
        report["mfu_inputs"] = dict(work_flops=work_flops, wall_s=wall_s,
                                    peak_tflops=peak_tflops)
    return report


def monitored(runner, gpu_ids):
    """Sample local physical devices during one invocation of a trusted runner."""
    ids = gpu_ids.split(",")
    if len(set(ids)) != len(ids) or not all(i.isdecimal() for i in ids):
        raise ValueError("provide distinct comma-separated physical GPU indexes")

    def measure(task):
        stop = threading.Event()

        def collect():
            samples = []
            while True:
                samples.extend(snapshot(ids))
                if stop.wait(1):
                    break
            return samples

        with ThreadPoolExecutor(max_workers=1) as executor:
            metrics = executor.submit(collect)
            try:
                result = runner(task)
            finally:
                stop.set()
            report = diagnose(metrics.result())
        return dict(result, local_gpu=report)

    return measure


def ncu_metrics(text):
    """Read ncu --page details --csv metric rows, retaining units per kernel."""
    lines = csv.reader(io.StringIO(text))
    names = ["Kernel Name", "Metric Name", "Metric Unit", "Metric Value"]
    for row in lines:
        if all(name in row for name in names):
            columns = [row.index(name) for name in names]
            break
    else:
        raise ValueError("missing Nsight Compute details header")
    result = []
    for row in lines:
        if len(row) > max(columns):
            kernel, name, unit, value = (row[i] for i in columns)
            if name != "Metric Name" and unit == "%":
                result.append(dict(kernel=kernel, metric=name, unit=unit,
                                   value=metric(value.replace(",", ""), name)))
    if not result:
        raise ValueError("no percentage metrics in Nsight Compute export")
    return result


def main(argv):
    parser = argparse.ArgumentParser(description="Analyze one serving GPU window.")
    parser.add_argument("samples", type=Path, help="normalized telemetry CSV")
    parser.add_argument("--nsys", type=Path, help="cuda_gpu_kern_sum CSV")
    parser.add_argument("--ncu", type=Path, help="Nsight Compute details CSV")
    parser.add_argument("--work-flops", type=float)
    parser.add_argument("--wall-s", type=float)
    parser.add_argument("--peak-tflops", type=float, help="per GPU")
    args = parser.parse_args(argv)
    try:
        with args.samples.open(encoding="utf-8-sig", newline="") as src:
            result = diagnose(csv.DictReader(src), args.work_flops,
                              args.wall_s, args.peak_tflops)
        if args.nsys:
            result["top_kernels"] = parse_nsys(args.nsys.read_text(encoding="utf-8-sig"))
        if args.ncu:
            result["kernel_percentages"] = ncu_metrics(args.ncu.read_text(encoding="utf-8-sig"))
        print(json.dumps(result, allow_nan=False, indent=2))
    except (KeyError, ValueError, OSError, TypeError, csv.Error) as exc:
        parser.error(str(exc))

"""CPU and CUDA hotspot evidence, collected outside benchmark timing."""

import csv
import io
import math
import subprocess


def parse_nsys(text):
    lines = csv.reader(io.StringIO(text))
    for row in lines:
        header = [s.strip() for s in row]
        if "Name" in header and "Total Time (ns)" in header:
            break
    else:
        raise ValueError("missing cuda_gpu_kern_sum header")
    top = []
    for row in lines:
        if len(row) != len(header):
            continue
        ns = float(row[header.index("Total Time (ns)")].replace(",", ""))
        if not math.isfinite(ns) or ns < 0:
            raise ValueError("invalid CUDA time")
        top.append({"name": row[header.index("Name")], "total_us": ns / 1000})
    if not top:
        raise ValueError("Nsight found no GPU kernels")
    return sorted(top, key=lambda x: -x["total_us"])[:10]


def nsight(command, directory, output, timeout):
    prefix = str(output.absolute())
    subprocess.run(
        [
            "nsys",
            "profile",
            "--trace=cuda,nvtx",
            "--sample=none",
            "--output",
            prefix,
            *command,
        ],
        cwd=directory,
        check=True,
        capture_output=True,
        timeout=timeout,
    )
    proc = subprocess.run(
        [
            "nsys",
            "stats",
            "--report",
            "cuda_gpu_kern_sum",
            "--format",
            "csv",
            "--output",
            "-",
            prefix + ".nsys-rep",
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    return parse_nsys(proc.stdout)

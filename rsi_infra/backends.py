"""Render argv fragments for an operator-owned test harness."""

import json
import subprocess


def flags(engine, config):
    chunk = str(config["chunk_tokens"])
    fraction = str(config["memory_fraction"])
    backend = config["attention"]
    if engine == "sglang":
        return [
            "--chunked-prefill-size",
            chunk,
            "--mem-fraction-static",
            fraction,
            "--attention-backend",
            backend.lower(),
        ]
    if engine == "vllm":
        return [
            "--enable-chunked-prefill",
            "--max-num-batched-tokens",
            chunk,
            "--gpu-memory-utilization",
            fraction,
            "--attention-backend",
            backend.upper(),
        ]
    raise ValueError("expected sglang or vllm")


def external(path, timeout, task):
    process = subprocess.run(
        [path],
        input=json.dumps(task),
        capture_output=True,
        text=True,
        timeout=timeout,
        check=True,
    )
    return json.loads(process.stdout)

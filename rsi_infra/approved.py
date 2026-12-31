"""Private worker for one owner-approved experiment. Never fetch PR code."""

import json
import os
from pathlib import Path
import re
import subprocess
import sys

from . import backends, coordinator, gpu, profiling


def validate_job(job):
    if (set(job) != {"pr", "comment", "base", "head", "action"}
            or job["action"] not in ("rsi", "profile", "benchmark")
            or not all(type(job[k]) is int and job[k] > 0 for k in ("pr", "comment"))
            or not all(re.fullmatch("[0-9a-f]{40}", job[k]) for k in ("base", "head"))):
        raise ValueError("invalid GPU request")


def compare(spec, runner, selected):
    # Compare both revisions even when all serving knobs are identical.
    report = {"decision": "keep_baseline"}
    winner = {"name": "PR", "config": dict(selected, revision="head")}
    coordinator.verify(report, dict(spec["baseline"], revision="base"), winner, spec, runner)
    return report


def experiment(plan, action):
    spec = json.loads((plan / "spec.json").read_text())
    coordinator.validate(spec)
    devices = (plan / "gpus").read_text().strip()

    def measure(task):
        config = task["config"].copy()
        revision = config.pop("revision", "head")
        return backends.external(str(plan / revision), 600, dict(task, config=config))

    runner = gpu.monitored(measure, devices)
    report = {"spec": spec, "gpus": devices}
    selected = spec["baseline"]
    if action == "rsi":
        # Search only on the staged head. Keep the base revision out of selection.
        search = coordinator.run(spec, runner)
        report["search"] = search
        selected = search["selected"]
    report["comparison"] = compare(spec, runner, selected)
    return report


def profile(plan, output):
    command = [str(plan / "workload")]
    kernels = profiling.nsight(command, plan, output / "timeline", 600)
    proc = subprocess.run(
        ["ncu", "--csv", "--page", "details", "--launch-count", "5", *command],
        cwd=plan, capture_output=True, text=True, check=True, timeout=600,
    )
    (output / "ncu.csv").write_text(proc.stdout)
    return {"top_kernels": kernels, "metrics": gpu.ncu_metrics(proc.stdout)}


def markdown(job, report):
    lines = [f"# {job['action']} for PR #{job['pr']}", "",
             f"Base `{job['base']}` · Head `{job['head']}`", ""]
    if "top_kernels" in report:
        lines.append("## Nsight Systems, total GPU time")
        for row in report["top_kernels"]:
            lines.append(f"- {row['total_us']:.1f} µs · {row['name']}")
        lines.append("\n## Nsight Compute, first five launches")
        for row in report["metrics"]:
            lines.append(f"- {row['kernel']} · {row['metric']} {row['value']:.2f}%")
        return "\n".join(lines)
    if "search" in report:
        search = report["search"]
        lines.extend([f"Head tuning: {search['decision']} ({search['reason']})",
                      f"Selected knobs: `{json.dumps(search['selected'], sort_keys=True)}`", ""])
    comparison = report["comparison"]
    holdout = comparison["holdout"]
    lines.extend([f"Final comparison: {comparison['decision']} ({comparison['reason']})", "",
                  "| Order | Revision | Goodput req/s | Worst P99 TTFT ms | Worst P99 TPOT ms | Quality and errors OK | SLO OK |",
                  "|---|---|---:|---:|---:|---|---|"])
    hints = set()
    for order, group in (("AB", holdout), ("BA", holdout["reverse"])):
        for name in ("baseline", "challenger"):
            m = group[name]["metrics"]
            lines.append(f"| {order} | {name} | {m['goodput']:.3f} | {m['ttft_ms']:.2f} "
                         f"| {m['tpot_ms']:.2f} | {m['valid']} | {m['slo_ok']} |")
            for row in group[name]["samples"]:
                hints.update(row["local_gpu"]["investigate"])
    for order, group in (("AB", holdout), ("BA", holdout["reverse"])):
        a, b = (group[k]["metrics"]["goodput"] for k in ("baseline", "challenger"))
        gain = f"{b / a - 1:+.2%}" if a else "undefined (zero baseline)"
        lines.append(f"\n{order} goodput change: {gain}")
    lines.append("\n## GPU observations to investigate")
    lines.extend("- " + h for h in sorted(hints or {"No telemetry flags."}))
    return "\n".join(lines)


def execute(root, job):
    import fcntl

    validate_job(job)
    plan = root / "plans" / str(job["pr"]) / job["base"] / job["head"]
    if not plan.is_dir():
        raise ValueError("no trusted plan for this pair of revisions")
    with (root / "worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        output = root / "runs" / str(job["comment"])
        output.mkdir(parents=True, exist_ok=False)
        (output / "request.json").write_text(json.dumps(job))
        if job["action"] == "profile":
            report = profile(plan, output)
        else:
            report = experiment(plan, job["action"])
        (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False))
        (output / "report.md").write_text(markdown(job, report) + "\n")
        print("Private report saved in", output)


if __name__ == "__main__":
    os.umask(0o077)
    execute(Path.home() / ".rsi-gpu", json.load(sys.stdin))

"""Single-node vLLM MoE topology search with a fixed device budget."""

import math

from .coordinator import measure_group, number, validate, verdict, verify


def divisors(n):
    return [i for i in range(1, n + 1) if n % i == 0]


def layouts(gpus):
    """One EP domain per engine, or plain TP when DP is one."""
    for replicas in divisors(gpus):
        world = gpus // replicas
        for tp in divisors(world):
            dp = world // tp
            for ep in ([world, 1] if dp == 1 and world > 1 else [world]):
                yield dict(tp=tp, dp=dp, ep=ep, replicas=replicas)


def estimate(p, layout):
    tp, dp, ep = (layout[k] for k in ("tp", "dp", "ep"))
    partitions = dp * layout["replicas"]
    kv = p["kv_heads"]
    reasons = []
    if any(h % tp for h in [p["heads"], *p.get("other_heads", [])]):
        reasons.append("head_partition")
    if max(kv, tp) % min(kv, tp):
        reasons.append("kv_partition")
    if p["experts"] % ep:
        reasons.append("uneven_expert_placement")
    if ep == 1 and p["expert_width"] % tp:
        reasons.append("expert_tensor_partition")
    # Aggregate storage estimates are inputs, not inferred from model names.
    weights = (p["dense_gib"] / tp + p["expert_gib"] / max(tp, ep)
               + p["replicated_gib"])
    local_kv = max(1, kv // tp)
    sequences = math.ceil(p["concurrency"] / partitions)
    cache = (sequences * p["context"] * p["kv_layers"] * local_kv
             * p["head_dim"] * 2 * p["kv_bytes"] / (1 << 30))
    total = weights + cache + p["reserve_gib"]
    if total > p["device_gib"]:
        reasons.append("device_memory")
    # Estimate one attention output all-reduce per layer for a packed step.
    rows = math.ceil(p["step_tokens"] / partitions)
    tx = rows * p["hidden"] * p["activation_bytes"] * p["layers"] * 2 * (tp - 1) / tp
    return {
        "topology": layout, "rejected_by": reasons,
        "weight_gib_per_gpu": weights, "kv_gib_per_gpu": cache,
        "total_gib_per_gpu": total, "kv_replication": max(1, tp // kv),
        "attention_tx_mib_per_gpu": tx / (1 << 20),
        "attention_bus_ms": tx / (p["bus_gbps"] * 1e6),
    }


def candidates(p):
    for key in ("gpus", "heads", "kv_heads", "experts", "expert_width", "hidden",
                "head_dim", "context", "concurrency", "layers", "kv_layers",
                "activation_bytes", "kv_bytes", "step_tokens"):
        if type(p[key]) is not int or p[key] <= 0:
            raise ValueError(f"expected positive integer {key}")
    if any(type(h) is not int or h <= 0 for h in p.get("other_heads", [])):
        raise ValueError("invalid other_heads")
    if p["kv_layers"] > p["layers"] or p["heads"] % p["kv_heads"]:
        raise ValueError("inconsistent layer or head counts")
    for key in ("dense_gib", "expert_gib", "replicated_gib", "reserve_gib",
                "device_gib", "bus_gbps"):
        if not number(p[key]) or p[key] < 0:
            raise ValueError(f"invalid {key}")
    if not p["device_gib"] or not p["bus_gbps"]:
        raise ValueError("device capacity and bandwidth must be positive")
    plans = [estimate(p, t) for t in layouts(p["gpus"])]
    return sorted(plans, key=lambda item: (bool(item["rejected_by"]),
                                           item["attention_bus_ms"],
                                           item["total_gib_per_gpu"]))


def name(t):
    return f"{t['replicas']}xTP{t['tp']}-DP{t['dp']}-EP{t['ep']}"


def search(spec, runner=None):
    validate(spec)
    if spec["engine"] != "vllm" or any(spec["space"].values()):
        raise ValueError("topology search requires vllm and fixed serving knobs")
    p = spec["parallelism"]
    plans = candidates(p)
    baseline = p["baseline"]
    eligible = {name(r["topology"]): r["topology"] for r in plans if not r["rejected_by"]}
    if baseline not in eligible:
        raise ValueError("baseline must name a feasible layout")
    if (spec["tp"] != eligible[baseline]["tp"]
            or spec["replay"]["replicas"] != eligible[baseline]["replicas"]):
        raise ValueError("baseline TP/replica mismatch")
    allowed = p.get("allow", list(eligible))
    if not set(allowed) <= eligible.keys() or baseline not in allowed:
        raise ValueError("allow must contain the baseline and only feasible layouts")
    order = [k for k in eligible if k in allowed and k != baseline][:spec["search"]["budget"]]
    report = dict(mode="plan", decision="unmeasured", experiment=spec,
                  estimates=plans, trial_order=order, baseline_name=baseline)
    if not runner:
        return report
    if not order:
        raise ValueError("no challenger to measure")

    def config(key):
        return dict(spec["baseline"], topology=eligible[key])

    base = config(baseline)
    seeds = spec["search"]["train_seeds"]
    control = measure_group(spec, base, seeds, runner)
    if not control["metrics"]["valid"]:
        raise ValueError("invalid topology baseline")
    report.update(mode="topology", decision="keep_baseline", selected=base,
                  baseline=control, trials=[], reason="no_passing_candidate")
    winner = None
    for key in order:
        trial = measure_group(spec, config(key), seeds, runner)
        status = verdict(trial["metrics"], control["metrics"], spec["search"]["min_gain"])
        trial.update(name=key, verdict=status)
        report["trials"].append(trial)
        if status == "pass" and (
            winner is None or trial["metrics"]["goodput"] > winner["metrics"]["goodput"]
        ):
            winner = trial
    if winner:
        verify(report, base, winner, spec, runner)
    return report

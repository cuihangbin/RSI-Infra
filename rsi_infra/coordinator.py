"""Run a bounded search and reserve unseen traces for a single final decision."""

import hashlib
import json
import math
from statistics import mean

from .agents import SPECIALISTS, label, plans, propose
from .backends import flags
from .replay import replay


def number(v):
    return type(v) in (int, float) and math.isfinite(v)


def validate(spec):
    base, space = spec["baseline"], spec["space"]
    keys = {a.key for a in SPECIALISTS}
    if set(base) != keys or set(space) != keys:
        raise ValueError(
            "baseline and space must cover exactly the four specialist knobs"
        )
    if spec["engine"] not in ("sglang", "vllm") or not spec["workload_id"]:
        raise ValueError("unknown engine or empty workload ID")
    if type(spec["tp"]) is not int or spec["tp"] < 1:
        raise ValueError("invalid TP size")
    for key in keys:
        if not isinstance(space[key], list):
            raise TypeError("expected an array of options")
        for v in [base[key]] + space[key]:
            if key == "attention":
                valid = isinstance(v, str) and v.replace("_", "").isalnum()
            elif key == "chunk_tokens":
                valid = type(v) is int and v > 0
            else:
                valid = (
                    number(v) and 0 <= v <= 1 and (key != "memory_fraction" or v > 0)
                )
            if not valid:
                raise ValueError(f"invalid {key}")
        if len(set(space[key])) != len(space[key]):
            raise ValueError("duplicate options")
    for key in ("replicas", "requests"):
        if type(spec["replay"][key]) is not int or spec["replay"][key] <= 0:
            raise ValueError(f"invalid {key}")
    search = spec["search"]
    train, test = search["train_seeds"], search["holdout_seeds"]
    if not train or not test or set(train).intersection(test):
        raise ValueError("provide disjoint, nonempty search and holdout seeds")
    for seeds in (train, test):
        if len(set(seeds)) != len(seeds) or any(type(s) is not int for s in seeds):
            raise ValueError("use unique integer seeds")
    for key in ("budget", "max_width"):
        if type(search[key]) is not int or search[key] < 1:
            raise ValueError(f"invalid {key}")
    if search["max_width"] > len(keys):
        raise ValueError("too many concurrent changes")
    if not number(search["min_gain"]) or search["min_gain"] < 0:
        raise ValueError("invalid min_gain")
    for field in ("ttft_ms", "tpot_ms"):
        if not number(spec["slo"][field]) or spec["slo"][field] <= 0:
            raise ValueError("invalid SLO")


def check(row, requests):
    for key in ("goodput", "ttft_ms", "tpot_ms", "hit_rate", "error_tokens"):
        if not number(row[key]) or row[key] < 0:
            raise ValueError(f"invalid {key} in measurement")
    if row["hit_rate"] > 1 or type(row["quality_ok"]) is not bool:
        raise ValueError("invalid quality or cache report")
    if type(row["requests"]) is not int or row["requests"] != requests or requests <= 0:
        raise ValueError("incomplete workload")
    if type(row["failures"]) is not int or not 0 <= row["failures"] <= requests:
        raise ValueError("invalid failure count")


def summarize(rows, slo):
    return {
        "goodput": mean(r["goodput"] for r in rows),
        "ttft_ms": max(r["ttft_ms"] for r in rows),
        "tpot_ms": max(r["tpot_ms"] for r in rows),
        "hit_rate": mean(r["hit_rate"] for r in rows),
        "error_tokens": mean(r["error_tokens"] for r in rows),
        "valid": all(r["quality_ok"] and not r["failures"] for r in rows),
        "slo_ok": all(r[k] <= slo[k] for r in rows for k in ("ttft_ms", "tpot_ms")),
    }


def verdict(candidate, base, gain):
    if not candidate["valid"]:
        return "quality_or_errors"
    if not candidate["slo_ok"]:
        return "latency"
    if candidate["goodput"] <= base["goodput"] or (
        candidate["goodput"] < base["goodput"] * (1 + gain)
    ):
        return "insufficient_gain"
    return "pass"


def measure_group(spec, config, seeds, runner, phase="search"):
    rows = []
    for seed in seeds:
        task = {
            "workload_id": spec["workload_id"],
            "engine": spec["engine"],
            "tp": spec["tp"],
            "replicas": spec["replay"]["replicas"],
            "requests": spec["replay"]["requests"],
            "config": config,
            "argv": flags(spec["engine"], config),
            "seed": seed,
            "phase": phase,
            "slo": spec["slo"],
        }
        if "topology" in config:
            layout = config["topology"]
            task.update(layout)
            task["argv"].extend(["--tensor-parallel-size", str(layout["tp"]),
                                 "--data-parallel-size", str(layout["dp"])])
            if layout["ep"] > 1:
                task["argv"].append("--enable-expert-parallel")
        row = runner(task) if runner else replay(
            spec["replay"], config, spec["slo"], seed
        )
        check(row, task["requests"])
        rows.append(dict(row, seed=seed))
    return {"config": config, "metrics": summarize(rows, spec["slo"]), "samples": rows}


def verify(report, base, winner, spec, runner):
    """Keep the same winner fixed. Test both orders for every live seed."""
    search = spec["search"]
    a, b = "baseline", "challenger"
    configs = {a: base, b: winner["config"]}
    orders = [(a, b), (b, a)] if runner else [(a, b)]
    groups = [{key: [] for key in configs} for _ in orders]
    for seed in search["holdout_seeds"]:
        for order, group in zip(orders, groups):
            for key in order:
                result = measure_group(spec, configs[key], [seed], runner, "holdout")
                group[key].extend(result["samples"])
    reasons = []
    for group in groups:
        for key, rows in group.items():
            group[key] = {
                "config": configs[key], "samples": rows,
                "metrics": summarize(rows, spec["slo"]),
            }
        if not group[a]["metrics"]["valid"]:
            raise ValueError("invalid holdout baseline")
        reasons.append(verdict(group[b]["metrics"], group[a]["metrics"], search["min_gain"]))
    holdout = dict(groups[0], name=winner["name"])
    if runner:
        holdout.update(protocol="ABBA", reverse=groups[1], verdicts=reasons)
    report["holdout"] = holdout
    report["reason"] = reasons[0] if len(set(reasons)) == 1 else "order_disagreement"
    if report["reason"] == "pass":
        report.update(decision="recommend", selected=winner["config"])


def run(spec, runner=None, choose=None, previous=None, runner_id=""):
    validate(spec)
    mode = "external" if runner else "simulation"
    if not runner:
        sim = spec["replay"]
        if "profiles" not in sim:
            raise ValueError("this spec requires --runner")
        for key in (
            "blocks",
            "shadow_blocks",
            "block_size",
            "output_tokens",
            "families",
            "prefix_tokens",
            "suffix_tokens",
        ):
            if type(sim[key]) is not int or sim[key] <= 0:
                raise ValueError(f"invalid {key}")
        for key in ("interval_ms", "launch_ms"):
            if not number(sim[key]) or sim[key] < 0:
                raise ValueError(f"invalid {key}")
        for profile in sim["profiles"].values():
            if any(
                not number(profile[k]) or profile[k] <= 0
                for k in ("prefill_ms", "decode_ms")
            ):
                raise ValueError("invalid synthetic latency")
    stamp = json.dumps([spec, mode, runner_id], sort_keys=True, allow_nan=False)
    fingerprint = hashlib.sha256(stamp.encode()).hexdigest()
    prior = {}
    if previous is not None:
        if previous["fingerprint"] != fingerprint:
            raise ValueError("history is from a different experiment")
        prior = previous["priority"].copy()
        if not all(number(v) for v in prior.values()):
            raise ValueError("invalid prior")
    search = spec["search"]
    base = spec["baseline"]
    train = search["train_seeds"]
    slo = spec["slo"]

    def measure(config, seeds):
        return measure_group(spec, config, seeds, runner)

    baseline = measure(base, train)
    if not baseline["metrics"]["valid"]:
        raise ValueError("invalid baseline, check quality and failed requests")
    board = {
        "base": base,
        "space": spec["space"],
        "metrics": baseline["metrics"],
        "slo": slo,
        "engine": spec["engine"],
        "history": prior.copy(),
    }
    proposals = propose(board, choose)
    trials = []
    winner = None
    singles = {}
    for group in plans(proposals, search["max_width"], prior):
        if len(trials) >= search["budget"]:
            break
        config = dict(base, **{p.key: p.value for p in group})
        trial = measure(config, train)
        summary = trial["metrics"]
        reason = verdict(summary, baseline["metrics"], search["min_gain"])
        name = label(group)
        trial.update(name=name, verdict=reason)
        trials.append(trial)
        # Weak singletons can still interact well. Record raw non-additivity
        # separately from eligibility, which always requires the full gates.
        delta = summary["goodput"] - baseline["metrics"]["goodput"]
        if len(group) == 1:
            singles[name] = delta if summary["valid"] else None
        elif summary["valid"] and all(singles[p.label] is not None for p in group):
            trial["interaction_rps"] = delta - sum(singles[p.label] for p in group)
        prior[name] = delta if summary["valid"] else -1e12
        if reason == "pass" and (
            winner is None or summary["goodput"] > winner["metrics"]["goodput"]
        ):
            winner = trial

    report = {
        "mode": mode,
        "fingerprint": fingerprint,
        "experiment": spec,
        "baseline": baseline,
        "proposals": [vars(p) for p in proposals],
        "trials": trials,
        "priority": prior,
        "decision": "keep_baseline",
        "selected": base,
        "reason": "no_passing_candidate",
    }
    if winner:
        verify(report, base, winner, spec, runner)
    return report

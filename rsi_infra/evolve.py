"""Nested optimization of source and proposal policies on matched workloads."""

import argparse
import difflib
import hashlib
import json
import math
import shutil
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

from . import kernels, releases, source
from .profiling import nsight

SEEDS = {"search": (13, 29), "holdout": (101, 211), "health": (317,)}
FAILURES = (
    ValueError,
    KeyError,
    TypeError,
    SyntaxError,
    OSError,
    subprocess.SubprocessError,
)


def validate(sample):
    latency = sample["latency_us"]
    if type(latency) not in (int, float) or not math.isfinite(latency) or latency <= 0:
        raise ValueError("invalid latency")
    if sample["quality_ok"] is not True:
        raise ValueError("output failed reference check")
    if not isinstance(sample["hotspots"], list):
        raise TypeError("expected a profile")
    json.dumps(sample, allow_nan=False)
    return sample


def assess(measure, directory, phase):
    rows = [validate(measure(directory, phase, s)) for s in SEEDS[phase]]
    return {
        "latency_us": statistics.median(r["latency_us"] for r in rows),
        "samples": rows,
    }


def beats(control, trial, min_gain):
    return all(
        t["latency_us"] < c["latency_us"]
        and t["latency_us"] <= c["latency_us"] * (1 - min_gain)
        for c, t in zip(control["samples"], trial["samples"])
    )


def patch(base, changed):
    parts = []
    for name, value in changed.items():
        lines = difflib.unified_diff(
            base.get(name, "").splitlines(True),
            value.splitlines(True),
            fromfile="a/" + name if name in base else "/dev/null",
            tofile="b/" + name,
        )
        for line in lines:
            parts.append(
                line
                if line.endswith("\n")
                else line + "\n\\ No newline at end of file\n"
            )
    return "".join(parts)


def explain(exc):
    if isinstance(exc, subprocess.CalledProcessError):
        log = exc.stderr or ""
        if isinstance(log, bytes):
            log = log.decode(errors="replace")
        return f"runner exit {exc.returncode}: {log[-1200:]}"
    return str(exc)[:1200]


def save(out, report):
    temp = out / "report.tmp"
    temp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    temp.replace(out / "report.json")


def mutation(backend, policy, parent, tried):
    """Mutate the winning program, changing the search radius after each match."""
    choices = list(range(1, 33)) if backend == "cpu" else [1, 2, 4, 8]
    remaining = [v for v in choices if v not in tried]
    if not remaining:
        return None
    if policy == "local":
        return min(remaining, key=lambda n: abs(n - parent))
    return max(remaining, key=lambda n: min(abs(n - a) for a in tried or {parent}))


def campaign(args, out, work, report):
    external = args.backend == "source"
    baseline_dir = work / "base"
    if external:
        report["commit"] = source.snapshot(args.repo, baseline_dir)
        base = source.read_targets(baseline_dir, args.file)
    else:
        baseline_dir.mkdir()
        base = kernels.emit(args.backend)
        for key, value in base.items():
            (baseline_dir / key).write_text(value)

    def measure(directory, phase, seed):
        if external:
            return source.container(
                args.image,
                args.harness,
                directory,
                phase,
                seed,
                args.gpus,
                args.timeout,
            )
        proc = subprocess.run(
            kernels.probe_command(args.backend, phase, seed),
            cwd=directory,
            capture_output=True,
            text=True,
            check=True,
            timeout=args.timeout,
        )
        return json.loads(proc.stdout)

    def materialize(files, directory):
        if external:
            shutil.copytree(baseline_dir, directory)
        else:
            directory.mkdir()
        for key, value in files.items():
            (directory / key).write_text(value, encoding="utf-8")
        if not external:
            kernels.compile_kernel(directory)

    def profile(directory, tag):
        if args.nsys:
            return nsight(
                kernels.probe_command(args.backend, "nsys", 13),
                directory,
                out / tag,
                args.timeout,
            )
        return None

    start = assess(measure, baseline_dir, "search")
    report["baseline"] = start
    report["nsight_baseline"] = profile(baseline_dir, "baseline")
    champion, champion_files, champion_id = start, base, "baseline"
    policy = "local"
    heuristic = (
        "Reduce the largest self-time hotspot with a small semantic-preserving edit."
    )
    challenger_hint = "Test an alternative algorithm or memory layout."
    signature = hashlib.sha256(
        json.dumps(
            [
                args.backend,
                report.get("commit"),
                base,
                args.image,
                args.model,
                args.gpus,
                hashlib.sha256(args.harness.read_bytes()).hexdigest()
                if external
                else None,
            ],
            sort_keys=True,
        ).encode()
    ).hexdigest()
    report["signature"] = signature
    parent = 4
    if args.experience:
        history = json.loads(args.experience.read_text())
        if history["signature"] != signature or history["decision"] not in (
            "staged",
            "verified",
        ):
            raise ValueError("experience needs a matching, validated campaign")
        prior = history["learned"]
        if (
            prior["policy"] not in ("local", "explore")
            or type(prior["center"]) is not int
            or not 1 <= prior["center"] <= 32
        ):
            raise ValueError("invalid experience")
        policy = prior["policy"]
        parent = prior["center"]
        heuristic = prior["heuristic"][:500]
        report["warm_start"] = prior
    tried = set()
    feedback = []
    save(out, report)
    for rnd in range(1, args.rounds + 1):
        winner = None
        contenders = []
        challenger = "explore" if policy == "local" else "local"
        for role in (policy, challenger):
            tag = f"r{rnd}-{role}"
            row = {"id": tag, "parent": champion_id, "policy": role}
            try:
                if external:
                    # Compare the incumbent prompt with a proposed replacement on
                    # the same source. Promote the prompt only after measuring its child.
                    row["tested_strategy"] = (
                        heuristic if role == policy else challenger_hint
                    )
                    context = {
                        "files": champion_files,
                        "profile": champion["samples"][0]["hotspots"],
                        "feedback": feedback[-6:],
                        "strategy": row["tested_strategy"],
                        "mode": role,
                        "instruction": (
                            "Refine the incumbent heuristic."
                            if role == "local"
                            else "Try a different algorithm or memory layout."
                        ),
                    }
                    answer = source.author(
                        args.chat_url, args.model, args.timeout, context
                    )
                    files = source.edit(champion_files, answer)
                    row.update(
                        reason=answer["reason"][:500], strategy=answer["strategy"][:500]
                    )
                else:
                    value = mutation(args.backend, role, parent, tried)
                    if value is None:
                        break
                    tried.add(value)
                    files = kernels.emit(args.backend, value)
                    row.update(
                        value=value,
                        reason="Generate reduction code around the incumbent"
                        if role == "local"
                        else "Explore a distant reduction width",
                    )
                diff = patch(base, files)
                if not diff or any(
                    diff == (out / t["patch"]).read_text()
                    for t in report["trials"]
                    if "patch" in t
                ):
                    raise ValueError("duplicate program")
                path = out / (tag + ".patch")
                path.write_text(diff)
                row["patch"] = path.name
                with tempfile.TemporaryDirectory(dir=work) as scratch:
                    tree = Path(scratch) / "candidate"
                    materialize(files, tree)
                    result = assess(measure, tree, "search")
                row["result"] = result
                row["eligible"] = beats(champion, result, args.min_gain)
                if row["eligible"] and (
                    winner is None or result["latency_us"] < winner[0]["latency_us"]
                ):
                    winner = (result, files, row)
            except FAILURES as exc:
                row.update(error=explain(exc), eligible=False)
            contenders.append(row)
            report["trials"].append(row)
            save(out, report)

        if not contenders:
            break
        # Both strategies see the same parent. Only measured, correct children can
        # supply source or a revised heuristic. Holdout results never feed this loop.
        for row in contenders:
            feedback.append(
                {
                    k: row[k]
                    for k in ("policy", "reason", "error", "eligible")
                    if k in row
                }
            )
            if "result" in row:
                feedback[-1]["latency_us"] = row["result"]["latency_us"]
        if winner:
            champion, champion_files, best = winner
            champion_id = best["id"]
            policy = best["policy"]
            if external:
                heuristic = best["tested_strategy"]
                challenger_hint = best["strategy"]
            else:
                parent = best["value"]
        else:
            if external:
                challenger_hint = next(
                    (r["strategy"] for r in contenders if "strategy" in r),
                    challenger_hint,
                )
            else:
                policy = challenger
        report["lineage"].append(
            {
                "round": rnd,
                "incumbent": champion_id,
                "next_policy": policy,
                "next_strategy": heuristic if external else {"center": parent},
            }
        )
        save(out, report)

    if champion_id == "baseline":
        if report["trials"] and all("error" in t for t in report["trials"]):
            raise ValueError("every candidate failed: " + report["trials"][0]["error"])
        report["reason"] = "no eligible child"
        return
    trial_dir = work / "winner"
    materialize(champion_files, trial_dir)
    control = assess(measure, baseline_dir, "holdout")
    final = assess(measure, trial_dir, "holdout")
    report["holdout"] = {"baseline": control, "candidate": final}
    if not beats(control, final, args.min_gain):
        report["reason"] = "holdout regression or insufficient gain"
        return
    report["nsight_winner"] = profile(trial_dir, "winner")
    (out / "winner.patch").write_text(patch(base, champion_files))
    report["learned"] = {
        "heuristic": heuristic,
        "center": parent,
        "policy": next(t["policy"] for t in report["trials"] if t["id"] == champion_id),
    }
    report.update(decision="verified", winner=champion_id)
    save(out, report)
    if args.deploy:
        reference = assess(measure, baseline_dir, "health")
        report["health_baseline"] = reference

        def health(path):
            result = assess(measure, path, "health")
            report["health"] = result
            if result["latency_us"] > reference["latency_us"] * 1.25:
                raise ValueError("health latency exceeds baseline by more than 25%")

        report["release"] = releases.publish(
            args.deploy, trial_dir, health, baseline_dir
        )
        report["decision"] = "staged"


def main(argv):
    parser = argparse.ArgumentParser(prog="rsi-infra evolve")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--backend", choices=["cpu", "triton", "source"], default="cpu")
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--min-gain", type=float, default=0.02)
    parser.add_argument(
        "--deploy", type=Path, help="opt in to publishing a local staging release"
    )
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--experience", type=Path, help="prior verified report.json")
    parser.add_argument("--nsys", action="store_true")
    parser.add_argument("--repo", type=Path)
    parser.add_argument("--file", action="append")
    parser.add_argument("--harness", type=Path)
    parser.add_argument("--image")
    parser.add_argument("--gpus")
    parser.add_argument("--chat-url")
    parser.add_argument("--model")
    args = parser.parse_args(argv)
    if not 1 <= args.rounds <= 16 or not 0 <= args.min_gain < 1 or args.timeout <= 0:
        parser.error("use 1..16 rounds, positive timeout and min-gain in [0,1)")
    if args.nsys and args.backend != "triton":
        parser.error("--nsys requires --backend triton")
    if args.backend != "source" and any(
        [
            args.repo,
            args.file,
            args.harness,
            args.image,
            args.chat_url,
            args.model,
            args.gpus,
        ]
    ):
        parser.error("external project options require --backend source")
    if args.backend == "source":
        if not all(
            [args.repo, args.file, args.harness, args.image, args.chat_url, args.model]
        ):
            parser.error(
                "source requires --repo --file --harness --image --chat-url --model"
            )
        if not args.harness.is_file():
            parser.error("harness must be a file")
    report = {
        "backend": args.backend,
        "min_gain": args.min_gain,
        "rounds": args.rounds,
        "decision": "keep_baseline",
        "lineage": [],
        "trials": [],
    }
    try:
        args.out.mkdir(parents=True, exist_ok=False)
    except OSError as exc:
        parser.error(str(exc))
    try:
        with tempfile.TemporaryDirectory() as scratch:
            campaign(args, args.out, Path(scratch), report)
    except FAILURES as exc:
        report.update(decision="aborted", error=explain(exc))
        print(report["error"], file=sys.stderr)
        return 1
    finally:
        save(args.out, report)
    print(
        report["decision"],
        report.get("winner", report.get("reason", "")),
        args.out / "report.json",
    )
    return 0


def rollback(argv):
    parser = argparse.ArgumentParser(prog="rsi-infra rollback")
    parser.add_argument("root", type=Path)
    try:
        print("Restored", releases.rollback(parser.parse_args(argv).root))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    return 0

"""Command-line interface."""

import argparse
import hashlib
import json
import subprocess
import sys
from functools import partial
from pathlib import Path

from .agents import chat_choice
from .backends import external, flags
from .coordinator import run


def main():
    if sys.argv[1:2] == ["profile"]:
        from . import gpu

        return gpu.main(sys.argv[2:])

    if sys.argv[1:2] in (["evolve"], ["rollback"]):
        from . import evolve

        return (evolve.main if sys.argv[1] == "evolve" else evolve.rollback)(
            sys.argv[2:]
        )
    parser = argparse.ArgumentParser(
        description="Compare inference configurations on fixed traces.",
        epilog="Other commands: rsi-infra profile --help | rsi-infra evolve --help | rsi-infra rollback --help",
    )
    parser.add_argument("spec", type=Path)
    parser.add_argument("--out", type=Path, default=Path("runs/report.json"))
    parser.add_argument("--history", type=Path)
    parser.add_argument(
        "--runner", type=Path, help="trusted executable for external benchmarks"
    )
    parser.add_argument("--profile-gpus", help="local nvidia-smi indexes, e.g. 0,1")
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument("--chat-url", help="OpenAI-compatible chat completions URL")
    parser.add_argument("--model")
    args = parser.parse_args()
    if args.profile_gpus is not None and not args.runner:
        parser.error("--profile-gpus requires an external runner")
    if bool(args.chat_url) != bool(args.model) or args.timeout <= 0:
        parser.error("provide both --chat-url and --model, and a positive timeout")
    try:
        if args.out.exists():
            raise ValueError("report exists, choose a fresh --out path")
        spec = json.loads(args.spec.read_text(encoding="utf-8"))
        prior = (
            json.loads(args.history.read_text(encoding="utf-8"))
            if args.history
            else None
        )
        runner, runner_id, choose = None, "", None
        if args.runner:
            runner_id = hashlib.sha256(args.runner.read_bytes()).hexdigest()
            runner = partial(external, args.runner.resolve(), args.timeout)
            if args.profile_gpus is not None:
                from .gpu import monitored

                runner = monitored(runner, args.profile_gpus)
                runner_id += ":gpu:" + args.profile_gpus
        if args.model:
            choose = partial(
                chat_choice, args.chat_url, args.model, timeout=args.timeout
            )
        report = run(spec, runner, choose, prior, runner_id)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("x", encoding="utf-8") as stream:
            json.dump(report, stream, indent=2, ensure_ascii=False, allow_nan=False)
            stream.write("\n")
    except (
        KeyError,
        ValueError,
        OSError,
        TypeError,
        IndexError,
        subprocess.SubprocessError,
    ) as err:
        print(f"Experiment stopped: {err}", file=sys.stderr)
        return 1
    print(f"[{report['mode']}] {report['decision']} ({report['reason']})")
    print("Search · good requests/s · worst P99 TTFT · gate")
    for trial in [report["baseline"]] + report["trials"]:
        m = trial["metrics"]
        print(
            f"{m['goodput']:7.2f}  {m['ttft_ms']:7.2f} ms  "
            f"{trial.get('verdict', '-'):20} {trial.get('name', 'baseline')}"
        )
    if "holdout" in report:
        h = report["holdout"]
        print(
            f"Holdout: {h['baseline']['metrics']['goodput']:.2f} → "
            f"{h['challenger']['metrics']['goodput']:.2f} req/s · {h['name']}"
        )
    print("Gateway cache_weight:", report["selected"]["cache_weight"])
    print("Engine flags:", *flags(spec["engine"], report["selected"]))
    print("Evidence:", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())

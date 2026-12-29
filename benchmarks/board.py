"""Derive one reviewable entry from a held-out report, or check the public board."""

import argparse
import json
import math
import re
import statistics
from pathlib import Path

BOARD = Path(__file__).resolve().parents[1] / "site" / "leaderboard.json"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def numeric(value, positive=False):
    require(
        type(value) in (float, int)
        and math.isfinite(value)
        and (value > 0 if positive else value >= 0),
        "invalid measurement",
    )
    return value


def valid_entries(entries):
    require(isinstance(entries, list), "expected an array")
    seen = set()
    for entry in entries:
        require(
            set(entry) == {"track", "name", "environment", "speedup", "evidence"},
            "unexpected fields",
        )
        require(entry["track"] in ("cpu", "triton", "serving"), "unknown track")
        require(numeric(entry["speedup"]) > 1, "no improvement")
        for field in ("name", "environment"):
            value = entry[field]
            require(
                isinstance(value, str)
                and value == value.strip()
                and value.isprintable()
                and 1 <= len(value) <= 160,
                "invalid label",
            )
        require(
            re.fullmatch(
                r"https://github\.com/[\w.-]+/[\w.-]+/(issues|pull)/[1-9]\d*",
                entry["evidence"],
            ),
            "expected a public review URL",
        )
        require(entry["evidence"] not in seen, "duplicate evidence")
        seen.add(entry["evidence"])


def serving(report):
    require(
        report["mode"] == "external" and report["decision"] == "recommend",
        "only recommended external serving trials qualify",
    )
    spec = report["experiment"]
    search = spec["search"]
    seeds = search["holdout_seeds"]
    require(
        len(seeds) == len(set(seeds)) >= 2
        and not set(seeds).intersection(search["train_seeds"]),
        "use at least two disjoint holdout seeds",
    )
    holdout = report["holdout"]
    groups = [holdout]
    if "protocol" in holdout or "reverse" in holdout:
        require(holdout.get("protocol") == "ABBA", "invalid holdout protocol")
        groups.append(holdout["reverse"])
    pairs = [_serving_pair(report, group, seeds) for group in groups]
    return "serving", sum(b for a, b in pairs) / sum(a for a, b in pairs)


def _serving_pair(report, holdout, seeds):
    spec = report["experiment"]
    search = spec["search"]
    values = []
    for label in ("baseline", "challenger"):
        group = holdout[label]
        expected = spec["baseline"] if label == "baseline" else report["selected"]
        require(group["config"] == expected, "wrong configuration")
        rows = group["samples"]
        require([r["seed"] for r in rows] == seeds, "missing samples")
        for row in rows:
            require(
                row["quality_ok"] is True
                and row["failures"] == 0
                and row["requests"] == spec["replay"]["requests"] > 0,
                "quality or workload failure",
            )
            if label == "challenger":
                for key in ("ttft_ms", "tpot_ms"):
                    require(
                        numeric(row[key]) <= numeric(spec["slo"][key], True),
                        "SLO failure",
                    )
        values.append(statistics.mean(numeric(r["goodput"], True) for r in rows))
    require(
        values[1] > values[0] and values[1] >= values[0] * (1 + numeric(search["min_gain"])),
        "gain below threshold",
    )
    return values


def kernel(report):
    track = report["backend"]
    require(
        track in ("cpu", "triton") and report["decision"] in ("verified", "staged"),
        "expected a verified built-in kernel",
    )
    data = []
    for name in ("baseline", "candidate"):
        rows = report["holdout"][name]["samples"]
        require(len(rows) == 2, "expected two holdout measurements")
        times = []
        for row in rows:
            require(
                row["quality_ok"] is True
                and row["width"] == 3073
                and len(row["samples_us"]) == 7,
                "wrong kernel protocol",
            )
            times.append(statistics.median(numeric(t, True) for t in row["samples_us"]))
        data.append(times)
    gain = numeric(report["min_gain"])
    require(
        gain == 0.02 and report["rounds"] == 2, "v1 requires 2 rounds and min_gain=0.02"
    )
    for baseline, trial in zip(*data):
        require(trial < baseline and trial <= baseline * (1 - gain), "holdout failed")
    return track, statistics.median(data[0]) / statistics.median(data[1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--name")
    parser.add_argument("--environment")
    parser.add_argument("--evidence")
    args = parser.parse_args()
    try:
        entries = json.loads(BOARD.read_text())
        valid_entries(entries)
        if args.report:
            report = json.loads(args.report.read_text())
            track, speedup = kernel(report) if "backend" in report else serving(report)
            entry = {
                "name": args.name,
                "environment": args.environment,
                "speedup": speedup,
                "track": track,
                "evidence": args.evidence,
            }
            valid_entries(entries + [entry])
            print(json.dumps(entry, indent=2, ensure_ascii=False))
        else:
            print("Validated", len(entries), "published entries")
    except (KeyError, OSError, ValueError, TypeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()

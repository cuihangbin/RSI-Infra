"""Rebuild the two CPU replays for Inference Notes 02 from the repository root."""

import json
from pathlib import Path

from rsi_infra.coordinator import run

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "site/coordination.json"


def snapshot():
    spec = json.loads((ROOT / "examples/dual-tp4.json").read_text(encoding="utf-8"))
    first = run(spec)
    repeat = run(spec, previous=first)

    def metrics(row):
        return {
            k: round(row["metrics"][k], 3)
            for k in ("goodput", "ttft_ms", "tpot_ms", "hit_rate")
        }

    def order(report):
        return [row["name"] for row in report["trials"]]

    trials = {
        row["name"]: dict(metrics(row), verdict=row["verdict"])
        for row in first["trials"]
    }
    # Share measurements between the two orders only for identical replays.
    if (
        trials
        != {
            row["name"]: dict(metrics(row), verdict=row["verdict"])
            for row in repeat["trials"]
        }
        or first["holdout"] != repeat["holdout"]
    ):
        raise ValueError(
            "This note requires identical trial results and holdout decisions"
        )
    return {
        "mode": first["mode"],
        "spec": spec,
        "baseline": metrics(first["baseline"]),
        "trials": trials,
        "first": order(first),
        "repeat": order(repeat),
        "winner": first["holdout"]["name"],
        "holdout": {
            key: metrics(first["holdout"][key]) for key in ("baseline", "challenger")
        },
        "decisions": [first["decision"], repeat["decision"]],
    }


if __name__ == "__main__":
    OUTPUT.write_text(json.dumps(snapshot(), indent=2) + "\n", encoding="utf-8")

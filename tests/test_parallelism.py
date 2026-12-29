import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from benchmarks import board
from rsi_infra.parallelism import candidates, name, search

ROOT = Path(__file__).resolve().parents[1]


def sample(task, rate):
    return dict(requests=task["requests"], failures=0, quality_ok=True,
                goodput=rate, ttft_ms=30, tpot_ms=10, hit_rate=0, error_tokens=0)


class ParallelismTests(unittest.TestCase):
    def setUp(self):
        self.spec = json.loads((ROOT / "examples/moe-8gpu.json").read_text())
        self.p = self.spec["parallelism"]

    def test_dry_run_filters_shapes_and_estimates_ring_bytes(self):
        report = search(self.spec)
        self.assertEqual(report["decision"], "unmeasured")
        self.assertNotIn("selected", report)
        rows = {name(i["topology"]): i for i in report["estimates"]}
        self.assertEqual(len(rows), 13)
        for row in rows.values():
            t = row["topology"]
            self.assertEqual(t["tp"] * t["dp"] * t["replicas"], 8)
        base = rows["1xTP8-DP1-EP8"]
        self.assertEqual(base["kv_replication"], 4)
        self.assertEqual(base["kv_gib_per_gpu"], 24)
        self.assertEqual(base["attention_tx_mib_per_gpu"], 3360)
        self.assertEqual(rows["2xTP4-DP1-EP4"]["attention_tx_mib_per_gpu"], 1440)
        self.assertEqual(rows["1xTP1-DP8-EP8"]["attention_tx_mib_per_gpu"], 0)
        self.assertIn("device_memory", rows["8xTP1-DP1-EP1"]["rejected_by"])
        self.assertNotIn("8xTP1-DP1-EP1", report["trial_order"])

    def test_partition_guards(self):
        p = dict(self.p, heads=30, kv_heads=3, experts=15)
        row = next(x for x in candidates(p) if x["topology"]["tp"] == 8)
        self.assertEqual(row["rejected_by"],
                         ["head_partition", "kv_partition", "uneven_expert_placement"])
        self.p["device_gib"] = 1
        with self.assertRaisesRegex(ValueError, "baseline"):
            search(self.spec)
        for key in ("bus_gbps", "kv_bytes", "gpus"):
            with self.assertRaises(ValueError):
                candidates(dict(self.p, **{key: 0}))

    def test_topology_and_slo_gates(self):
        self.p["allow"] = [self.p["baseline"], "1xTP4-DP2-EP8", "2xTP4-DP1-EP4"]
        seen = []

        def runner(task):
            seen.append((task["tp"], task["dp"], task["ep"], task["replicas"]))
            self.assertIn("--enable-expert-parallel", task["argv"])
            self.assertIn("--data-parallel-size", task["argv"])
            if task["dp"] == 2:
                return dict(sample(task, 400), ttft_ms=2000)
            return sample(task, 10 * task["replicas"])

        report = search(self.spec, runner)
        self.assertEqual(set(seen), {(8, 1, 8, 1), (4, 2, 8, 1), (4, 1, 4, 2)})
        self.assertEqual(report["decision"], "recommend")
        self.assertEqual(name(report["selected"]["topology"]), "2xTP4-DP1-EP4")
        self.assertEqual(report["holdout"]["verdicts"], ["pass", "pass"])
        with self.assertRaises(ValueError):
            board.serving(report)

    def test_plain_tp_and_no_goodput(self):
        self.p["allow"] = [self.p["baseline"], "1xTP8-DP1-EP1"]

        def runner(task):
            self.assertEqual("--enable-expert-parallel" in task["argv"], task["ep"] > 1)
            return sample(task, 0)

        self.assertEqual(search(self.spec, runner)["decision"], "keep_baseline")

    def test_cli_runner_with_gpu_telemetry(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            self.p["allow"] = [self.p["baseline"], "2xTP4-DP1-EP4"]
            spec = root / "spec.json"
            spec.write_text(json.dumps(self.spec))
            smi = root / "nvidia-smi"
            smi.write_text("#!/bin/sh\necho '0, 72, 250, 500'\n")
            smi.chmod(0o755)
            runner = root / "runner"
            runner.write_text(
                "#!/usr/bin/env python3\nimport json,sys\nt=json.load(sys.stdin)\n"
                f"row={sample({'requests': 64}, 10)!r}\n"
                "row['goodput'] *= t['replicas']\nprint(json.dumps(row))\n"
            )
            runner.chmod(0o755)
            result = root / "result.json"
            subprocess.run(
                [sys.executable, "-m", "rsi_infra", "plan", str(spec),
                 "--runner", str(runner), "--profile-gpus", "0", "--out", str(result)],
                env=dict(os.environ, PATH=d + os.pathsep + os.environ["PATH"]),
                check=True, cwd=ROOT, capture_output=True,
            )
            report = json.loads(result.read_text())
            self.assertEqual(report["decision"], "recommend")
            gpu = report["holdout"]["reverse"]["challenger"]["samples"][0]["local_gpu"]
            self.assertEqual(gpu["devices"]["0"]["mean_busy_pct"], 72)

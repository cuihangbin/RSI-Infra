import csv
import unittest
from pathlib import Path
from unittest.mock import patch

from rsi_infra.gpu import diagnose, monitored, ncu_metrics, snapshot


class GPUAgentTests(unittest.TestCase):
    def setUp(self):
        path = Path(__file__).parents[1] / "examples/gpu-window.csv"
        with path.open() as rows:
            self.rows = list(csv.DictReader(rows))

    def test_normalized_dcgm_and_mfu(self):
        result = diagnose(self.rows, 1e14, 2, 250)
        self.assertEqual(result["devices"]["0"]["peak_used_mib"], 21000)
        self.assertEqual(result["busy_spread_pp"], 36)
        self.assertEqual(result["mfu_pct"], 10)
        self.assertIn("collectives", result["investigate"][0])
        self.assertNotIn("mfu_pct", diagnose(self.rows))
        with self.assertRaises(ValueError):
            diagnose(self.rows, 1e14)

    def test_invalid_samples(self):
        for field in ("used_mib", "busy_pct", "dram_pct"):
            for value in ("NaN", "-1", "50000"):
                with self.assertRaises(ValueError):
                    diagnose([dict(self.rows[0], **{field: value})])
        with self.assertRaises(ValueError):
            diagnose([])

    def test_smi_does_not_change_score(self):
        with patch("rsi_infra.gpu.subprocess.run") as smi:
            smi.return_value.stdout = "2, 80, 1000, 1024\n"
            run = monitored(lambda task: {"goodput": 17}, "2")
            row = run({})
            self.assertEqual(row["goodput"], 17)
            self.assertEqual(row["local_gpu"]["devices"]["2"]["mean_busy_pct"], 80)
            self.assertIn("--id=2", smi.call_args.args[0])
            with self.assertRaisesRegex(ValueError, "missing"):
                snapshot(["2", "3"])
        for ids in ("", "2,2", "--bad"):
            with self.assertRaises(ValueError):
                monitored(None, ids)

    def test_ncu(self):
        csv_text = ('preamble\n"Kernel Name","Metric Name","Metric Unit","Metric Value"\n'
                    '"gemm<a,b>","Compute (SM) Throughput","%","81.4"\n')
        self.assertEqual(ncu_metrics(csv_text)[0]["value"], 81.4)
        with self.assertRaises(ValueError):
            ncu_metrics("bad export")

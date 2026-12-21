import unittest

from benchmarks import board


class RankingRules(unittest.TestCase):
    def test_public_board(self):
        board.valid_entries(board.json.loads(board.BOARD.read_text()))

    def test_bad_evidence(self):
        row = {
            "track": "cpu",
            "name": "lab",
            "environment": "group",
            "speedup": 2,
            "evidence": "https://github.com/example/test/issues/1",
        }
        with self.assertRaises(ValueError):
            board.valid_entries([row, row])
        with self.assertRaises(ValueError):
            board.valid_entries([{**row, "evidence": "file:///tmp/report"}])

    def test_kernel_recomputes_medians_and_rejects_failure(self):
        def samples(t):
            return {
                "samples": [
                    {"samples_us": [t] * 7, "quality_ok": True, "width": 3073}
                    for _ in range(2)
                ]
            }

        report = {
            "backend": "cpu",
            "decision": "verified",
            "rounds": 2,
            "min_gain": 0.02,
            "holdout": {"baseline": samples(12), "candidate": samples(6)},
        }
        self.assertEqual(board.kernel(report), ("cpu", 2))
        report["holdout"]["candidate"]["samples"][0]["quality_ok"] = False
        with self.assertRaises(ValueError):
            board.kernel(report)

    def test_external_only_and_slo(self):
        def samples(rps):
            return {
                "config": {},
                "samples": [
                    {
                        "requests": 100,
                        "quality_ok": True,
                        "failures": 0,
                        "ttft_ms": 10,
                        "tpot_ms": 2,
                        "goodput": rps,
                        "seed": s,
                    }
                    for s in [1, 2]
                ],
            }

        report = {
            "mode": "external",
            "decision": "recommend",
            "selected": {},
            "experiment": {
                "baseline": {},
                "search": {
                    "holdout_seeds": [1, 2],
                    "train_seeds": [3, 4],
                    "min_gain": 0.02,
                },
                "slo": {"ttft_ms": 15, "tpot_ms": 5},
                "replay": {"requests": 100},
            },
            "holdout": {"baseline": samples(1), "challenger": samples(2)},
        }
        self.assertEqual(board.serving(report), ("serving", 2))
        with self.assertRaises(ValueError):
            board.serving({**report, "mode": "simulation"})
        report["holdout"]["challenger"]["samples"][1]["ttft_ms"] = 20
        with self.assertRaises(ValueError):
            board.serving(report)

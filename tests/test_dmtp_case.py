import csv
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class DmtpCase(unittest.TestCase):
    def test_chart_and_readmes_match_download(self):
        with (ROOT / "site/dmtp-h20.csv").open(encoding="utf-8", newline="") as f:
            reader = csv.reader(f)
            next(reader)
            rows = [
                [
                    int(c),
                    int(n),
                    method,
                    float(rate),
                    float(acc),
                    float(al) if al else None,
                ]
                for c, n, method, rate, acc, al in reader
            ]
        page = (ROOT / "site/dmtp.html").read_text(encoding="utf-8")
        chart = page.split("const data = [", 1)[1].split("];", 1)[0]
        self.assertEqual(json.loads("[" + chart.rstrip().rstrip(",") + "]"), rows)
        self.assertEqual(len(rows), 12)
        for c in (1, 8, 32):
            group = [row for row in rows if row[0] == c]
            self.assertEqual(
                [row[2] for row in group],
                ["target_only", "dflash2", "dmtp", "dmtp_zero_residual"],
            )
            target, flash, dmtp, _ = [row[3] for row in group]
            delta = f"{dmtp / flash - 1:+.1%}".replace("-", "−")
            line = (
                f"| {c} | {target:.2f} | {flash:.2f} | {dmtp:.2f} | "
                f"{dmtp / target:.2f}× | {delta} |"
            )
            for name in ("README.md", "README.zh-CN.md"):
                self.assertIn(line, (ROOT / name).read_text(encoding="utf-8"))

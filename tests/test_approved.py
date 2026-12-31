import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from rsi_infra import approved
from scripts import approve_gpu


JOB = dict(pr=2, comment=97, base="a" * 40, head="b" * 40, action="benchmark")
ROOT = Path(__file__).resolve().parents[1]


class Approval(unittest.TestCase):
    def launch(self, answer, stale=False, tty=True, body="/benchmark run"):
        pr = dict(state="open", base={"sha": JOB["base"]}, user={"id": 1},
                  head={"repo": {"id": 4}, "sha": JOB["head"]}, issue_url="url")
        comment = dict(issue_url="url", body=body, user={"id": 1, "type": "User"},
                       created_at="now", updated_at="now")
        calls = [{"login": "cuihangbin"}, comment, pr] * 2
        if stale:
            calls[-1] = dict(pr, head={"sha": "c" * 40, "repo": {"id": 4}})
        with patch.dict("os.environ", RSI_GPU_HOST="lab"), \
                patch.object(approve_gpu, "api", side_effect=calls), \
                patch("sys.stdin.isatty", return_value=tty), \
                patch("builtins.input", return_value=answer):
            approve_gpu.main(["2", "97", JOB["base"], JOB["head"], "benchmark"])

    @patch("subprocess.run")
    def test_denials_never_connect(self, ssh):
        for args in [("yes",), ("approve benchmark 97 bbbbbbbbbbbb", True), ("", False, False)]:
            with self.assertRaises(SystemExit):
                self.launch(*args)
        ssh.assert_not_called()

    @patch("subprocess.run")
    def test_one_explicit_confirmation(self, ssh):
        self.launch("approve benchmark 97 bbbbbbbbbbbb")
        ssh.assert_called_once()
        self.assertEqual(json.loads(ssh.call_args.kwargs["input"]), JOB)
        self.assertEqual(ssh.call_args.args[0][-1], approve_gpu.REMOTE)

    @patch("subprocess.run")
    def test_only_surrounding_whitespace_is_ignored(self, ssh):
        answer = "approve benchmark 97 bbbbbbbbbbbb"
        with self.assertRaises(SystemExit):
            self.launch(answer, body="/benchmark run\r\n/rsi run")
        ssh.assert_not_called()
        self.launch(answer, body="  /benchmark run\r\n")
        ssh.assert_called_once()

    def test_reject_paths_and_unknown_fields(self):
        for bad in [dict(pr=-1), dict(comment=True), dict(head="../"), dict(action="shell"),
                    dict(host="foo")]:
            with self.assertRaises(ValueError):
                approved.validate_job(dict(JOB, **bad))


class Worker(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.plan = self.root / "plans" / "2" / JOB["base"] / JOB["head"]
        self.plan.mkdir(parents=True)
        self.out = self.root / "runs" / "97"
        (self.plan / "spec.json").write_bytes((ROOT / "examples/vllm-pool.json").read_bytes())
        (self.plan / "gpus").write_text("0")

    def run_job(self, action, quality=True):
        calls = []

        def runner(path, timeout, task):
            revision = Path(path).name
            calls.append(revision)
            self.assertNotIn("revision", task["config"])
            score = 10 if revision == "base" else 11 + task["config"]["cache_weight"]
            return dict(goodput=score, quality_ok=quality or revision == "base", failures=0,
                        requests=task["requests"], ttft_ms=100, tpot_ms=10, hit_rate=0.5,
                        error_tokens=0)

        sample = dict(gpu="0", busy_pct="99", used_mib="97", total_mib="100")
        with patch.object(approved.backends, "external", side_effect=runner), \
                patch.object(approved.gpu, "snapshot", return_value=[sample]):
            approved.execute(self.root, dict(JOB, action=action))
        self.assertEqual(calls[-8:], ["base", "head", "head", "base"] * 2)
        return json.loads((self.out / "report.json").read_text())

    def test_benchmark_and_replay(self):
        data = self.run_job("benchmark")
        self.assertEqual(data["comparison"]["decision"], "recommend")
        self.assertIn("+10.00%", (self.out / "report.md").read_text())
        with self.assertRaises(FileExistsError):
            approved.execute(self.root, dict(JOB, action="profile"))

    def test_invalid_quality_is_never_recommended(self):
        data = self.run_job("benchmark", False)
        self.assertEqual(data["comparison"]["reason"], "quality_or_errors")

    def test_tuning_then_revision_comparison(self):
        data = self.run_job("rsi")
        self.assertEqual(data["search"]["selected"]["cache_weight"], 1)
        self.assertIn("+20.00%", (self.out / "report.md").read_text())

    @patch("subprocess.run")
    def test_profile(self, process):
        process.return_value.stdout = ("Kernel Name,Metric Name,Metric Unit,Metric Value\n"
                                       "gemm,Throughput,%,61\n")
        with patch.object(approved.profiling, "nsight", return_value=[dict(name="gemm", total_us=3)]):
            approved.execute(self.root, dict(JOB, action="profile"))
        self.assertIn("61.00%", (self.out / "report.md").read_text())

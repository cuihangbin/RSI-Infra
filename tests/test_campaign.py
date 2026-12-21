import copy
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from examples.pool_runner import benchmark, stream
from rsi_infra.agents import chat_choice, plans, propose
from rsi_infra.backends import flags
from rsi_infra.cache import PrefixIndex
from rsi_infra.coordinator import run
from rsi_infra.replay import replay

ROOT = Path(__file__).resolve().parents[1]


def read(name):
    return json.loads((ROOT / "examples" / name).read_text())


def fixture(task):
    speed = 120 if task["config"]["cache_weight"] else 100
    return {
        "goodput": speed,
        "ttft_ms": 80,
        "tpot_ms": 2,
        "quality_ok": True,
        "hit_rate": 0.5,
        "error_tokens": 0,
        "failures": 0,
        "requests": task["requests"],
    }


class CacheTests(unittest.TestCase):
    def test_shared_references_and_eviction(self):
        cache = PrefixIndex(3, 1)
        a = cache.acquire([1, 2])
        b = cache.acquire([1, 3])
        self.assertEqual(a[0].refs, 2)
        self.assertEqual(cache.acquire([4]), [])
        cache.release(a)
        cache.release(cache.acquire([4]))
        self.assertEqual(cache.match([1, 2]), 1)
        self.assertEqual(cache.match([1, 3]), 2)
        cache.release(b)
        self.assertEqual(len(cache.lru), 3)

    def test_full_blocks_and_replica_isolation(self):
        a, b = PrefixIndex(3, 2), PrefixIndex(3, 2)
        a.acquire([1, 2, 3])
        self.assertEqual(b.match([1, 2, 3]), 0)
        self.assertEqual(a.match([1, 2, 3]), 2)
        self.assertEqual(a.match([1, 4, 3]), 0)

    def test_wrong_prediction_does_not_grant_hits(self):
        spec = read("dual-tp4.json")
        spec["replay"].update(replicas=1, blocks=1, families=1)
        result = replay(spec["replay"], spec["baseline"], spec["slo"], 1)
        self.assertGreater(result["error_tokens"], 0)
        self.assertLess(result["hit_rate"], 0.1)


class CampaignTests(unittest.TestCase):
    def setUp(self):
        self.spec = read("vllm-pool.json")

    def test_demo_and_holdout(self):
        spec = read("dual-tp4.json")
        result = run(spec)
        self.assertEqual(result["decision"], "recommend")
        self.assertEqual(len(result["trials"]), 14)
        self.assertTrue(all(t["verdict"] != "pass" for t in result["trials"][:5]))
        self.assertIn("interaction_rps", result["trials"][5])
        self.assertEqual(
            [r["seed"] for r in result["holdout"]["baseline"]["samples"]], [19, 23]
        )

    def test_quality_errors_and_latency(self):
        for key, bad in [
            ("quality_ok", False),
            ("failures", 1),
            ("ttft_ms", 1001),
            ("tpot_ms", 100),
        ]:

            def runner(task, key=key, bad=bad):
                row = fixture(task)
                if task["config"]["cache_weight"] and task["seed"] == 42:
                    row[key] = bad
                return row

            result = run(self.spec, runner)
            self.assertEqual(result["decision"], "keep_baseline")
            self.assertNotIn("holdout", result)

    def test_failed_holdout_preserves_baseline(self):
        def runner(task):
            row = fixture(task)
            if task["seed"] in (19, 23):
                row["goodput"] = 90
            return row

        result = run(self.spec, runner)
        self.assertEqual(result["reason"], "insufficient_gain")
        self.assertEqual(result["selected"], self.spec["baseline"])

    def test_bad_metrics_stop_experiment(self):
        for key, value in [
            ("goodput", float("nan")),
            ("requests", 1),
            ("quality_ok", 1),
            ("failures", -1),
            ("hit_rate", 1.2),
        ]:
            with self.assertRaises(ValueError):
                run(
                    self.spec,
                    lambda task, key=key, value=value: dict(
                        fixture(task), **{key: value}
                    ),
                )

    def test_holdout_leak(self):
        self.spec["search"]["holdout_seeds"] = [11]
        with self.assertRaises(ValueError):
            run(self.spec, fixture)

    def test_history_cannot_cross_workloads(self):
        report = run(self.spec, fixture)
        self.assertEqual(
            run(self.spec, fixture, previous=report)["decision"], "recommend"
        )
        self.spec["workload_id"] = "other"
        with self.assertRaises(ValueError):
            run(self.spec, fixture, previous=report)

    def test_no_competing_writes(self):
        spec = read("dual-tp4.json")
        board = {
            "base": spec["baseline"],
            "space": spec["space"],
            "metrics": fixture({"config": spec["baseline"], "requests": 2}),
        }
        proposals = propose(board)
        for group in plans(proposals, 4, {}):
            self.assertEqual(len(group), len({p.key for p in group}))
        first = next(plans(proposals, 2, {proposals[-1].label: 10}))
        self.assertEqual(first[0].agent, "kernel")

    def test_agent_protocol(self):
        def reply(idx):
            return io.BytesIO(
                json.dumps(
                    {
                        "choices": [
                            {
                                "message": {
                                    "content": json.dumps(
                                        {"index": idx, "reason": "shorter queue"}
                                    )
                                }
                            }
                        ]
                    }
                ).encode()
            )

        with patch("urllib.request.urlopen", side_effect=[reply(0), reply(-1)]):
            result = run(
                self.spec,
                fixture,
                lambda ctx: chat_choice("http://localhost", "test", ctx, 1),
            )
            self.assertEqual(result["proposals"][0]["reason"], "shorter queue")
            with self.assertRaises(ValueError):
                chat_choice("http://localhost", "test", {"options": [1]}, 1)

    def test_engine_argv(self):
        config = self.spec["baseline"]
        self.assertIn("--chunked-prefill-size", flags("sglang", config))
        self.assertIn("--max-num-batched-tokens", flags("vllm", config))
        self.assertEqual(flags("vllm", config)[-1], "FLASHINFER")

    def test_external_cli_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "report.json"
            binary = Path(directory) / "runner"
            binary.write_text(
                "#!/usr/bin/env python3\nimport json,sys\nt=json.load(sys.stdin)\nprint(json.dumps("
                + repr(fixture({"config": self.spec["baseline"], "requests": 2}))
                + "))"
            )
            binary.chmod(0o755)
            command = [
                sys.executable,
                "-m",
                "rsi_infra",
                "examples/vllm-pool.json",
                "--runner",
                str(binary),
                "--out",
                str(target),
            ]
            subprocess.run(command, check=True, capture_output=True, cwd=ROOT)
            self.assertEqual(
                json.loads(target.read_text())["decision"], "keep_baseline"
            )
            self.assertNotEqual(
                subprocess.run(
                    command, check=False, capture_output=True, cwd=ROOT
                ).returncode,
                0,
            )


class PoolTests(unittest.TestCase):
    def test_stream_and_exact_match(self):
        payload = (
            b'data: {"choices":[{"text":"a"}]}\n'
            b'data: {"choices":[{"text":"b"}]}\n'
            b'data: {"usage":{"completion_tokens":2,"prompt_tokens":2,"prompt_tokens_details":{"cached_tokens":1}}}\n'
            b"data: [DONE]\n"
        )
        item = {"tokens": [1, 2], "max_tokens": 2, "expected": "ab"}
        with patch("urllib.request.urlopen", return_value=io.BytesIO(payload)):
            r = stream("http://localhost", "test", item, 0, 10)
            self.assertEqual(r["hit"], 1)
            self.assertTrue(r["quality"])
        with (
            patch("urllib.request.urlopen", return_value=io.BytesIO(payload[:-14])),
            self.assertRaises(ValueError),
        ):
            stream("http://localhost", "test", item, 0, 10)

    def test_pool_selection(self):
        manifest = read("pool.json")
        spec = read("vllm-pool.json")
        task = dict(spec, config=spec["baseline"], replicas=2, requests=2, seed=11)
        with patch(
            "examples.pool_runner.stream",
            return_value={"ttft": 5, "tpot": 1, "hit": 0, "quality": True},
        ):
            self.assertTrue(benchmark(task, manifest)["quality_ok"])
        bad = copy.deepcopy(task)
        bad["config"]["attention"] = "other"
        with self.assertRaises(ValueError):
            benchmark(bad, manifest)

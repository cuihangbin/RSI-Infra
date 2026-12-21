import io
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from rsi_infra import evolve, kernels, probe, profiling, releases, source

ROOT = Path(__file__).resolve().parents[1]


class Lab(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root / "results"
        self.stage = self.root / "stage"

    def test_snapshot_and_scoped_edit(self):
        tree = self.root / "copy"
        source.snapshot(ROOT, tree)
        self.assertFalse((tree / ".git").exists())
        with self.assertRaises(ValueError):
            source.read_targets(tree, ["../x.py"])
        files = {"a.py": "def f(x):\n    return x+1\n"}
        for path, old in [("b.py", "x+1"), ("a.py", "x"), ("a.py", "y+1")]:
            with self.assertRaises(ValueError):
                source.edit(files, {"path": path, "before": old, "after": "0"})
        with self.assertRaises(SyntaxError):
            source.edit(files, {"path": "a.py", "before": "x+1", "after": "("})
        result = source.edit(files, {"path": "a.py", "before": "x+1", "after": "1+x"})
        self.assertIn("1+x", result["a.py"])
        self.assertIn("x+1", files["a.py"])

    def test_cuda_generation_and_bounds(self):
        for warps in (1, 2, 4, 8):
            script = kernels.emit("triton", warps)["op.py"]
            compile(script, "op.py", "exec")
            self.assertIn(f"num_warps={warps}", script)
            self.assertIn("mask=mask", script)
        for value in (True, -1, 0, "4", 1.5, 256):
            with self.assertRaises(ValueError):
                kernels.emit("cpu", value)
            with self.assertRaises(ValueError):
                kernels.emit("triton", value)
        with self.assertRaises(ValueError):
            probe.compare([float("nan")], [0.0])

    def test_nsight_parser(self):
        data = 'progress\n"Time (%)","Total Time (ns)","Name"\n30,2000,"foo,bar"\n70,4000,rms\n'
        profile = profiling.parse_nsys(data)
        self.assertEqual(profile[0], {"name": "rms", "total_us": 4})
        self.assertEqual(profile[1]["name"], "foo,bar")
        with self.assertRaises(ValueError):
            profiling.parse_nsys("empty")
        with patch(
            "subprocess.run",
            return_value=subprocess.CompletedProcess([], 0, stdout=data),
        ) as run:
            self.assertEqual(
                profiling.nsight(["python"], self.root, self.out, 3), profile
            )
            self.assertEqual(
                [c.args[0][1] for c in run.call_args_list], ["profile", "stats"]
            )

    def test_release_transaction(self):
        binary = self.root / "artifact"
        binary.mkdir()
        (binary / "version").write_text("one")
        first = releases.publish(self.stage, binary, lambda path: None)
        (binary / "version").write_text("two")

        def unhealthy(path):
            self.assertEqual((path / "version").read_text(), "two")
            raise RuntimeError("health failed")

        with self.assertRaises(RuntimeError):
            releases.publish(self.stage, binary, unhealthy)
        self.assertEqual(releases.target(self.stage, "current"), first)
        releases.publish(self.stage, binary, lambda path: None)
        self.assertEqual(releases.rollback(self.stage), first)
        self.assertEqual((self.stage / "current/version").read_text(), "one")

    def test_bad_first_release(self):
        folder = self.root / "bad"
        folder.mkdir()
        with self.assertRaises(ValueError):
            releases.publish(
                self.stage, folder, lambda _: evolve.validate({"latency_us": -1})
            )
        self.assertIsNone(releases.target(self.stage, "current"))

    def test_native_build_retest_publish_rollback(self):
        rc = evolve.main(
            ["--out", str(self.out), "--rounds", "1", "--deploy", str(self.stage)]
        )
        self.assertEqual(rc, 0)
        report = json.loads((self.out / "report.json").read_text())
        self.assertEqual(report["decision"], "staged")
        self.assertTrue((self.stage / "current/norm.so").is_file())
        self.assertTrue(report["baseline"]["samples"][0]["hotspots"])
        self.assertEqual(report["holdout"]["candidate"]["samples"][0]["width"], 3073)
        self.assertEqual(evolve.rollback([str(self.stage)]), 0)
        baseline = (self.stage / "current").resolve()
        self.assertFalse((baseline / "norm.so").exists())
        subprocess.run(
            ["git", "apply", "--check", str(self.out / "winner.patch")],
            check=True,
            cwd=baseline,
        )

    def test_chat_transport(self):
        change = {
            "path": "a.py",
            "before": "x",
            "after": "y",
            "reason": "simplify",
            "strategy": "fold",
        }
        response = {"choices": [{"message": {"content": json.dumps(change)}}]}
        with patch(
            "urllib.request.urlopen",
            return_value=io.BytesIO(json.dumps(response).encode()),
        ):
            self.assertEqual(
                source.author("http://localhost/unused", "test", 3, {}), change
            )

    def test_container_limits(self):
        result = subprocess.CompletedProcess([], 0, stdout='{"quality_ok":true}')
        with patch("subprocess.run", return_value=result) as run:
            source.container(
                "test", self.root / "probe.py", self.root, "search", 5, None, 20
            )
            args = run.call_args.args[0]
            self.assertIn("--network=none", args)
            self.assertIn("--read-only", args)
            self.assertNotIn("--gpus", args)
            self.assertFalse(any("RSI_API_KEY" in v for v in args))

    def test_strategy_feedback_and_holdout_rejection(self):
        contexts = []

        def propose(endpoint, model, timeout, context):
            contexts.append(context)
            i = len(contexts)
            return {
                "path": "rsi_infra/cache.py",
                "before": "class PrefixIndex:",
                "after": f"# rev{i}\nclass PrefixIndex:",
                "reason": "test",
                "strategy": f"idea{i}",
            }

        def measure(image, harness, tree, phase, seed, gpu, timeout):
            content = (tree / "rsi_infra/cache.py").read_text()
            revision = max(
                (i for i in range(1, 5) if f"# rev{i}" in content), default=0
            )
            latency = 100 + revision * (10 if phase == "holdout" else -10)
            return {
                "quality_ok": True,
                "latency_us": latency,
                "hotspots": [{"name": "match"}],
            }

        with (
            patch.object(source, "author", side_effect=propose),
            patch.object(source, "container", side_effect=measure),
        ):
            rc = evolve.main(
                [
                    "--backend",
                    "source",
                    "--chat-url",
                    "http://localhost",
                    "--model",
                    "test",
                    "--repo",
                    str(ROOT),
                    "--image",
                    "fixture",
                    "--file",
                    "rsi_infra/cache.py",
                    "--out",
                    str(self.out),
                    "--deploy",
                    str(self.stage),
                    "--harness",
                    str(Path(__file__)),
                ]
            )
        self.assertEqual(rc, 0)
        report = json.loads((self.out / "report.json").read_text())
        self.assertEqual(report["decision"], "keep_baseline")
        self.assertFalse(self.stage.exists())
        self.assertEqual(contexts[3]["strategy"], "idea2")
        self.assertIn("# rev2", contexts[2]["files"]["rsi_infra/cache.py"])
        self.assertEqual(len(contexts[2]["feedback"]), 2)
        self.assertNotIn("holdout", json.dumps(contexts))


@unittest.skipUnless(os.getenv("RSI_DOCKER_TEST") == "1", "opt-in Docker test")
class DockerLab(unittest.TestCase):
    def test_prefix_probe(self):
        with tempfile.TemporaryDirectory() as tmp:
            tree = Path(tmp) / "tree"
            source.snapshot(ROOT, tree)
            files = source.read_targets(tree, ["rsi_infra/cache.py"])
            changed = source.edit(
                files,
                {
                    "path": "rsi_infra/cache.py",
                    "before": "hits += self.size",
                    "after": "hits = hits + self.size",
                },
            )
            (tree / "rsi_infra/cache.py").write_text(changed["rsi_infra/cache.py"])
            row = source.container(
                "python:3.12-slim",
                ROOT / "examples/prefix_probe.py",
                tree,
                "search",
                11,
                None,
                120,
            )
            self.assertTrue(evolve.validate(row)["hotspots"])
            (tree / "rsi_infra/cache.py").write_text(
                files["rsi_infra/cache.py"].replace("hits += self.size", "hits += 1")
            )
            with self.assertRaises(subprocess.CalledProcessError):
                source.container(
                    "python:3.12-slim",
                    ROOT / "examples/prefix_probe.py",
                    tree,
                    "health",
                    11,
                    None,
                    120,
                )

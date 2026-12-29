import io
import json
import unittest
from pathlib import Path
from unittest.mock import patch

from benchmarks import board
from examples.pool_runner import benchmark, stream
from rsi_infra.coordinator import run


def example(name):
    return json.loads((Path(__file__).parents[1] / "examples" / name).read_text())


def sample(task, rate):
    return dict(requests=task["requests"], failures=0, quality_ok=True,
                goodput=rate, ttft_ms=30, tpot_ms=10, hit_rate=0, error_tokens=0)


class VerificationTests(unittest.TestCase):
    def test_coalesced_stream_cannot_win_on_zero_tpot(self):
        for parts in (["abc"], ["a", "bc"]):
            messages = [{"choices": [{"text": part}]} for part in parts]
            messages.append({"usage": {"prompt_tokens": 2, "completion_tokens": 3,
                                       "prompt_tokens_details": {"cached_tokens": 0}}})
            sse = "".join(f"data: {json.dumps(m)}\n" for m in messages)
            payload = io.BytesIO((sse + "data: [DONE]\n").encode())
            with patch("urllib.request.urlopen", return_value=payload):
                with self.assertRaisesRegex(ValueError, "unmeasurable TPOT"):
                    stream("http://localhost", "test",
                           dict(tokens=[1, 2], max_tokens=3, expected="abc"), 0, 5)

    def test_holdout_corpus(self):
        spec = example("vllm-pool.json")
        manifest = example("pool.json")
        task = dict(spec, seed=19, config=spec["baseline"], requests=2,
                    replicas=2, phase="holdout")
        manifest["holdout_prompts"] = manifest["prompts"]
        with self.assertRaisesRegex(ValueError, "overlaps"):
            benchmark(task, manifest)
        manifest["holdout_prompts"] = [
            dict(row, tokens=[8, 8, i]) for i, row in enumerate(manifest["prompts"])
        ]
        with patch("examples.pool_runner.stream",
                   return_value=dict(quality=True, ttft=20, tpot=5, hit=0)) as fn:
            benchmark(task, manifest)
            self.assertEqual({call.args[2]["tokens"][0] for call in fn.call_args_list}, {8})

    def test_second_runner_advantage_is_rejected(self):
        calls = []

        def runner(task):
            weight = task["config"]["cache_weight"]
            if task["phase"] == "search":
                return sample(task, 10 + weight)
            calls.append((task["seed"], weight))
            return sample(task, 11 if len(calls) % 2 == 0 else 10)

        report = run(example("vllm-pool.json"), runner)
        self.assertEqual(calls, [(s, v) for s in (19, 23) for v in (0, 1, 1, 0)])
        self.assertEqual(report["decision"], "keep_baseline")
        self.assertEqual(report["reason"], "order_disagreement")

    def test_board_checks_reverse_samples(self):
        spec = example("vllm-pool.json")
        report = run(spec, lambda t: sample(t, 10 + t["config"]["cache_weight"]))
        self.assertEqual(board.serving(report), ("serving", 1.1))
        report["holdout"]["reverse"]["challenger"]["samples"][0]["quality_ok"] = False
        with self.assertRaisesRegex(ValueError, "quality"):
            board.serving(report)

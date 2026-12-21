"""Each specialist owns a disjoint set of knobs. The coordinator owns composition."""

import json
import os
import urllib.request
from dataclasses import dataclass
from itertools import combinations


@dataclass(frozen=True)
class Proposal:
    agent: str
    key: str
    value: object
    reason: str

    @property
    def label(self):
        return f"{self.agent}/{self.key}={self.value}"


class Gateway:
    name = "gateway"
    key = "cache_weight"

    def diagnose(self, metrics):
        return f"Match rate {metrics['hit_rate']:.1%}. Trade prefix reuse against queue delay."


class Scheduler:
    name = "scheduler"
    key = "chunk_tokens"

    def diagnose(self, metrics):
        return f"P99 TTFT {metrics['ttft_ms']:.2f} ms. Test the prefill token budget."


class Engine:
    name = "engine"
    key = "memory_fraction"

    def diagnose(self, metrics):
        return f"Prefix estimate error {metrics['error_tokens']:.1f} tokens. Test cache capacity."


class Kernel:
    name = "kernel"
    key = "attention"

    def diagnose(self, metrics):
        return f"P99 TPOT {metrics['tpot_ms']:.2f} ms. Compare approved attention backends."


SPECIALISTS = (Gateway(), Scheduler(), Engine(), Kernel())


def chat_choice(endpoint, model, context, timeout):
    """Optional OpenAI-compatible proposal review. The model has no tool access."""
    payload = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are the specified inference specialist. Choose one untested change. "
                    "Return only JSON with index (zero-based integer into options) and "
                    "reason (short prediction including a potential tradeoff)."
                ),
            },
            {"role": "user", "content": json.dumps(context)},
        ],
    }
    headers = {"Content-Type": "application/json"}
    if os.getenv("RSI_API_KEY"):
        headers["Authorization"] = "Bearer " + os.environ["RSI_API_KEY"]
    req = urllib.request.Request(endpoint, json.dumps(payload).encode(), headers)
    with urllib.request.urlopen(req, timeout=timeout) as response:
        body = json.load(response)
    answer = json.loads(body["choices"][0]["message"]["content"])
    idx, reason = answer["index"], answer["reason"]
    if type(idx) is not int or not 0 <= idx < len(context["options"]):
        raise ValueError("agent returned an invalid option index")
    if not isinstance(reason, str) or not reason.strip():
        raise ValueError("agent must provide a hypothesis")
    return idx, reason[:500]


def propose(board, choose=None):
    proposals = []
    for agent in SPECIALISTS:
        key = agent.key
        options = [v for v in board["space"][key] if v != board["base"][key]]
        if not options:
            continue
        reason = agent.diagnose(board["metrics"])
        if choose:
            idx, reason = choose(
                dict(
                    board, role=agent.name, knob=key, options=options, diagnosis=reason
                )
            )
            options = [options[idx]]
        proposals.extend(Proposal(agent.name, key, v, reason) for v in options)
    return proposals


def plans(proposals, max_width, prior):
    """Test single changes before interactions. Learn ordering from verified history."""
    for width in range(1, max_width + 1):
        groups = [
            group
            for group in combinations(proposals, width)
            if len({p.key for p in group}) == width
        ]

        # At the width boundary, all singleton measurements are now available.
        # Prefer measured joint effects over the additive estimate.
        def priority(group):
            estimate = sum(prior.get(p.label, 0.0) for p in group)
            return prior.get(label(group), estimate)

        yield from sorted(groups, key=priority, reverse=True)


def label(group):
    return " + ".join(p.label for p in group)

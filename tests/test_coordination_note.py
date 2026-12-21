import json
import unittest

from scripts.coordination_note import OUTPUT, snapshot


class CoordinationNote(unittest.TestCase):
    def test_published_replay(self):
        data = snapshot()
        self.assertEqual(data, json.loads(OUTPUT.read_text(encoding="utf-8")))
        self.assertEqual(data["mode"], "simulation")
        self.assertEqual(data["decisions"], ["recommend", "recommend"])
        self.assertCountEqual(data["first"], data["repeat"])
        self.assertEqual(len(data["first"]), 14)
        self.assertEqual(data["first"][7], data["winner"])
        self.assertEqual(data["repeat"][5], data["winner"])
        self.assertEqual(data["trials"][data["winner"]]["verdict"], "pass")
        for name in data["first"][:5]:
            self.assertEqual(data["trials"][name]["verdict"], "latency")

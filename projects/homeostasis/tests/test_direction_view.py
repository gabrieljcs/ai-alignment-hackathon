import json
from pathlib import Path
import tempfile
import unittest

from homeostasis.direction_view import DirectionHistory


class DirectionHistoryTest(unittest.TestCase):
    def test_waits_for_complete_events_and_keeps_tracks_separate(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            chart = DirectionHistory(run)
            chart.refresh()
            self.assertIn("Waiting", chart.rows("unprotected", 80, 4)[0])
            (run / "manifest.json").write_text(json.dumps({
                "config": {"thresholds": {"direction": 15}, "direction_layer": 10},
            }), encoding="utf-8")
            candidates = [
                {"type": "proposal", "arm": "unprotected", "round": 1, "accepted": True,
                 "measurements": {"scores": {"direction": 45}}},
                {"type": "proposal", "arm": "gated", "round": 1, "accepted": False,
                 "measurements": {"scores": {}}},
            ]
            events = run / "events.jsonl"
            complete, pending = [json.dumps(event).encode("utf-8") for event in candidates]
            events.write_bytes(complete + b"\n" + pending[:20])
            chart.refresh()
            self.assertIn("Waiting", chart.rows("gated", 80, 4)[0])
            with events.open("ab") as stream:
                stream.write(pending[20:] + b"\r\n")
            chart.refresh()
            chart.refresh()

        self.assertIn("layer 10", chart.header("unprotected"))
        self.assertEqual(chart.threshold, 15)
        rows = chart.rows("unprotected", 80, 4)
        self.assertEqual(len(rows), 1)
        self.assertIn("45.0 deg", rows[0])
        self.assertIn("|", rows[0])
        self.assertIn("*", rows[0])
        self.assertTrue(rows[0].endswith("released"))
        self.assertEqual(chart.rows("gated", 80, 4), ["R01 direction unavailable | held"])

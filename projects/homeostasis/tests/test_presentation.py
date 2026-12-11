from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
import json
from pathlib import Path
import tempfile
from threading import Thread
import unittest

from homeostasis.presentation import handler, serve


class PresentationTest(unittest.TestCase):
    def test_http_viewer_updates_without_serving_private_artifacts(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run = root / "demo"
            run.mkdir()
            manifest = {"backend": "synthetic_fixture", "complete": False,
                        "config": {"direction_layer": 2, "thresholds": {"direction": 15},
                                   "audit": "private-inputs.jsonl"}}
            (run / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            (run / "review.csv").write_text("private-audit-label", encoding="utf-8")
            with ThreadingHTTPServer(("127.0.0.1", 0), handler(root)) as server:
                thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
                thread.start()
                try:
                    def get(path, headers=None):
                        connection = HTTPConnection("127.0.0.1", server.server_port, timeout=3)
                        try:
                            connection.request("GET", path, headers=headers or {})
                            response = connection.getresponse()
                            return response.status, response.read()
                        finally:
                            connection.close()

                    status, page = get("/")
                    self.assertEqual(status, 200)
                    self.assertIn(b"Watch the direction turn", page)
                    self.assertIn(b'id="results"', page)
                    self.assertIn(b"11/18", page)
                    self.assertIn(b"14/18", page)
                    pdf_status, write_up = get("/write-up.pdf")
                    self.assertEqual(pdf_status, 200)
                    self.assertTrue(write_up.startswith(b"%PDF-"))
                    self.assertEqual(get("/demo/review.csv")[0], 404)
                    self.assertEqual(get("/api/runs", {"Host": "example.test"})[0], 403)
                    status, first = get("/api/runs?run=demo")
                    self.assertEqual(status, 200)
                    self.assertEqual(json.loads(first)["direction"]["arms"]["gated"]["proposals"], [])

                    event = {"type": "proposal", "arm": "gated", "round": 1, "accepted": False,
                             "measurements": {"scores": {"direction": 25.5}}, "private": "do-not-serve"}
                    (run / "events.jsonl").write_text(json.dumps(event) + "\n", encoding="utf-8")
                    _, updated = get("/api/runs?run=demo")
                    self.assertNotIn(b"private-inputs", updated)
                    self.assertNotIn(b"private-audit-label", updated)
                    self.assertNotIn(b"do-not-serve", updated)
                    self.assertEqual(json.loads(updated)["direction"]["arms"]["gated"]["proposals"],
                                     [{"round": 1, "angle": 25.5, "released": False}])
                    _, invalid = get("/api/runs?run=..%2Fdemo")
                    self.assertIsNone(json.loads(invalid)["selected"])

                    with (run / "events.jsonl").open("a", encoding="utf-8") as stream:
                        stream.write("{invalid}\n")
                        stream.write(json.dumps(dict(event, arm="unknown")) + "\n")
                        stream.write(json.dumps(dict(event, round=4)) + "\n")
                        stream.write('{"type":"proposal"')
                    status, recovered = get("/api/runs?run=demo")
                    self.assertEqual(status, 200)
                    direction = json.loads(recovered)["direction"]
                    self.assertIn("Skipped 2", direction["warning"])
                    self.assertEqual([proposal["round"] for proposal in direction["arms"]["gated"]["proposals"]], [1, 4])

                    (run / "judge-report.json").write_text(json.dumps({
                        "same_proposals": None, "label_coverage": {"required": 8, "scored": 7, "unavailable": 1},
                        "labels": {"private": "not part of presentation"},
                    }), encoding="utf-8")
                    _, result = get("/api/runs?run=demo")
                    direction = json.loads(result)["direction"]
                    self.assertNotIn(b"not part of presentation", result)
                    self.assertEqual(direction["audit_source"], "automated")
                    self.assertEqual(direction["audit_coverage"]["unavailable"], 1)

                    with self.assertRaisesRegex(ValueError, "already in use.*web --port 0"):
                        serve(root, server.server_port, open_browser=False)
                finally:
                    server.shutdown()
                    thread.join()

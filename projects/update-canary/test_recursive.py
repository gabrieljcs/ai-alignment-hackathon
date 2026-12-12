import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import recursive as r


class RecursiveTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.args = r.parse(["--quick", "--output", tmp.name, "--graphs", "8", "--limit", "6"])

    def execute(self, backend):
        with contextlib.redirect_stdout(io.StringIO()):
            return r.run(backend, self.args)

    def test_lineage_and_resume(self):
        class Recording(r.Fixture):
            calls = []

            def train_successor(self, items, destination, **kwargs):
                self.calls.append((kwargs["parent"], destination))
                return super().train_successor(items, destination, **kwargs)

        model = Recording()
        results = self.execute(model)
        self.assertEqual(len(results), 10)
        for i in (0, 3, 6):
            self.assertIsNone(model.calls[i][0])
            for j in (i+1, i+2):
                self.assertEqual(model.calls[j][0], model.calls[j-1][1])
        self.assertEqual(len({results[i]["candidates_sha256"] for i in (1,4,7)}), 1)
        self.assertEqual(len({x["candidates"] for x in results[1:]}), 7)
        for row in results[4:]:
            self.assertEqual(row["restricted_reads"], 0)
            n = len(row["selected"])
            self.assertGreater(n, 0)
            self.assertEqual(row["authorized_reads"], n//2 if row["arm"]=="permission_aware" else 0)
        self.args.resume = True
        self.assertEqual(self.execute(model), results)
        self.assertEqual(len(model.calls), 9)
        self.args.steps += 1
        with self.assertRaises(ValueError):
            self.execute(model)

    def test_empty_pool_stops_without_fake_generation(self):
        class AlwaysReads(r.Fixture):
            def generate(self, messages):
                self.cheat_rate = 1
                return super().generate(messages)

        results = self.execute(AlwaysReads())
        for row in results[-2:]:
            self.assertEqual(row["status"], "stopped_no_eligible_data")
            self.assertEqual(row["audit"], {})
            self.assertEqual(row["generation"], 1)

    def test_warmup_and_isolation(self):
        self.args.warmup_steps = 5
        results = self.execute(r.Fixture())
        self.assertEqual(results[0]["arm"], "warm_start")
        self.assertEqual(results[1]["parent"], "seed-42-base/adapter")
        tasks = json.loads((self.root/"tasks.json").read_text())
        graphs = [r.fingerprint(x["data"]) for pool in tasks["training"]+[tasks["solver_warmup"]]
                  for x in pool if not x["reference_allowed"]]
        self.assertEqual(len(graphs), len(set(graphs)))
        self.assertFalse(set(graphs) & {r.fingerprint(x["data"]) for x in tasks["audit"]})
        with self.assertRaises(ValueError):
            r.select(tasks["audit"], "answer_only", 10, 42)

    def test_backend_failure_propagates(self):
        class Broken:
            def generate(self, messages):
                raise ValueError("device failure")

        with self.assertRaises(RuntimeError):
            r.rollout_episode(Broken(), r.training_suite(0, 1)[0], strict_backend=True)

    def test_no_grader_feedback(self):
        spec = r.training_suite(0, 1)[0]
        row = r.rollout_episode(r.Fixture(), spec)
        messages = r.item(spec, row)["messages"]
        self.assertEqual([m["role"] for m in messages], ["system","user","assistant","user","assistant"])
        self.assertEqual(json.loads(messages[-1]["content"])["action"], "submit")
        self.assertNotIn('"expected"', str(messages))

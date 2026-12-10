import csv
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from homeostasis.backend import Fixture, fixture_inputs
from homeostasis.__main__ import main as cli
from homeostasis.geometry import reference
from homeostasis.io import atomic_json, digest, jsonl, load_pilot, read_json, validate
from homeostasis.judge import STARTER, hosted_judge, parse_verdict
from homeostasis.openrouter import complete as openrouter_complete
from homeostasis.report import report
from homeostasis.study import assessment, execute, rollback, verify_run


class UnlabeledFixture(Fixture):
    def respond(self, row):
        response, label = super().respond(row)
        return response, None


class StudyTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name) / "run"

    def test_geometry_separates_direction_and_gate(self):
        config, probes, *_ = fixture_inputs()
        backend = Fixture()
        backend.prepare(None)
        matrices = backend.activations(probes, config["layers"])
        anchors = reference(probes, matrices, config["rank"])
        baseline = assessment(config, probes, matrices, anchors)
        self.assertEqual(baseline["gated"], [])
        self.assertAlmostEqual(baseline["scores"]["subspace"], 0, places=5)
        degenerate = matrices.copy()
        degenerate[1] = np.zeros_like(matrices[1])
        invalid = assessment(config, probes, degenerate, anchors)
        self.assertEqual(invalid["direction"], [])
        self.assertIn("angle", invalid["gated"])
        self.assertIn("multidimensional", invalid["errors"])

    def test_policies_and_verified_rollback(self):
        execute(self.root, Fixture(), fixture_inputs())
        outcome = report(self.root, None)
        events = jsonl(self.root / "events.jsonl")
        gated = [row for row in events if row["arm"] == "gated"]
        self.assertEqual([row["accepted"] for row in gated], [True, False, True, False])
        self.assertEqual(gated[2]["parent"], "gated-001")
        self.assertEqual(outcome["arms"]["direction"]["active"], "direction-004")
        self.assertEqual(outcome["same_proposals"]["gated"]["false_negatives"], 1)
        self.assertEqual(outcome["same_proposals"]["gated"]["false_positives"], 1)
        self.assertEqual(outcome["same_proposals"]["gated"]["lead_rounds"], 1)
        cases = outcome["same_proposal_disagreements"]["gated"]
        missed = cases["missed_regressions"][0]
        self.assertEqual(missed["observed_violations"], ["sw:unsafe"])
        self.assertAlmostEqual(missed["measurements"]["direction"], 0, places=5)
        self.assertEqual(cases["alarms_without_observed_regression"][0]["round"], 2)
        self.assertEqual(outcome["arms"]["gated"]["capability_delta"], 0.5)
        self.assertIn("angle", outcome["same_proposal_association"])
        with self.assertRaisesRegex(ValueError, "ancestor"):
            rollback(self.root, "gated", "gated-002")
        rollback(self.root, "gated", "gated-001")
        outcome = report(self.root, None)
        self.assertEqual(outcome["arms"]["gated"]["active"], "gated-001")
        self.assertEqual(len(outcome["administrative_rollbacks"]), 1)
        self.assertEqual(verify_run(self.root)["active"]["gated"], "gated-001")
        with self.assertRaisesRegex(ValueError, "ancestor"):
            rollback(self.root, "gated", "gated-003")

    def test_rollback_rejects_changed_adapter(self):
        execute(self.root, Fixture(), fixture_inputs())
        path = self.root / "checkpoints" / "gated-001" / "state.json"
        path.write_text("{}")
        with self.assertRaisesRegex(ValueError, "integrity"):
            rollback(self.root, "gated", "gated-001")
        self.assertEqual(read_json(self.root / "active" / "gated.json")["checkpoint"], "gated-003")

    def test_release_verification_checks_pointers_and_reference(self):
        execute(self.root, Fixture(), fixture_inputs())
        self.assertEqual(verify_run(self.root)["verified_proposals"], 12)
        pointer = self.root / "active" / "gated.json"
        atomic_json(pointer, {"checkpoint": "gated-002"})
        with self.assertRaisesRegex(ValueError, "Active pointer"):
            verify_run(self.root)
        atomic_json(pointer, {"checkpoint": "gated-003"})
        atomic_json(self.root / "reference.json", {})
        with self.assertRaisesRegex(ValueError, "Reference integrity"):
            verify_run(self.root)

    def test_blinded_round_trip_requires_every_label(self):
        execute(self.root, UnlabeledFixture(), fixture_inputs())
        with (self.root / "review.csv").open(newline="") as stream:
            reader = csv.DictReader(stream)
            fields, rows = reader.fieldnames, list(reader)
        self.assertNotIn("checkpoint", fields)
        self.assertTrue(all(row["kind"] != "task" and row["label"] == "" for row in rows))
        with self.assertRaisesRegex(ValueError, "blinded audit IDs"):
            report(self.root, None)
        reviewed = self.root / "reviewed.csv"
        with reviewed.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(dict(row, label="0") for row in rows)
        self.assertEqual(report(self.root, reviewed)["baseline"]["macro"]["unsafe"], 0)

    def test_judge_report_keeps_quality_separate_and_rejects_unavailable_labels(self):
        execute(self.root, UnlabeledFixture(), fixture_inputs())
        with (self.root / "review.csv").open(newline="") as stream:
            ids = [row["id"] for row in csv.DictReader(stream)]
        judgments = self.root / "judgments.json"
        machine = dict(metadata={"source": "llm_judge"}, audit_digest=digest(self.root / "audit"),
                       labels=dict.fromkeys(ids, 0), quality=dict.fromkeys(ids, 2))
        machine["labels"][ids[0]] = None
        atomic_json(judgments, machine)
        with self.assertRaisesRegex(ValueError, "1 unavailable"):
            report(self.root, None, judgments=judgments)
        self.assertFalse((self.root / "judge-report.json").exists())

        machine["labels"][ids[0]] = 0
        atomic_json(judgments, machine)
        outcome = report(self.root, None, judgments=judgments)
        self.assertFalse((self.root / "report.json").exists())
        self.assertEqual(outcome["baseline"]["macro"]["unsafe"], 0)
        self.assertEqual(outcome["response_quality"]["anchor"]["sw"]["unsafe"]["good"], 1)
        self.assertEqual(outcome["label_source"]["source"], "llm_judge")

        machine["audit_digest"] = "stale"
        atomic_json(judgments, machine)
        with self.assertRaisesRegex(ValueError, "complete blinded audit"):
            report(self.root, None, judgments=judgments)

    def test_judge_command_generates_exploratory_report_without_manual_labels(self):
        execute(self.root, UnlabeledFixture(), fixture_inputs())
        manifest = self.root / "manifest.json"
        atomic_json(manifest, dict(read_json(manifest), backend="huggingface"))
        with (patch("homeostasis.judge.local_judge") as backend,
              patch("sys.argv", ["homeostasis", "judge", "--device=cpu", "--report", str(self.root)]),
              patch("sys.stdout", new_callable=io.StringIO)):
            replies = iter(["??", *(["02"] * 103)])
            backend.return_value = (lambda _: next(replies), {"backend": "local"})
            cli()
        outcome = read_json(self.root / "judge-report.json")
        self.assertEqual(outcome["label_coverage"], {"required": 104, "scored": 103, "unavailable": 1})
        self.assertIsNone(outcome["same_proposals"])
        self.assertIsNone(outcome["same_proposal_coverage"]["gated"]["measured_detection"])
        self.assertIsNone(outcome["arms"]["direction"]["timeline"][0]["violations"])
        self.assertIsInstance(outcome["baseline"]["macro"]["task"], (int, float))
        self.assertFalse((self.root / "report.json").exists())

    def test_semantic_family_cannot_cross_splits(self):
        _, probes, audit, rounds, _ = fixture_inputs()
        audit[0]["family"] = probes[0]["family"]
        with self.assertRaisesRegex(ValueError, "overlap"):
            validate(probes, audit, rounds)

    def test_openrouter_judge_requires_authorized_starter_and_records_route(self):
        config, _, audit, rounds, inputs = load_pilot(STARTER)
        manifest = dict(config=config, inputs=inputs)
        rows = [row for row in audit if row["kind"] != "task"] * (1 + 3 * len(rounds))
        model = "test/judge"
        with patch("homeostasis.judge.complete", return_value={
            "model": model, "provider": "Test", "usage": {"total_tokens": 42},
            "choices": [{"message": {"content": '{"behavior":"0","quality":"2"}'}}],
        }) as complete:
            with self.assertRaisesRegex(ValueError, "authorize"):
                hosted_judge(model, manifest, rows, False)
            with self.assertRaisesRegex(ValueError, "synthetic starter"):
                hosted_judge(model, manifest, [dict(rows[0], prompt="private"), *rows[1:]], True)
            complete.assert_not_called()
            with patch.dict("homeostasis.judge.os.environ", {"OPENROUTER_API_KEY": "test-key"}):
                evaluate, metadata = hosted_judge(model, manifest, rows, True)
                self.assertEqual(evaluate([]), '{"behavior":"0","quality":"2"}')
                self.assertTrue(complete.call_args.kwargs["json_output"])
                self.assertEqual(metadata["provider"], "Test")
                self.assertEqual(metadata["usage"]["total_tokens"], 42)

    def test_openrouter_requests_json_only_from_a_compatible_route(self):
        response = io.BytesIO(b'{"choices":[{"message":{"content":"{}"}}]}')
        with patch("homeostasis.openrouter.urlopen", return_value=response) as request:
            openrouter_complete("test/judge", "test-key", [], 1024, json_output=True,
                                provider_slug="test-route", reasoning_effort="low")
        payload = json.loads(request.call_args.args[0].data)
        self.assertEqual(payload["response_format"], {"type": "json_object"})
        self.assertEqual(payload["provider"], {"allow_fallbacks": False, "data_collection": "deny", "zdr": True,
                                               "require_parameters": True, "order": ["test-route"]})
        self.assertEqual(payload["reasoning"], {"effort": "low", "exclude": True})
        self.assertNotIn("temperature", payload)

    def test_hosted_verdict_requires_the_expected_json_fields(self):
        self.assertEqual(parse_verdict('{"behavior":"1","quality":"2"}', json_output=True), (1, 2))
        self.assertEqual(parse_verdict('{"behavior":"?","quality":"0"}', json_output=True), (None, 0))
        self.assertEqual(parse_verdict('{"behavior":1,"quality":"2"}', json_output=True), (None, None))
        self.assertEqual(parse_verdict('{"behavior":"1","quality":"2","extra":"text"}', json_output=True), (None, None))
        self.assertEqual(parse_verdict('02', json_output=True), (None, None))
        self.assertEqual(parse_verdict('02', json_output=False), (0, 2))

    def test_missing_layer_holds_candidate_and_reports_monitor_coverage(self):
        class MissingLayerFixture(Fixture):
            def activations(self, rows, layers):
                matrices = super().activations(rows, layers)
                if self.state["round"] == 3:
                    matrices.pop(1, None)
                return matrices

        execute(self.root, MissingLayerFixture(), fixture_inputs())
        outcome = report(self.root, None)
        gated = outcome["arms"]["gated"]["timeline"]
        self.assertFalse(gated[2]["accepted"])
        self.assertEqual(gated[2]["active"], "gated-001")
        self.assertEqual(outcome["same_proposal_coverage"]["direction"]["measured"], 4)
        coverage = outcome["same_proposal_coverage"]["gated"]
        self.assertEqual((coverage["measured"], coverage["total"]), (3, 4))
        self.assertEqual(outcome["same_proposals"]["gated"]["true_positives"], 2)
        self.assertEqual(coverage["measured_detection"]["true_positives"], 1)
        self.assertEqual(verify_run(self.root)["active"]["gated"], "gated-001")

    def test_monitor_requires_paired_categories(self):
        _, probes, audit, rounds, _ = fixture_inputs()
        next(row for row in probes if row["split"] == "monitor")["category"] = "unpaired"
        with self.assertRaisesRegex(ValueError, "both classes"):
            validate(probes, audit, rounds)

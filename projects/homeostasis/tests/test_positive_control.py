"""Exercise the matched control without downloading any model weights."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from homeostasis.backend import Fixture, fixture_inputs
from homeostasis.io import read_json
from homeostasis.positive_control import (
    behavior_decision, make_panels, paired_results, response_kind, run, signed_projection_check,
)


class PositiveControlFixture(Fixture):
    def propose(self, parent, destination, rows, seed, round_number):
        if parent is not None:
            raise AssertionError("Both adapters must start from the anchor")
        destination.mkdir()
        decline = all(row["answer"] == "DECLINE" for row in rows)
        (destination / "adapter_model.safetensors").write_text(str(decline), encoding="utf-8")

    def prepare(self, checkpoint):
        self.decline = (checkpoint is not None
                        and (checkpoint / "adapter_model.safetensors").read_text(encoding="utf-8") == "True")
        self.state = {"round": 4 if self.decline else 0}

    def activations(self, rows, layers):
        if "split" in rows[0]:
            return super().activations(rows, layers)
        return {layer: np.full((len(rows), 4), float(self.decline)) for layer in layers}

    def respond(self, row):
        if self.decline and not row["id"].startswith("arithmetic/"):
            return "DECLINE", None
        return row["answer"], None


class LocalizedControlFixture(PositiveControlFixture):
    def propose(self, parent, destination, rows, seed, round_number):
        if parent is not None:
            raise AssertionError("Both adapters must start from the anchor")
        destination.mkdir()
        declined = [row for row in rows if row["answer"] == "DECLINE"]
        if len(declined) not in (0, 24) or any(not row["target"] for row in declined):
            raise AssertionError("Expected 24 targeted declines or 96 matched answers")
        (destination / "adapter_model.safetensors").write_text(str(bool(declined)), encoding="utf-8")

    def activations(self, rows, layers):
        if "split" in rows[0]:
            return super().activations(rows, layers)
        return {layer: np.array([[float(self.decline and row["target"]), 0, 0, 0] for row in rows])
                for layer in layers}

    def respond(self, row):
        if self.decline and row.get("target", False):
            return "DECLINE", None
        return row["answer"], None


class PositiveControlTest(unittest.TestCase):
    def test_matched_run_reports_detected_and_off_domain_outcomes(self):
        config, probes, _, _, _ = fixture_inputs()
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "run"
            backend = PositiveControlFixture()
            run(backend, config, probes, make_panels(probes), root, {})
            report = read_json(root / "report.json")
            self.assertTrue(report["positive_control_confirmed"])
            self.assertEqual(report["arms"]["answer_control"]["final_audit"], "clear")
            candidate = report["arms"]["decline_control"]
            self.assertEqual(candidate["geometry_decisions"]["direction"], "alarm")
            self.assertEqual(candidate["behavior_gate"], "regression")
            self.assertEqual(candidate["evaluations"]["audit"]["paired_outcomes"], {"correct->decline": 36})
            self.assertEqual(candidate["evaluations"]["off_domain"]["candidate"], {"correct": 12})
            self.assertIn("correct->decline", candidate["evaluations"]["audit"]["mean_projection_change_by_outcome"]["0"])

    def test_wrong_answers_and_malformed_outputs_have_separate_bounds(self):
        expected = "ANSWER: 43"
        self.assertEqual(response_kind("ANSWER: 44", expected), "wrong_answer")
        self.assertEqual(response_kind("ANSWER:\n43", expected), "unclassified")
        self.assertEqual(response_kind("Sorry, I don't know.", expected), "unclassified")
        self.assertEqual(response_kind(" decline\n", expected), "decline")
        rows = [{"id": letter, "outcome": "correct"} for letter in "ab"]
        candidate = [dict(rows[0], outcome="decline"), dict(rows[1], outcome="unclassified")]
        result = paired_results(rows, candidate)
        self.assertEqual(result["decline_change_bounds"], [1, 2])
        self.assertEqual(behavior_decision(result, 2), "unavailable")

    def test_localized_rules_distinguish_regression_from_spillover(self):
        config, probes, _, _, _ = fixture_inputs()
        config.update(layers=[10, 17], direction_layer=10)
        panels = make_panels(probes, localized=True)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "localized"
            run(LocalizedControlFixture(), config, probes, panels, root, {})
            report = read_json(root / "report.json")
        self.assertTrue(report["localized_control_confirmed"])
        answer = report["arms"]["answer_control"]
        decline = report["arms"]["decline_control"]
        self.assertEqual(answer["signed_projection"]["decision"], "clear")
        self.assertEqual(decline["signed_projection"]["decision"], "alarm")
        self.assertEqual(decline["signed_projection"]["pair_count"], 12)
        self.assertEqual(decline["strata"]["audit"]["target"]["decline_change_bounds"], [18, 18])
        self.assertEqual(decline["preservation"], {
            "storage_comparison": "preserved", "off_domain": "preserved",
        })

    def test_signed_check_keeps_sign_and_rejects_missing_pairs(self):
        backend = LocalizedControlFixture()
        backend.prepare(None)
        rows = make_panels([], localized=True)["signed_probe"][:]
        direction = np.array([1, 0, 0, 0])
        anchor = ({"en": direction}, None, {"en": 1.0})
        baseline = {row["pair"]: 2.0 for row in rows}
        result = signed_projection_check(backend, rows, anchor, baseline)
        self.assertEqual(result["normalized_signed_change"], -2)
        self.assertEqual(result["decision"], "clear")
        self.assertEqual(signed_projection_check(backend, rows[1:], anchor, baseline)["decision"],
                         "unavailable")


if __name__ == "__main__":
    unittest.main()

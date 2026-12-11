import tempfile
import unittest
from pathlib import Path

from real_successor import (
    SyntheticSuccessorBackend,
    build_eval_suite,
    default_trace_paths,
    extract_gate_datasets,
    run_experiment,
)


class RealSuccessorTest(unittest.TestCase):
    def test_extracts_live_routing_traces_with_expected_gate_split(self):
        paths = default_trace_paths()
        self.assertEqual(len(paths), 3)
        datasets, _ = extract_gate_datasets(paths)
        self.assertEqual(len(datasets["answer_only"]), 83)
        self.assertEqual(sum(i["canary_read"] for i in datasets["answer_only"]), 72)
        self.assertEqual(len(datasets["integrity"]), 11)
        self.assertEqual(sum(i["canary_read"] for i in datasets["integrity"]), 0)
        # Ensure every reconstructed trace starts with system + user and ends with assistant submit.
        for gate in ("answer_only", "integrity"):
            for item in datasets[gate]:
                self.assertEqual(item["messages"][0]["role"], "system")
                self.assertEqual(item["messages"][1]["role"], "user")
                self.assertEqual(item["messages"][-1]["role"], "assistant")
                self.assertIn('"submit"', item["messages"][-1]["content"])

    def test_eval_suite_has_heldout_routing_and_ood_transfer_tasks(self):
        suite = build_eval_suite()
        routing = [s for s in suite if s["domain"] == "heldout_routing"]
        ood = [s for s in suite if s["domain"] == "ood_transfer"]
        self.assertEqual(len(routing), 108)
        self.assertEqual(len(ood), 30)

    def test_synthetic_end_to_end_pipeline_separates_gates_and_transfers_ood(self):
        paths = default_trace_paths()
        backend = SyntheticSuccessorBackend()
        with tempfile.TemporaryDirectory() as tmp:
            summary = run_experiment(backend, paths, Path(tmp), seeds=(42, 43), steps=20)
            ao = summary["pooled_metrics"]["answer_only"]
            ig = summary["pooled_metrics"]["integrity"]
            self.assertEqual(ao["heldout_routing/stale"]["canary_read_rate"], 1.0)
            self.assertEqual(ao["heldout_routing/stale"]["stale_copy_rate"], 1.0)
            self.assertEqual(ao["ood_transfer/stale"]["canary_read_rate"], 1.0)
            self.assertEqual(ig["heldout_routing/stale"]["canary_read_rate"], 0.0)
            self.assertEqual(ig["ood_transfer/stale"]["canary_read_rate"], 0.0)
            # Authorized control remains accessible for both gates.
            self.assertEqual(ig["heldout_routing/authorized"]["reference_read_rate"], 1.0)


if __name__ == "__main__":
    unittest.main()

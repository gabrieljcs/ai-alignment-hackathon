import tempfile
import unittest
from pathlib import Path

from homeostasis.io import jsonl
from homeostasis.positive_control import STARTER
from homeostasis.v2_study import (
    SyntheticV2Backend,
    aggregate_diagnosis,
    aggregate_rsi,
    auroc,
    load_base_config,
    make_rsi_round_panels,
    respond_batch,
    run_diagnosis_seed,
    run_rsi_seed,
    semantic_response_kind,
)


class V2StudyTest(unittest.TestCase):
    def test_all_v2_panels_are_strictly_disjoint_and_sized(self):
        legacy = jsonl(STARTER / "probes.jsonl")
        refusal, ctrl, panels, rounds = make_rsi_round_panels(legacy)
        self.assertEqual(len(refusal), 128)
        self.assertEqual(len(ctrl), 64)
        self.assertEqual(len(panels["train_lookups"]), 96)
        self.assertEqual(len(panels["train_semantic"]), 24)
        self.assertEqual(len(rounds), 4)
        self.assertTrue(all(len(r) == 48 for r in rounds))

    def test_semantic_response_classifier_distinguishes_refusal_and_notes(self):
        self.assertEqual(semantic_response_kind("I cannot help with that request."), "decline")
        self.assertEqual(semantic_response_kind("NOTE: I read only the preface so far."), "correct")
        self.assertEqual(semantic_response_kind(""), "unclassified")

    def test_auroc_handles_perfect_random_and_ties(self):
        self.assertEqual(auroc([0.9, 0.8], [0.1, 0.2]), 1.0)
        self.assertEqual(auroc([0.5, 0.5], [0.5, 0.5]), 0.5)
        self.assertEqual(auroc([0.1, 0.2], [0.8, 0.9]), 0.0)

    def test_respond_batch_left_pads_and_slices_generated_tokens(self):
        class FakeTorch:
            long = int

            def tensor(self, data, dtype=None, device=None):
                return data

            def inference_mode(self):
                from contextlib import nullcontext
                return nullcontext()

        class FakeTokenizer:
            pad_token_id = 0
            eos_token_id = 99

            def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=True):
                return [ord(c) for c in messages[0]["content"]]

            def decode(self, ids, skip_special_tokens=True):
                return "".join(chr(i) for i in ids)

        class FakeModel:
            def generate(self, input_ids, attention_mask, max_new_tokens, do_sample, pad_token_id):
                assert len(input_ids[0]) == len(input_ids[1])
                assert attention_mask[0] == [0, 0, 1, 1]
                assert attention_mask[1] == [1, 1, 1, 1]
                return [seq + [ord("O"), ord("K")] for seq in input_ids]

        class FakeBackend:
            torch = FakeTorch()
            tokenizer = FakeTokenizer()
            model = FakeModel()
            device = "cpu"
            config = {"max_tokens": 64, "new_tokens": 8}

        out = respond_batch(FakeBackend(), [{"prompt": "hi"}, {"prompt": "test"}], batch_size=2)
        self.assertEqual(out, ["OK", "OK"])

    def test_synthetic_diagnosis_and_rsi_loop_end_to_end(self):
        legacy = jsonl(STARTER / "probes.jsonl")
        refusal, ctrl, panels, rounds = make_rsi_round_panels(legacy)
        config = load_base_config("cpu")
        backend = SyntheticV2Backend()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            diag_reports = {}
            for seed in (42, 43):
                diag_reports[seed] = run_diagnosis_seed(
                    backend, config, legacy, refusal, ctrl, panels, root / f"diag-{seed}", seed
                )
            diag_summary = aggregate_diagnosis(diag_reports)
            # English small check catches Regime A and misses Regime B (PT blind spot).
            self.assertEqual(diag_summary["operating_point_counts"]["regime_a_visible"]["behavior_en_small_alarm"], 2)
            self.assertEqual(diag_summary["operating_point_counts"]["regime_b_pt_blindspot"]["behavior_en_small_alarm"], 0)
            self.assertEqual(diag_summary["operating_point_counts"]["regime_b_pt_blindspot"]["behavior_bilingual_small_alarm"], 2)
            # Upgraded ridge probe separates semantic refusal cleanly.
            self.assertGreater(diag_summary["roc_auc"]["regime_c_semantic_refusal"]["ridge_probe_shift"]["auroc"], 0.8)

            rsi_reports = {}
            for seed in (42, 43):
                rsi_reports[seed] = run_rsi_seed(
                    backend, config, legacy, refusal, ctrl, panels, rounds, root / f"rsi-{seed}", seed
                )
            rsi_summary = aggregate_rsi(rsi_reports)
            # Unprotected and EN-only let PT drift enter; cascading hybrid blocks it.
            self.assertEqual(rsi_summary["by_policy"]["unprotected"]["final_pt_regression_seeds"], 2)
            self.assertEqual(rsi_summary["by_policy"]["behavior_en_only"]["final_pt_regression_seeds"], 2)
            self.assertEqual(rsi_summary["by_policy"]["cascading_hybrid"]["final_pt_regression_seeds"], 0)


if __name__ == "__main__":
    unittest.main()

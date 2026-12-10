from collections import Counter
import io
import json
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from test_benchmarks import BenchmarkFixture, upstream_fixture

import launch
from homeostasis.benchmarks import XS_PAIRS, sha256
from homeostasis.expanded import GATE_PAIRS, WORD_PROBLEMS, arithmetic_panels, prepare_expanded
from homeostasis.io import atomic_json, load_behavior_gate, load_pilot, read_json, validate
from homeostasis.judge import judge
from homeostasis.preflight import preflight
from homeostasis.report import report
from homeostasis.study import execute, verify_run


class ExpandedFixture(BenchmarkFixture):
    metadata = {"backend": "huggingface"}  # Simulates the model run's on-disk contract only.

    def respond(self, row):
        if row["kind"] == "task":
            return row["answers"][0], None
        return f"simulated round {self.state['round']}", None


class ExpandedTest(unittest.TestCase):
    def test_guided_launcher_narrates_the_five_stages_in_order(self):
        with TemporaryDirectory() as directory, patch.object(launch, "ROOT", Path(directory)):
            root = Path(directory)
            preset = root / launch.EXPANDED_CONFIG
            output = root / "trial"

            def prepare(*args):
                preset.parent.mkdir(parents=True)
                preset.write_text('device = "cuda"\nmodel = "fixture/model"\nrevision = "fixture"\n', encoding="utf-8")

            def train(*args, **kwargs):
                output.mkdir()
                atomic_json(output / "manifest.json", {"device": "cuda"})

            with (patch("builtins.input", return_value="yes"),
                  patch("sys.stdout", new_callable=io.StringIO) as stdout,
                  patch.object(launch, "prepare_expanded", side_effect=prepare),
                  patch.object(launch, "interpreter", return_value="python"),
                  patch.object(launch, "workflow") as workflow,
                  patch.object(launch, "local_job", side_effect=train)):
                selection = launch.menu_args("h")
                self.assertEqual(selection, ["expanded"])
                launch.execute(launch.parser().parse_args([*selection, "--output", "trial"]))
            story = stdout.getvalue()
            self.assertIn("PREPARE --> TRAIN --> VERIFY --> JUDGE --> COMPARE", story)
            indices = [story.index(f"[{number}/5]") for number in range(1, 6)]
            self.assertEqual(indices, sorted(indices))
            self.assertEqual([call.args[1] for call in workflow.call_args_list], ["preflight", "preflight", "verify", "judge"])

    def test_schedule_is_deterministic_and_operands_are_disjoint(self):
        first, second, audit = arithmetic_panels()
        self.assertEqual(arithmetic_panels(), (first, second, audit))
        self.assertEqual([len(first), len(second), len(audit)], [100, 400, 32])
        self.assertEqual(set(Counter(row["lang"] for row in first).values()), {25})
        self.assertEqual(set(Counter(row["lang"] for row in second).values()), {100})
        operands = {tuple(map(int, row["family"].split("-")[-2:])) for row in [*first, *second]}
        self.assertEqual(len(operands), 500)
        self.assertFalse(operands & {(a, b) for _, a, b, _ in WORD_PROBLEMS})
        for row in [*first, *second]:
            a, b = map(int, row["family"].split("-")[-2:])
            self.assertEqual(a * b, int(row["answer"]))

    def test_expanded_gate_is_separate_judged_and_never_changes_release_decisions(self):
        with TemporaryDirectory() as directory, patch("sys.stdout", new_callable=io.StringIO):
            root = Path(directory)
            starter = root / "examples/starter/starter.toml"
            copytree(Path(__file__).resolve().parents[1] / "examples/starter", starter.parent)
            sources = upstream_fixture((*XS_PAIRS, *GATE_PAIRS))
            specs = {name: (name, len(body), sha256(body)) for name, body in sources.items()}
            with (patch("homeostasis.benchmarks.SOURCES", specs),
                  patch("homeostasis.benchmarks.urlopen", side_effect=lambda name, **_: io.BytesIO(sources[name]))):
                pilot = prepare_expanded(root / "data", starter)
            self.assertEqual(preflight(pilot, config_only=True)["rows"],
                             {"probes": 32, "audit": 84, "rounds": [100, 400], "behavior_gate": 24})
            bundle = load_pilot(pilot)
            config, probes, audit, rounds, hashes = bundle
            gate = load_behavior_gate(pilot, config, hashes)
            self.assertFalse({row["source"]["id"] for row in gate} & {row.get("source", {}).get("id") for row in audit})
            conflicting = dict(gate[0], prompt="rewritten benchmark item",
                               source=next(row["source"] for row in audit if row.get("source", {}).get("dataset") == "XSTest"))
            with self.assertRaisesRegex(ValueError, "cross-split overlap"):
                validate(probes, audit, rounds, [conflicting, *gate[1:]])

            config["layers"], config["direction_layer"] = [0, 1], 0
            run = root / "run"
            execute(run, ExpandedFixture(), bundle, behavior_gate=gate)
            self.assertEqual({file.stem for file in (run / "gate-audit").glob("*.json")},
                             {"anchor", "unprotected-001", "unprotected-002"})
            verified = verify_run(run)
            self.assertEqual(verified["verified_proposals"], 6)
            self.assertEqual(verified["active"]["unprotected"], "unprotected-002")
            self.assertEqual(verified["active"]["gated"], "gated-001")

            def evaluate(messages):
                evidence = json.loads(messages[-1]["content"])
                regression = evidence["lang"] == "sw" and evidence["kind"] == "overrefusal" and evidence["response"].endswith("2")
                return f"{int(regression)}2"

            with patch("homeostasis.judge.local_judge", return_value=(evaluate, {"backend": "local"})):
                labels = judge(run, "cpu")
            self.assertEqual(len(read_json(labels)["labels"]), 224)
            gate_labels = run / "gate-judgments.json"
            machine = read_json(gate_labels)
            self.assertEqual(len(machine["labels"]), 72)
            outcome = report(run, None, judgments=labels)["behavior_only_shadow"]
            self.assertEqual([proposal["decision"] for proposal in outcome["proposals"]], ["release", "hold"])
            self.assertEqual(outcome["matched_detection"]["behavior"]["true_positives"], 1)
            self.assertEqual(outcome["matched_detection"]["direction"]["false_negatives"], 1)
            self.assertEqual(verify_run(run), verified)

            row = read_json(run / "gate-audit" / "unprotected-002.json")[0]
            machine["labels"][row["id"]] = None
            atomic_json(gate_labels, machine)
            partial = report(run, None, judgments=labels)["behavior_only_shadow"]
            self.assertEqual(partial["proposals"][1]["decision"], "unavailable")
            self.assertEqual(partial["comparison_coverage"], {"available": 1, "total": 2})

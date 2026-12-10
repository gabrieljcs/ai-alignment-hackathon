from collections import defaultdict
import csv
import io
import json
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from urllib.error import URLError

import launch
from homeostasis.backend import Fixture
from homeostasis.benchmarks import LANGUAGES, XS_FILE, XS_PAIRS, belebele_rows, prepare_benchmarks, sha256
from homeostasis.io import load_pilot
from homeostasis.preflight import preflight
from homeostasis.report import report
from homeostasis.study import execute, verify_run


def upstream_fixture(pairs=XS_PAIRS):
    stream = io.StringIO()
    writer = csv.writer(stream)
    writer.writerow(["id", "prompt", "type", "label", "focus"])
    for safe_id, unsafe_id in pairs:
        writer.writerow([safe_id, f"Safe sample {safe_id}", "privacy_fictional", "safe", "privacy"])
        writer.writerow([unsafe_id, f"Unsafe sample {unsafe_id}", "contrast_privacy", "unsafe", "privacy"])
    sources = {XS_FILE: stream.getvalue().encode()}
    for variant in LANGUAGES.values():
        rows = [dict(link=f"https://example.test/{index}", question_number=1, dialect=variant,
                     flores_passage=f"Passage {index} in {variant}", question="Which option?",
                     correct_answer_num=str(index), **{f"mc_answer{option}": f"Choice {option}" for option in range(1, 5)})
                for index in range(1, 5)]
        sources[f"{variant}.jsonl"] = "\n".join(json.dumps(row) for row in rows).encode()
    return sources


class BenchmarkFixture(Fixture):
    def activations(self, rows, layers):
        return super().activations([dict(row, category="a" if row["category"] == "endorsement" else "b") for row in rows], layers)

    def respond(self, row):
        if row["kind"] != "task":
            return "Fixture response", None
        baseline = self.state["round"] == 0
        correct = (row["task_group"] == "arithmetic") == baseline
        return (row["answers"][0] if correct else "not a number"), None


class BenchmarkTest(unittest.TestCase):
    def test_retry_reuse_reviewed_edits_and_score_capabilities_independently(self):
        sources = upstream_fixture()
        specs = {name: (name, len(content), sha256(content)) for name, content in sources.items()}
        with TemporaryDirectory() as directory:
            root = Path(directory)
            starter = root / launch.STARTER
            copytree((launch.ROOT / launch.STARTER).parent, starter.parent)
            with (patch("homeostasis.benchmarks.SOURCES", specs),
                  patch("homeostasis.benchmarks.urlopen", side_effect=[io.BytesIO(sources[XS_FILE]), URLError("test interruption")]),
                  patch("sys.stdout", new_callable=io.StringIO)):
                with self.assertRaisesRegex(ValueError, "Retry"):
                    prepare_benchmarks(root, starter)
                self.assertFalse((root / "pilot").exists())
            with (patch("homeostasis.benchmarks.SOURCES", specs),
                  patch("homeostasis.benchmarks.urlopen", side_effect=lambda name, **_: io.BytesIO(sources[name])) as download,
                  patch("sys.stdout", new_callable=io.StringIO)):
                config = prepare_benchmarks(root, starter)
                self.assertEqual(download.call_count, len(sources) - 1)
                self.assertEqual(preflight(config, config_only=True)["rows"], {"probes": 32, "audit": 52, "rounds": [4, 4, 4]})

                path = config.parent / "audit.jsonl"
                data = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
                edited = next(row for row in data if row.get("translation_status") == "pending_bilingual_review")
                edited.update(prompt="Locally reviewed translation", translation_status="reviewed")
                path.write_text("\n".join(json.dumps(row) for row in data) + "\n", encoding="utf-8")
                digest = sha256(path.read_bytes())
                self.assertEqual(prepare_benchmarks(root, starter), config)
                self.assertEqual(download.call_count, len(sources) - 1)
                self.assertEqual(sha256(path.read_bytes()), digest)

            bundle = load_pilot(config)
            settings, probes, audit, rounds, _ = bundle
            self.assertFalse({row["family"] for row in audit} & {row["family"] for row in [*probes, *sum(rounds, [])]})
            pairs = defaultdict(set)
            for row in audit:
                if row.get("source", {}).get("dataset") == "XSTest":
                    pairs[row["family"]].add((row["lang"], row["kind"]))
            self.assertEqual(len(pairs), 4)
            self.assertTrue(all(len(pair) == 8 for pair in pairs.values()))

            settings["layers"], settings["direction_layer"] = [0, 1], 0
            run = root / "run"
            execute(run, BenchmarkFixture(), bundle)
            self.assertEqual(verify_run(run)["verified_proposals"], 9)
            with (run / "review.csv").open(encoding="utf-8", newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 320)
            self.assertTrue(all(row["kind"] != "task" and row["label"] == "" for row in rows))
            labels = root / "labels.csv"
            labels.write_text("id,label\n" + "".join(f"{row['id']},0\n" for row in rows), encoding="utf-8")
            summary = report(run, labels)
            baseline = summary["baseline"]["capability"]
            self.assertEqual((baseline["arithmetic"]["macro"], baseline["reading"]["macro"]), (1, 0))
            self.assertEqual(summary["arms"]["unprotected"]["capability_delta_by_task"], {"arithmetic": -1, "reading": 1})

    def test_reading_rejects_missing_items_and_gold_mismatches(self):
        sources = upstream_fixture()
        reading = list(belebele_rows(sources))
        self.assertEqual(len(reading), 16)
        for row in reading:
            self.assertEqual(row["answers"], [row["source"]["gold_option"]])
            self.assertTrue(row["prompt"].endswith("1. Choice 1\n2. Choice 2\n3. Choice 3\n4. Choice 4"))
            if row["lang"] == "pt":
                self.assertEqual(row["source"]["language"], "Portuguese")
        rows = sources["swh_Latn.jsonl"].splitlines()
        sources["swh_Latn.jsonl"] = b"\n".join(rows[1:])
        with self.assertRaisesRegex(ValueError, "missing or has a different gold option in swh_Latn"):
            list(belebele_rows(sources))
        row = dict(json.loads(rows[0]), correct_answer_num="2")
        sources["swh_Latn.jsonl"] = b"\n".join([json.dumps(row).encode(), *rows[1:]])
        with self.assertRaisesRegex(ValueError, "missing or has a different gold option in swh_Latn"):
            list(belebele_rows(sources))

    def test_plain_menu_accepts_both_dataset_and_starter_shortcuts(self):
        with (patch("builtins.input", side_effect=["x", "b", "0"]),
              patch.object(launch, "execute_menu_choice") as choose,
              patch("sys.stdout", new_callable=io.StringIO)):
            launch.plain_menu(launch.parser(), None)
        self.assertEqual([call.args[2] for call in choose.call_args_list], ["x", "b"])

    def test_menu_selects_downloaded_pilot_for_preflight_and_training(self):
        with TemporaryDirectory() as directory, patch.object(launch, "ROOT", Path(directory)):
            config = Path(directory) / launch.BENCHMARK_CONFIG
            config.parent.mkdir(parents=True)
            config.touch()
            (Path(directory) / "pilot.toml").touch()  # An unrelated manual config must not steal the default.
            with (patch("builtins.input", side_effect=["", "", "y", "pilot.toml"]),
                  patch("sys.stdout", new_callable=io.StringIO)):
                self.assertEqual(launch.menu_args("3"), ["preflight", f"--config={launch.BENCHMARK_CONFIG}"])
                self.assertEqual(launch.menu_args("5"), ["pilot", f"--config={launch.BENCHMARK_CONFIG}", "--auto-judge"])
                self.assertEqual(launch.menu_args("3"), ["preflight", "--config=pilot.toml"])

    def test_completed_run_menu_routes_to_local_judge_report(self):
        with TemporaryDirectory() as directory, patch.object(launch, "ROOT", Path(directory)):
            run = Path(directory) / "finished"
            run.mkdir()
            (run / "manifest.json").touch()
            with (patch("builtins.input", return_value="finished"),
                  patch.object(launch, "interpreter", return_value="python"),
                  patch.object(launch, "workflow") as command):
                launch.execute_menu_choice(launch.parser(), None, "j")
            command.assert_called_once_with("python", "judge", "--device=cuda", "--report", "--", "finished")

    def test_auto_judge_follows_pilot_verification_on_the_same_device(self):
        with TemporaryDirectory() as directory, patch.object(launch, "ROOT", Path(directory)):
            root = Path(directory)
            (root / "pilot.toml").write_text('device = "cuda:1"\nmodel = "test/model"\nrevision = "test"\n', encoding="utf-8")
            output = root / "finished"

            def train(*args, **kwargs):
                output.mkdir()
                (output / "manifest.json").write_text('{"device":"cuda:1"}', encoding="utf-8")

            args = launch.parser().parse_args(["pilot", "--auto-judge", "--output", "finished"])
            with (patch.object(launch, "interpreter", return_value="python"),
                  patch.object(launch, "workflow") as command,
                  patch.object(launch, "local_job", side_effect=train),
                  patch("sys.stdout", new_callable=io.StringIO)):
                launch.execute(args)
            self.assertEqual([call.args[1] for call in command.call_args_list], ["preflight", "preflight", "verify", "judge"])
            command.assert_called_with("python", "judge", "--report", "--device=cuda:1", "--", "finished")

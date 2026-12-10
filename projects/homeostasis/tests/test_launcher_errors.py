import io
import json
from pathlib import Path
import tempfile
import tomllib
import unittest
from unittest.mock import patch

import launch
from homeostasis.__main__ import main as study_cli
from homeostasis.io import jsonl
from homeostasis.preflight import preflight
from homeostasis.presentation import run_catalog
from homeostasis.smoke_inputs import SMOKE_PURPOSE, prepare_smoke


class LauncherErrorsTest(unittest.TestCase):
    def test_init_pilot_keeps_existing_config_and_explains_occupied_path(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(launch, "ROOT", Path(directory)):
            path = Path(directory) / "pilot.toml"
            path.write_text("operator config", encoding="utf-8")
            with patch("sys.stdout", new_callable=io.StringIO) as output:
                launch.make_config()
            self.assertIn("kept unchanged", output.getvalue())
            self.assertEqual(path.read_text(encoding="utf-8"), "operator config")
            path.unlink()
            path.mkdir()
            with self.assertRaisesRegex(ValueError, "occupied by a directory or broken link"):
                launch.make_config()

    def test_output_collision_fails_before_model_loading_in_study_cli(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "already-there"
            output.mkdir()
            with (patch("sys.argv", ["homeostasis", "run", "unused.toml", str(output)]),
                  patch("sys.stderr", new_callable=io.StringIO) as errors,
                  patch("homeostasis.__main__.HuggingFace") as backend):
                with self.assertRaises(SystemExit) as exit_status:
                    study_cli()
            self.assertEqual(exit_status.exception.code, 1)
            self.assertIn("Run output already exists", errors.getvalue())
            backend.assert_not_called()

    def test_verify_does_not_create_lock_in_non_run_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            args = launch.parser().parse_args(["verify", directory])
            with patch.object(launch, "interpreter") as interpreter:
                with self.assertRaisesRegex(ValueError, "No run manifest found"):
                    launch.execute(args)
            interpreter.assert_not_called()
            self.assertEqual(list(Path(directory).iterdir()), [])

    def test_menu_accepts_quoted_paths_with_leading_dashes(self):
        with patch("builtins.input", side_effect=['"-my run"', "'-my labels.csv'"]):
            args = launch.parser().parse_args(launch.menu_args("7"))
        self.assertEqual(args.output, "-my run")
        self.assertEqual(args.labels, "-my labels.csv")

    def test_menu_keeps_existing_pilot_unless_replacement_is_confirmed(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(launch, "ROOT", Path(directory)):
            root = Path(directory)
            (root / "pilot.example.toml").write_bytes((Path(__file__).parents[1] / "pilot.example.toml").read_bytes())
            path = root / "pilot.toml"
            original = b'notes = "original"\r\n'
            path.write_bytes(original)
            with patch("builtins.input", return_value=""), patch("sys.stdout", new_callable=io.StringIO):
                launch.execute_menu_choice(launch.parser(), None, "2")
            self.assertEqual(path.read_bytes(), original)
            self.assertFalse((root / "data").exists())

            with patch("builtins.input", return_value="y"), patch("sys.stdout", new_callable=io.StringIO):
                launch.execute_menu_choice(launch.parser(), None, "2")
            [backup] = (root / "data" / "pilot-config-backups").glob("*.toml")
            self.assertEqual(backup.read_bytes(), original)
            self.assertEqual(tomllib.loads(path.read_text(encoding="utf-8"))["rounds"], ["data/round1.jsonl"])

    def test_missing_inputs_are_listed_together_and_smoke_kit_validates(self):
        template = Path(__file__).parents[1] / "pilot.example.toml"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pilot = root / "pilot.toml"
            original = template.read_bytes()
            pilot.write_bytes(original)
            with self.assertRaises(ValueError) as missing:
                preflight(pilot, config_only=True)
            for filename in ("data/probes.jsonl", "data/audit.jsonl", "data/round1.jsonl", "data/round3.jsonl"):
                self.assertIn(filename, str(missing.exception))
            self.assertIn("Smoke kit", str(missing.exception))

            target = root / "data" / "smoke"
            smoke = prepare_smoke(template, target)
            self.assertEqual(preflight(smoke, config_only=True)["rows"], {"probes": 32, "audit": 12, "rounds": [2]})
            self.assertEqual(preflight(smoke, config_only=True)["purpose"], SMOKE_PURPOSE)
            self.assertEqual(prepare_smoke(template, target), smoke)
            self.assertEqual(pilot.read_bytes(), original)
            self.assertFalse((target.parent / "probes.jsonl").exists())

            (target / "probes.jsonl").write_text("\n{bad}\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "probes.jsonl, line 2: invalid JSON"):
                jsonl(target / "probes.jsonl")
            with self.assertRaisesRegex(ValueError, "Smoke file already exists"):
                prepare_smoke(template, target)
            self.assertEqual((target / "probes.jsonl").read_text(encoding="utf-8"), "\n{bad}\n")

    def test_model_smoke_is_labelled_separately_in_the_viewer(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            smoke = root / "smoke"
            smoke.mkdir()
            manifest = {"backend": "huggingface", "complete": True, "config": {"purpose": SMOKE_PURPOSE}}
            (smoke / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            self.assertEqual(run_catalog(root)[0]["kind"], "Model smoke test")
            self.assertTrue(run_catalog(root)[0]["smoke"])

    def test_check_cuda_routes_to_hardware_without_config_or_data(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(launch, "ROOT", Path(directory)):
            with (patch("builtins.input", side_effect=["cuda:1", "y"]),
                  patch.object(launch, "interpreter", return_value="python") as interpreter,
                  patch.object(launch, "workflow") as run):
                launch.execute_menu_choice(launch.parser(), None, "4")
            interpreter.assert_called_once_with(None, "cuda")
            run.assert_called_once_with("python", "check-cuda", "--device=cuda:1")

        with (patch("sys.argv", ["homeostasis", "check-cuda", "--device=cuda:1"]),
              patch("homeostasis.__main__.check_cuda", return_value={"device_name": "Test GPU"}) as check,
              patch("sys.stdout", new_callable=io.StringIO) as output):
            study_cli()
        check.assert_called_once_with("cuda:1")
        self.assertEqual(json.loads(output.getvalue()), {"device_name": "Test GPU"})

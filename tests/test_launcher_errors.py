import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import launch
from homeostasis.__main__ import main as study_cli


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

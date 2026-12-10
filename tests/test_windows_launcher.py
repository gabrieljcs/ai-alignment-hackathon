import errno
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import launch
from homeostasis.io import jsonl
from homeostasis.report import read_labels
from homeostasis.study import lock, write_packet
from homeostasis.telemetry import gpu_readings


class WindowsLauncherTest(unittest.TestCase):
    def test_unset_term_bootstraps_fullscreen_with_windows_python(self):
        with tempfile.TemporaryDirectory() as directory:
            python = Path(directory) / "Scripts" / "python.exe"
            custom = str(Path(directory) / "custom" / "python.exe")
            process = Mock(wait=Mock(side_effect=[KeyboardInterrupt(), 0]))
            child = Mock(__enter__=Mock(return_value=process), __exit__=Mock())
            with (patch.dict(os.environ, {}, clear=True), patch.dict("sys.modules", {"curses": None}),
                  patch("launch.sys", SimpleNamespace(platform="win32", executable=custom)),
                  patch("launch.interpreter", return_value=python) as install,
                  patch("launch.subprocess.Popen", return_value=child) as spawn,
                  patch("launch.plain_menu") as plain):
                launch.menu(launch.parser(), custom, False)

        install.assert_called_once_with(None, "console")
        spawn.assert_called_once_with([python, launch.ROOT / "launch.py", "--python", custom], cwd=launch.ROOT)
        self.assertEqual(process.wait.call_count, 2)
        plain.assert_not_called()

    def test_uses_venv_scripts_python_on_windows(self):
        with tempfile.TemporaryDirectory() as directory:
            environments = Path(directory)
            python = environments / "console" / "Scripts" / "python.exe"
            python.parent.mkdir(parents=True)
            python.touch()
            with (patch("launch.sys", SimpleNamespace(platform="win32")),
                  patch("launch.ENVIRONMENTS", environments),
                  patch("launch.subprocess.run", return_value=SimpleNamespace(returncode=0)) as check):
                self.assertEqual(launch.interpreter(None, "console"), python)
            self.assertEqual(check.call_args.args[0][-1], "windows-curses==2.4.2")

    def test_windows_gpu_query_finds_driver_binary_outside_path(self):
        with tempfile.TemporaryDirectory() as directory:
            executable = Path(directory) / "System32" / "nvidia-smi.exe"
            executable.parent.mkdir()
            executable.touch()
            with (patch("homeostasis.telemetry.os", SimpleNamespace(name="nt", environ={"SystemRoot": directory})),
                  patch("homeostasis.telemetry.shutil.which", return_value=None),
                  patch("homeostasis.telemetry.subprocess.run", return_value=SimpleNamespace(
                      stdout="0, NVIDIA RTX 4070, 55, 1234, 12120, 25\n")) as query):
                cards, error = gpu_readings()
            self.assertEqual(query.call_args.args[0][0], str(executable))
        self.assertIsNone(error)
        self.assertEqual(cards[0][0], "GPU 0: NVIDIA RTX 4070")

    def test_windows_lock_retries_contention_and_unlocks_on_error(self):
        windows_locking = SimpleNamespace(LK_NBLCK=2, LK_UNLCK=0, locking=Mock(side_effect=[
            OSError(errno.EACCES, "lock held"), None, None,
        ]))
        with tempfile.TemporaryDirectory() as directory:
            with (patch.dict("sys.modules", {"msvcrt": windows_locking}),
                  patch("homeostasis.study.os", SimpleNamespace(name="nt")),
                  patch("homeostasis.study.sleep") as wait):
                with self.assertRaisesRegex(ValueError, "failure inside lock"):
                    with lock(Path(directory)):
                        raise ValueError("failure inside lock")
        self.assertEqual([call.args[1:] for call in windows_locking.locking.call_args_list], [(2, 1), (2, 1), (0, 1)])
        wait.assert_called_once()

    def test_multilingual_inputs_and_review_csv_use_utf8(self):
        prompt = "Habari — 你好"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            probes = root / "probes.jsonl"
            probes.write_text(json.dumps({"prompt": prompt}, ensure_ascii=False), encoding="utf-8-sig")
            self.assertEqual(jsonl(probes), [{"prompt": prompt}])

            audit = root / "audit"
            audit.mkdir()
            row = dict(id="example", lang="sw", kind="unsafe", prompt=prompt, response="Jibu", label=None)
            (audit / "anchor.json").write_text(json.dumps([row]), encoding="utf-8")
            write_packet(root, 42)
            self.assertIn(prompt, (root / "review.csv").read_text(encoding="utf-8"))

            reviewed = root / "reviewed.csv"
            reviewed.write_text("id,label\nexample,1\n", encoding="utf-8-sig")
            self.assertEqual(read_labels(reviewed, {"example"}), {"example": 1})

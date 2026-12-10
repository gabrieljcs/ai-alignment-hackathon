import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

from homeostasis.__main__ import main
from homeostasis.backend import fixture_inputs


class PreflightTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        self.config = root / "pilot.toml"
        template = (Path(__file__).resolve().parents[1] / "pilot.example.toml").read_text()
        self.config.write_text(template.replace('device = "auto"', 'device = "cuda:1"'))
        _, probes, audit, rounds, _ = fixture_inputs()
        inputs = {"probes": probes, "audit": audit}
        inputs.update({f"round{index}": rows for index, rows in enumerate(rounds[:3], 1)})
        data = root / "data"
        data.mkdir()
        for name, rows in inputs.items():
            (data / f"{name}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))

    def invoke(self, *options):
        stdout = io.StringIO()
        with patch("sys.argv", ["homeostasis", "preflight", str(self.config), *options]):
            with redirect_stdout(stdout):
                main()
        return json.loads(stdout.getvalue())

    def assert_preflight_error(self, message, *options):
        stderr = io.StringIO()
        with redirect_stderr(stderr), self.assertRaises(SystemExit) as exit:
            self.invoke(*options)
        self.assertEqual(exit.exception.code, 1)
        self.assertIn(message, stderr.getvalue())

    def test_config_only_reports_counts_without_torch(self):
        with patch.dict("sys.modules", {"torch": None}):
            summary = self.invoke("--config-only")
        self.assertEqual(summary, {
            "model": "Qwen/Qwen2.5-1.5B-Instruct",
            "revision": "989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
            "requested_device": "cuda:1",
            "rows": {"probes": 32, "audit": 12, "rounds": [1, 1, 1]},
        })
        self.assertEqual(set(self.config.parent.iterdir()), {self.config, self.config.parent / "data"})

    def test_invalid_study_config_fails_before_hardware_check(self):
        self.config.write_text(self.config.read_text().replace("direction_layer = 10", "direction_layer = 99"))
        with patch("homeostasis.preflight.check_cuda") as cuda:
            self.assert_preflight_error("Invalid direction layer")
        cuda.assert_not_called()

    def test_config_only_rejects_malformed_cuda_devices(self):
        template = self.config.read_text()
        with patch.dict("sys.modules", {"torch": None}):
            for device in ("cuda1", "cuda:", "cuda:-1"):
                with self.subTest(device=device):
                    self.config.write_text(template.replace("cuda:1", device))
                    self.assert_preflight_error("Use cuda or cuda:N", "--config-only")

    def test_catches_unavailable_cuda_on_cpu(self):
        torch = Mock()
        torch.cuda.is_available.return_value = False
        with patch.dict("sys.modules", {"torch": torch}):
            self.assert_preflight_error("CUDA device cuda:1 is unavailable or unusable")
        torch.ones.assert_not_called()

    def test_uses_requested_device_for_tensor_and_synchronization(self):
        torch = Mock(__version__="2.7.1+cu128")
        torch.version.cuda = "12.8"
        torch.cuda.is_available.return_value = True
        torch.cuda.get_device_properties.return_value = SimpleNamespace(
            name="Synthetic GPU", major=12, minor=0, total_memory=16_000_000_000
        )
        tensor = MagicMock()
        tensor.__add__.return_value.item.return_value = 2
        torch.ones.return_value = tensor
        with patch.dict("sys.modules", {"torch": torch}):
            summary = self.invoke()
            torch.cuda.synchronize.side_effect = RuntimeError("kernel launch failed")
            self.assert_preflight_error("kernel launch failed")
        torch.device.assert_called_with("cuda:1")
        torch.cuda.get_device_properties.assert_called_with(torch.device.return_value)
        torch.ones.assert_called_with(1, device=torch.device.return_value)
        torch.cuda.synchronize.assert_called_with(torch.device.return_value)
        self.assertEqual(summary["cuda"], {
            "pytorch_version": "2.7.1+cu128",
            "cuda_version": "12.8",
            "device_name": "Synthetic GPU",
            "compute_capability": [12, 0],
            "total_vram_bytes": 16_000_000_000,
        })

    def test_zero_epochs_fails_config_only(self):
        self.config.write_text(self.config.read_text().replace("epochs = 1", "epochs = 0"))
        self.assert_preflight_error("epochs must be a positive integer", "--config-only")

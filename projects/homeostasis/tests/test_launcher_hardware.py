import io
import json
import os
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from homeostasis.download import download
from homeostasis.telemetry import gpu_readings


class LauncherHardwareTest(unittest.TestCase):
    def test_reports_multiple_nvidia_cards_and_unavailable_metrics(self):
        response = subprocess.CompletedProcess([], 0, (
            "0, NVIDIA GeForce RTX 4090, 64, 11523, 24564, 82\n"
            "1, NVIDIA A100, N/A, 42, 81920, [N/A]\n"
        ), "")
        with (patch("homeostasis.telemetry.shutil.which", return_value="/fake/nvidia-smi"),
              patch("homeostasis.telemetry.subprocess.run", return_value=response)):
            cards, error = gpu_readings()
        self.assertIsNone(error)
        self.assertEqual(cards, [
            ("GPU 0: NVIDIA GeForce RTX 4090", "Temp 64 C  |  VRAM 11523/24564 MiB  |  Load 82%"),
            ("GPU 1: NVIDIA A100", "Temp N/A  |  VRAM 42/81920 MiB  |  Load N/A"),
        ])

    def test_prefetch_respects_pinned_sharded_weights_and_cache(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            revision = "a" * 40
            config = root / "model.toml"
            config.write_text(f'model = "org/model"\nrevision = "{revision}"\n')
            cache = root / "hub"
            index = "model.safetensors.index.json"
            shard = "model-00001-of-00001.safetensors"
            filenames = ("config.json", "tokenizer.json", index, shard, "pytorch_model.bin", "README.md")
            entries = [SimpleNamespace(rfilename=name, size=20) for name in filenames]
            (root / index).write_text(json.dumps({"weight_map": {"param": shard}}))

            service = SimpleNamespace(
                HfApi=Mock(return_value=Mock(model_info=Mock(return_value=SimpleNamespace(siblings=entries)))),
                hf_hub_download=Mock(side_effect=lambda _, filename, **options: str(root / filename)),
                try_to_load_from_cache=Mock(side_effect=lambda _, filename, **options:
                                           str(root / filename) if filename in {"config.json", index} else None),
            )
            with (patch.dict("sys.modules", {"huggingface_hub": service}),
                  patch.dict(os.environ, {"HF_HUB_CACHE": str(cache)}, clear=True),
                  patch("sys.stdout", new_callable=io.StringIO)):
                download(config)

        service.HfApi.return_value.model_info.assert_called_once_with(
            "org/model", revision=revision, files_metadata=True,
        )
        self.assertEqual([call.args[1] for call in service.hf_hub_download.call_args_list],
                         [index, "tokenizer.json", shard])
        for call in service.hf_hub_download.call_args_list:
            self.assertEqual(call.kwargs, {"revision": revision, "cache_dir": cache.resolve()})

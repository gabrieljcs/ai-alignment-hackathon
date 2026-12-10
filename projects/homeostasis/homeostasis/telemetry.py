"""Disk and device readings for the launcher, without importing PyTorch."""

import csv
import os
from pathlib import Path
import re
import shutil
import subprocess


def is_cuda_device(device):
    return re.fullmatch(r"cuda(?::(?:0|[1-9][0-9]*))?", device) is not None


def hub_cache(root):
    # Match the precedence used by Transformers 4.x, including its legacy
    # overrides, so the downloader and pilot share the same cache.
    default = Path(os.environ.get("XDG_CACHE_HOME", "~/.cache")) / "huggingface"
    home = Path(os.environ.get("HF_HOME", default))
    cache = home / "hub"
    for variable in ("HUGGINGFACE_HUB_CACHE", "HF_HUB_CACHE", "PYTORCH_PRETRAINED_BERT_CACHE",
                     "PYTORCH_TRANSFORMERS_CACHE", "TRANSFORMERS_CACHE"):
        cache = Path(os.environ.get(variable, cache))
    return (root / cache.expanduser()).resolve()


def free_space(path):
    # The cache may not yet exist on a fresh machine. Use its nearest parent
    # so the reading corresponds to the intended cache filesystem.
    path = path.absolute()
    while True:
        try:
            return shutil.disk_usage(path).free
        except FileNotFoundError:
            if path == path.parent:
                raise
            path = path.parent


def gib(size):
    return f"{size / (1024 ** 3):.2f} GiB"


def gpu_readings():
    executable = shutil.which("nvidia-smi")
    if not executable:
        if os.name == "nt":
            locations = [Path(os.environ[key]) / suffix for key, suffix in (
                ("SystemRoot", "System32/nvidia-smi.exe"),
                ("ProgramFiles", "NVIDIA Corporation/NVSMI/nvidia-smi.exe"),
            ) if os.environ.get(key)]
        else:
            locations = [Path("/usr/lib/wsl/lib/nvidia-smi")]
        executable = next((str(path) for path in locations if path.is_file()), None)
    if not executable:
        return (), "nvidia-smi was not found. Check the NVIDIA driver and your PATH."
    try:
        response = subprocess.run(
            [executable, "--query-gpu=index,name,temperature.gpu,memory.used,memory.total,utilization.gpu",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=2, check=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except subprocess.TimeoutExpired:
        return (), "nvidia-smi timed out."
    except subprocess.CalledProcessError as error:
        message = (error.stderr or error.stdout or "").strip().splitlines()
        return (), f"nvidia-smi: {message[0]}" if message else "nvidia-smi could not query the GPU."
    except OSError as error:
        return (), f"nvidia-smi: {error.strerror}"

    cards = []
    for row in csv.reader(response.stdout.splitlines(), skipinitialspace=True):
        if len(row) == 6:
            index, name, temperature, used, total, utilization = (value.strip() for value in row)
            cards.append((f"GPU {index}: {name}",
                          f"Temp {metric(temperature, ' C')}  |  VRAM {metric(used, '')}/"
                          f"{metric(total, ' MiB')}  |  Load {metric(utilization, '%')}"))
    return cards, None if cards else "No GPU readings returned by nvidia-smi."


def metric(value, unit):
    return f"{value}{unit}" if value.isdecimal() else "N/A"

"""Validate a pilot before loading model weights or writing artifacts."""

from .io import load_behavior_gate, load_pilot
from .smoke_inputs import SMOKE_PURPOSE
from .study import validate_config
from .telemetry import is_cuda_device


def check_cuda(device):
    try:
        import torch
    except (ImportError, OSError) as error:
        raise ValueError(
            "PyTorch could not load. Install the pilot's PyTorch wheel or use --config-only."
        ) from error

    try:
        available = torch.cuda.is_available()
        if device == "auto":
            if not available:
                return None
            device = "cuda"
        if not available:
            raise RuntimeError("torch.cuda.is_available() returned False")

        target = torch.device(device)
        properties = torch.cuda.get_device_properties(target)
        probe = torch.ones(1, device=target) + 1
        torch.cuda.synchronize(target)
        if probe.item() != 2:
            raise RuntimeError("CUDA tensor check returned an unexpected result")
    except (AssertionError, OSError, RuntimeError, ValueError) as error:
        raise ValueError(
            f"CUDA device {device} is unavailable or unusable. "
            "Check the device index, run nvidia-smi, and verify the CUDA-enabled PyTorch wheel. "
            f"PyTorch reported: {error}"
        ) from error

    return {
        "pytorch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "device_name": properties.name,
        "compute_capability": [properties.major, properties.minor],
        "total_vram_bytes": properties.total_memory,
    }


def preflight(path, config_only):
    config, probes, audit, rounds, hashes = load_pilot(path)
    validate_config(config)
    model = config["model"]
    if not isinstance(model, str) or not model.strip():
        raise ValueError("Provide a nonempty model ID")
    device = config.get("device", "auto")
    if not isinstance(device, str) or not device or device != device.strip():
        raise ValueError("Provide a valid device string")
    cuda_requested = device.lower().startswith("cuda")
    if cuda_requested and not is_cuda_device(device):
        raise ValueError("Use cuda or cuda:N with a nonnegative device index")

    summary = {
        "model": model,
        "revision": config["revision"],
        "requested_device": device,
        "rows": {"probes": len(probes), "audit": len(audit), "rounds": [len(group) for group in rounds]},
    }
    if config.get("purpose") == SMOKE_PURPOSE:
        summary["purpose"] = SMOKE_PURPOSE
    gate = load_behavior_gate(path, config, hashes)
    if gate is not None:
        summary["rows"]["behavior_gate"] = len(gate)
    if not config_only and (device == "auto" or cuda_requested):
        cuda = check_cuda(device)
        if cuda is not None:
            summary["cuda"] = cuda
    return summary

# Task 1 — RTX pilot preflight

Implement a local preflight command for the existing HOMEOSTASIS pilot. A Windows desktop under Ubuntu WSL2 will run the pinned Qwen2.5-1.5B-Instruct LoRA experiment with an RTX 5070 Ti and the CUDA 12.8 PyTorch wheel. The preflight should identify errors before model download or training.

## Acceptance criteria

- Add `python -m homeostasis preflight pilot.toml`. Reuse the existing TOML loader, split validation and study configuration checks. Print a JSON summary with the pinned model ID and revision, the requested device, and per-input row counts. Keep raw prompts, answers, labels and filesystem paths out of the summary.
- In a CUDA-enabled pilot, report the PyTorch and CUDA versions, the selected CUDA device name, compute capability and total VRAM. Run a tiny tensor operation and synchronize to detect a driver or architecture mismatch. Fail with an actionable message when CUDA was explicitly requested and is unavailable or unusable.
- Allow validation without PyTorch through an explicit `--config-only` switch. Keep the CUDA check separate from model initialization. Neither mode should instantiate Hugging Face models, download weights, write pilot artifacts, or call OpenRouter.
- Keep the existing `fixture`, `run`, `report`, `verify` and `rollback` commands compatible. Preserve the experiment design, settings and checkpoint policies.
- Add targeted tests for valid configuration in config-only mode, an invalid configuration, and the unavailable-CUDA message. Mock CUDA-dependent behavior so tests can run on a CPU. Describe the additional check that must run on the physical RTX.

Limit the patch to `homeostasis/__main__.py`, a small new `homeostasis/preflight.py` if needed, `tests/test_preflight.py`, and `COMPUTE.md`. Use existing project dependencies. Keep pilot inputs and outputs private.

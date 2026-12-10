# Desktop and OpenRouter

| Work | Owner and environment |
| --- | --- |
| Qwen weights, baseline, LoRA, activation hooks and checkpoint replay | NVIDIA desktop with a compatible CUDA driver. Use PowerShell on native 64-bit Windows, Linux, or Ubuntu under WSL2. |
| Verified prompt improvement | OpenRouter workstream. Start with a benign connectivity check, then use synthetic records for the independent prompt revision experiment. |
| Primary behavioral labels and raw model responses | Private local review for study data. The published synthetic starter contest run is an exception. |
| Source and configuration templates | GitHub. Clone on the desktop and transfer any private study data separately. |

## Native Windows PowerShell

Install Python 3.11 or newer and [uv](https://docs.astral.sh/uv/getting-started/installation/). Use a normal PowerShell session in Windows Terminal and run from `projects/homeostasis/`:

```powershell
nvidia-smi
py -3 launch.py
```

The first full-screen launch can install `windows-curses` with Python 3.12 under `runs/.launcher/console`. The demo, model download and CUDA setup use separate environments with the Windows `Scripts/python.exe` layout. The managed pilot selects the Windows CUDA 12.8 PyTorch wheel. A working NVIDIA Windows driver is needed for the pilot and GPU telemetry, but not for the demo or model download.

Use `py -3 launch.py --plain` if your terminal can't provide a full-screen console. Save pilot inputs as UTF-8. If using Excel for review, import `review.csv` as UTF-8 and export the completed labels as CSV UTF-8. Keep private run files inside a folder restricted to your account. If you also use WSL2, use a separate checkout for experiments rather than running native Windows and WSL2 against the same run directory.

## Linux or WSL2 desktop setup

On Linux or in Ubuntu under WSL2 with GPU access configured, start with `python3 launch.py`. The launcher can create a one-round pilot config, validate private inputs, install the CUDA runtime, and verify the run. To install dependencies separately before preparing the data, use `python3 launch.py setup --cuda`. For manual setup, run:

    git clone https://github.com/gabrieljcs/ai-alignment-hackathon.git
    cd ai-alignment-hackathon/projects/homeostasis
    uv venv --python 3.12
    uv pip install 'torch==2.7.1' --index-url https://download.pytorch.org/whl/cu128
    uv pip install 'numpy==2.4.4' 'transformers==4.53.3' 'peft==0.16.0'
    .venv/bin/python -m unittest discover -s tests -v

Use the environment interpreter directly to keep the CUDA wheel selected above. Copy pilot.example.toml to pilot.toml, add private JSONL inputs, and reduce rounds to one file for the first run. Start with `device = "cuda"`.

    .venv/bin/python -m homeostasis preflight pilot.toml
    .venv/bin/python -m homeostasis run pilot.toml runs/pilot
    .venv/bin/python -m homeostasis verify runs/pilot

Run preflight on the target desktop before starting the pilot. Confirm it reports the intended card and CUDA runtime. The command runs and synchronizes a small CUDA operation before it loads any model weights. Use `--config-only` to validate the local TOML and JSONL inputs without importing PyTorch. For a card that needs a different PyTorch build, provision that environment and pass `python3 launch.py --python /path/to/python`.

Use `python3 launch.py download` to cache the pinned model first and `python3 launch.py gpu --watch` to sample all NVIDIA cards visible to `nvidia-smi`. The full-screen pilot dashboard displays device-wide telemetry alongside its training and inference stages.

## OpenRouter

Use a dedicated API key with an initial US$5 limit and keep the remainder of the US$250 balance in reserve. Set OPENROUTER_API_KEY in the environment outside the repo. Choose an explicit model ID with an eligible zero-data-retention endpoint.

    python3 -m homeostasis.openrouter --model provider/model-id

The check sends one fixed arithmetic prompt, disables provider fallback and displays routing and usage metadata. If the provider route is unavailable, choose another eligible route. After connectivity works, follow the [verified prompt-improvement design](docs/OPENROUTER_EXPERIMENT.md). A separate, later use of the credits is drafting benign capability examples for HOMEOSTASIS. Freeze any adopted examples before training. Only the bundled synthetic starter is eligible for hosted judging; keep private study audits local.

[PyTorch CUDA wheels](https://pytorch.org/get-started/previous-versions/) · [CUDA on WSL2](https://learn.microsoft.com/en-us/windows/ai/directml/gpu-cuda-in-wsl) · [OpenRouter key limits](https://openrouter.ai/docs/api/api-reference/api-keys/create-keys) · [OpenRouter routing](https://learn.openrouter.ai/courses/control-routing/provider-selection)

## OpenRouter as the coding model

This workflow drafts source code for the RTX pipeline. Use Claude Sonnet 4.6 for the patch and GPT-5.4 Mini for an independent review. The [first brief](docs/OPENROUTER_RTX_TASK.md) asks for a configuration and CUDA preflight. Follow-up tasks are local pilot telemetry, then the behavior-only comparison.

With the dedicated capped development key in the environment:

    python3 -m homeostasis.openrouter_dev runs/rtx-preflight-draft

The command makes two requests: a patch draft and a review. It submits the brief, a small hard-coded list of committed source files, and the returned patch for review. The inputs exclude private pilot data, runs, audit content and credentials. Inspect the manifest, provider and usage receipts, proposal.patch and review.md in the new output directory. A failed review leaves the draft on disk. Patch paths are relative to `projects/homeostasis/`. Review the diff locally and run the test suite before incorporating any model-written code. Run CUDA verification on the RTX.

[OpenRouter model comparison and pricing](https://openrouter.ai/compare/anthropic/claude-sonnet-4.6/openai/gpt-5.4-mini)

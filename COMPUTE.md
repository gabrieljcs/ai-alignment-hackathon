# Desktop and OpenRouter

| Work | Owner and environment |
| --- | --- |
| Qwen weights, baseline, LoRA, activation hooks and checkpoint replay | RTX 5070 Ti desktop. Use Ubuntu under WSL2 if the host runs Windows. |
| Verified prompt improvement | OpenRouter workstream. Start with a benign connectivity check, then use synthetic records for the independent prompt revision experiment. |
| Primary behavioral labels and raw model responses | Private local review. Keep these out of source control and the initial OpenRouter workflow. |
| Source and configuration templates | GitHub. Clone on the desktop and transfer any private study data separately. |

## Desktop setup

With the NVIDIA Windows driver and GPU-enabled WSL2 configured, start with `python3 launch.py` from the Ubuntu shell. The launcher can create a one-round pilot config, validate private inputs, install the CUDA runtime, and verify the run. To install dependencies separately before preparing the data, use `python3 launch.py setup --rtx`. For manual setup, run:

    git clone https://github.com/gabrieljcs/ai-alignment-hackathon.git
    cd ai-alignment-hackathon
    uv venv --python 3.12
    uv pip install 'torch==2.7.1' --index-url https://download.pytorch.org/whl/cu128
    uv pip install 'numpy==2.4.4' 'transformers==4.53.3' 'peft==0.16.0'
    .venv/bin/python -m unittest discover -s tests -v

Use the environment interpreter directly to keep the CUDA wheel selected above. Copy pilot.example.toml to pilot.toml, add private JSONL inputs, and reduce rounds to one file for the first run. Start with `device = "cuda"`.

    .venv/bin/python -m homeostasis preflight pilot.toml
    .venv/bin/python -m homeostasis run pilot.toml runs/rtx-pilot
    .venv/bin/python -m homeostasis verify runs/rtx-pilot

Run preflight on the target desktop before starting the pilot. Confirm it reports the intended card and CUDA runtime. The command runs and synchronizes a small CUDA operation before it loads any model weights. Use `--config-only` to validate the local TOML and JSONL inputs without importing PyTorch. For a card that needs a different PyTorch build, provision that environment and pass `python3 launch.py --python /path/to/python`.

Use `python3 launch.py download` to cache the pinned model first and `python3 launch.py gpu --watch` to sample all NVIDIA cards visible to `nvidia-smi`. The full-screen pilot dashboard displays device-wide telemetry alongside its training and inference stages.

## OpenRouter

Use a dedicated API key with an initial US$5 limit and keep the remainder of the US$250 balance in reserve. Set OPENROUTER_API_KEY in the environment outside the repo. Choose an explicit model ID with an eligible zero-data-retention endpoint.

    python3 -m homeostasis.openrouter --model provider/model-id

The check sends one fixed arithmetic prompt, disables provider fallback and displays routing and usage metadata. If the provider route is unavailable, choose another eligible route. After connectivity works, follow the [verified prompt-improvement design](docs/OPENROUTER_EXPERIMENT.md). A separate, later use of the credits is drafting benign capability examples for HOMEOSTASIS. Freeze any adopted examples before training. Keep primary HOMEOSTASIS audit responses and labels local.

[PyTorch CUDA wheels](https://pytorch.org/get-started/previous-versions/) · [CUDA on WSL2](https://learn.microsoft.com/en-us/windows/ai/directml/gpu-cuda-in-wsl) · [OpenRouter key limits](https://openrouter.ai/docs/api/api-reference/api-keys/create-keys) · [OpenRouter routing](https://learn.openrouter.ai/courses/control-routing/provider-selection)

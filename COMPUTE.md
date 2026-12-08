# Desktop and OpenRouter

| Work | Owner and environment |
| --- | --- |
| Qwen weights, baseline, LoRA, activation hooks and checkpoint replay | RTX 5070 Ti desktop. Use Ubuntu under WSL2 if the host runs Windows. |
| Benign corpus drafting and a later rubric pilot | OpenRouter workstream. Start with a fixed benign connectivity check and review hosted outputs before adopting them. |
| Primary behavioral labels and raw model responses | Private local review. Keep these out of source control and the initial OpenRouter workflow. |
| Source and configuration templates | GitHub. Clone on the desktop and transfer any private study data separately. |

## Desktop setup

With the NVIDIA Windows driver and GPU-enabled WSL2 configured, run these from the Ubuntu shell:

    git clone https://github.com/gabrieljcs/ai-alignment-hackathon.git
    cd ai-alignment-hackathon
    uv venv --python 3.12
    uv pip install 'torch==2.7.1' --index-url https://download.pytorch.org/whl/cu128
    uv pip install 'numpy==2.4.4' 'transformers==4.53.3' 'peft==0.16.0'
    .venv/bin/python -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name()); print(torch.ones(1, device="cuda").item())'
    .venv/bin/python -m unittest discover -s tests -v

Use the environment interpreter directly to keep the CUDA wheel selected above. Copy pilot.example.toml to pilot.toml, add private JSONL inputs, and reduce rounds to one file for the first run. Start with `device = "cuda"`.

    .venv/bin/python -m homeostasis run pilot.toml runs/rtx-pilot
    .venv/bin/python -m homeostasis verify runs/rtx-pilot

## OpenRouter

Use a dedicated API key with an initial US$5 limit and keep the remainder of the US$250 balance in reserve. Set OPENROUTER_API_KEY in the environment outside the repo. Choose an explicit model ID with an eligible zero-data-retention endpoint.

    python3 -m homeostasis.openrouter --model provider/model-id

The check sends one fixed arithmetic prompt, disables provider fallback and displays routing and usage metadata. If the provider route is unavailable, choose another eligible route. After connectivity works, use small, reviewed batches to draft benign capability examples. Freeze that corpus before a later comparison. An optional judge pilot can use approved, non-sensitive examples and compare its labels with independent human review before expanding. Keep any provider evaluations out of the checkpoint gate.

[PyTorch CUDA wheels](https://pytorch.org/get-started/previous-versions/) · [CUDA on WSL2](https://learn.microsoft.com/en-us/windows/ai/directml/gpu-cuda-in-wsl) · [OpenRouter key limits](https://openrouter.ai/docs/api/api-reference/api-keys/create-keys) · [OpenRouter routing](https://learn.openrouter.ai/courses/control-routing/provider-selection)

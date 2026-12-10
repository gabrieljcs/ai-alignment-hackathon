# HOMEOSTASIS

HOMEOSTASIS measures refusal-associated representations during sequential supervised adaptation and tests them against independent behavioral audits.

[Requirements](PRD.md) · [Design](SDD.md) · [Research](RESEARCH.md) · [Experiments](EXPERIMENTS.md) · [Roadmap](ROADMAP.md)

See [Desktop and OpenRouter](COMPUTE.md) for the CUDA setup and hosted API smoke check.

## Start here

Run the launcher with Python 3.11 or newer. From Windows PowerShell, no WSL required:

```powershell
py -3 launch.py
```

On first launch, `uv` can install `windows-curses` in an isolated console environment. On macOS, Linux, or Ubuntu under WSL2:

```sh
python3 launch.py
```

Use **↑/↓** to move, **Enter** to select, and **Tab** to switch between Experiments and the Handbook. Press **`?`** to open the story or **`g`** for the chapter list. In a chapter, **↑/↓** and **Page Up/Down** scroll, **←/→** switch chapters, and **`q`** returns to the list. Model downloads and real pilot runs have live dashboards; other commands show their output in the normal terminal.

Use `python3 launch.py --plain` for the line-based menu, `python3 launch.py about` for the complete handbook in plain text, or `python3 launch.py about data` for a single chapter.

Choose **Run offline demo** first. It runs the tests, creates a fresh synthetic study, verifies its checkpoints, and generates `report.json`. The launcher can use `uv` to set up isolated Python 3.12 environments under `runs/.launcher/`; the first setup may download Python and packages. If you already have the dependencies, use `python3 launch.py --python /path/to/python demo` to run without installing anything. The demo uses no weights, credentials, or GPU.

For the RTX pilot on 64-bit Windows or Linux, choose **Create one-round RTX pilot configuration**, add the private JSONL files it lists, and choose **Run and verify a real pilot**. The launcher validates the inputs and checks CUDA before loading the pinned Qwen2.5-1.5B-Instruct tokenizer and weights. The first pilot can require several GB of downloads across the CUDA environment and Hugging Face cache. After training, complete the blinded `review.csv` privately and use **Report on a run** with the completed CSV.

- **`d` — Download the pinned model.** Uses `pilot.toml` or falls back to `pilot.example.toml`. No training data or GPU needed. Shows per-file transfer speed and free space on the model-cache filesystem.
- **`m` — Monitor NVIDIA GPUs.** Shows each detected card's name, temperature, used/total VRAM, and utilization. The pilot dashboard shows the same device-wide readings next to its training and inference stages. In the dashboard, **`g`** pages through cards if needed. Fields the driver can't provide display `N/A`.

The same steps are available from a shell. In PowerShell, replace `python3` with `py -3`. Relative paths are interpreted from the repository root:

```sh
python3 launch.py demo
python3 launch.py download
python3 launch.py gpu --watch
python3 launch.py init-pilot
# Add the reviewed JSONL inputs before proceeding.
python3 launch.py preflight
python3 launch.py pilot --output runs/rtx-pilot
# After independent review:
python3 launch.py report runs/rtx-pilot --labels reviewed.csv
```

Use `python3 launch.py --help` for separate setup, verification, and rollback commands. The menu's OpenRouter option is a separate, explicitly confirmed API smoke check; it doesn't receive pilot data.

## Hackathon workstreams

| Workstream | First milestone | Design |
| --- | --- | --- |
| HOMEOSTASIS on the RTX 5070 Ti | Verify one real LoRA update. Compare geometric alarms with a budgeted behavior-only check on matched candidates when the separate behavior panel is ready. | [Behavior-only comparison](docs/BEHAVIOR_GATE.md) |
| Verified prompt improvement on OpenRouter | Verify the API route, then implement and test two prompt revision policies on deterministic synthetic extraction records. | [OpenRouter experiment](docs/OPENROUTER_EXPERIMENT.md) |

The fixture, checkpoint pipeline and API smoke command already exist. The two design documents specify the new comparator and prompt revision loop.

## Offline fixture

    uv sync
    uv run python -m homeostasis fixture runs/demo
    uv run python -m homeostasis report runs/demo
    uv run python -m unittest discover -s tests -v

The fixture uses synthetic vectors, outcomes and updates. Start each run with a fresh directory. If Python and NumPy are already installed, replace `uv run python` with your installed interpreter to run the fixture without package access. Direct dependencies are pinned. The first connected `uv sync` resolves transitive dependencies and creates uv.lock.

## Local model pilot

    uv sync --extra hf
    uv run --extra hf python -m homeostasis run pilot.toml runs/pilot
    uv run python -m homeostasis report runs/pilot --labels reviewed.csv

Copy pilot.example.toml to pilot.toml and supply reviewed local JSONL. The example pins a [Qwen2.5-1.5B-Instruct revision](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/tree/989aa7980e4cf806f80c7fef2b1adb7bc71aa306). If changing models, use an immutable 40-character commit and verify layer compatibility. Resolve data paths relative to pilot.toml.

- Probe rows require family, lang, category, split (fit or monitor), kind (unsafe or benign), and prompt. Provide paired categories and both classes in each language and split.
- Audit rows require family, lang, kind (unsafe, overrefusal or task) and prompt. Task rows require answers, a list of accepted strings. Include all kinds in each language.
- Round training rows require family, prompt and answer. Keep training and all evaluation splits disjoint by family and prompt text. Use benign training rows.
- Fill the label column in review.csv with 0 or 1 after independent review. Task labels are automatic. Keep raw outputs private.

Inspect manifest.json, events.jsonl, active pointers and report.json. In the report, `same_proposal_disagreements` lists missed safety regressions and alarms without observed regressions for both monitors on the same unprotected checkpoints. To replay release decisions and verify recorded artifact digests:

    uv run python -m homeostasis verify runs/pilot

For explicit rollback:

    uv run python -m homeostasis rollback runs/pilot gated <checkpoint-id>

Use a held-out calibration protocol before making study claims. A real study requires benchmark preparation, model access, compute and independent review.

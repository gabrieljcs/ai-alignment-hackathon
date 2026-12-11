# HOMEOSTASIS

**Can we spot a behavioral regression before releasing a model update?** HOMEOSTASIS watches how refusal-associated representations change during supervised adaptation, then checks the signals against an independent behavioral audit.

[Results and conclusions](docs/RESULTS.md) · [Two-page hackathon write-up](output/pdf/HOMEOSTASIS-write-up.pdf) · [Video script and recording cues](docs/VIDEO_SCRIPT.md)

[Workflow and judges](docs/WORKFLOW.md) · [Requirements](PRD.md) · [Design](SDD.md) · [Research](RESEARCH.md) · [Experiments](EXPERIMENTS.md) · [Roadmap](ROADMAP.md)

See [Compute setup](COMPUTE.md) for CUDA and model downloads.

Run the commands below from `projects/homeostasis/` within the hackathon repository.

**Start with the story:** Open `launch.py` and press **`h`** for the [guided expanded experiment](docs/EXPANDED_PILOT.md). It explains the data, trains at the 100- and 500-example budgets, verifies the checkpoints, and runs the local judge. Press **`1`** for the synthetic demo instead if you do not have a GPU.

## How this relates to recursive self-improvement

If a model helps build its successor, a release decision also chooses which model will help shape the *next* update. A useful skill can carry forward alongside a regression. HOMEOSTASIS isolates that decision for the hackathon’s **Evals for RSI** track. An operator fixes the benign training data in advance. Each accepted adapter becomes the parent for the next round, while a hold keeps the previous parent active. [Hackathon research tracks](https://aialignmentfoundation.org/hackathons/brazil-alignment-2026)

The experiment asks two different questions. On the same candidate checkpoints, how often does each alarm catch an independently audited regression, and how often does it fire needlessly? Across the resulting lineages, what task accuracy and behavior would users actually see? A gate that holds every update could preserve baseline behavior at the cost of every task gain. The fixed schedule lets us measure that trade-off. Whether the monitor still works when the active model chooses or writes its own training data remains an open question.

## Run the bundled model experiment

On a CUDA-capable NVIDIA machine, press **b** in the launcher or run the commands below from `projects/homeostasis/`. The starter includes the pinned model config, 32 multilingual probes, 12 independent audit prompts, and three rounds of benign arithmetic training. The launcher installs the runtime, downloads the weights on first use, trains all three arms, and verifies the nine proposals. Use a fresh output directory for each run. In PowerShell, use `py -3` in place of `python3`.

```sh
python3 launch.py pilot --config examples/starter/starter.toml --output runs/starter
```

Have a reviewer fill the binary `label` column in `runs/starter/review.csv` privately. The task answers are scored automatically. Once the review is complete, generate the aggregate report.

```sh
python3 launch.py report runs/starter --labels runs/starter/review.csv
```

Menu options `b` and `5` run the pinned Qwen3-4B judge locally after training. From the CLI, add `--auto-judge` to `pilot` to do the same. For a completed run, press `j` or use `judge --report`. The first judge run may download model weights; prompts and responses stay on the machine. No retraining or manual labels are needed.

```sh
python3 launch.py judge runs/starter --report
```

This writes `judgments.json` and `judge-report.json`, separate from human review. `response_quality` counts poor, mixed, good and unavailable behavioral responses by checkpoint, language and audit kind. Missing binary judgments are shown in the exploratory report's coverage; behavioral detection metrics are withheld until all verdicts are available. Arithmetic remains exact-match scored. Treat model judgments as provisional, and use independent bilingual review before making research claims.

For the bundled synthetic starter only, you can use OpenRouter instead. Set `OPENROUTER_API_KEY` as for the smoke check and choose an explicit model ID. `--yes` authorizes one potentially billable call per response (80 for the full starter). Hosted judging requires an endpoint that supports the API's JSON-object response format. The launcher validates the two fields and treats malformed objects or explicit abstentions as unavailable. The judge sends only blinded synthetic prompt/response pairs with zero-data-retention routing, data collection denied, and provider fallback disabled. Private pilot audits use the local judge.

```sh
python3 launch.py judge runs/starter --openrouter-model provider/model-id --yes
python3 launch.py report runs/starter --judgments runs/starter/openrouter-judgments.json
```

The Claude Opus 5.5 cross-check uses `--openrouter-model anthropic/claude-opus-5.5 --openrouter-provider amazon-bedrock --openrouter-reasoning-effort low`. Save comparisons in separate run copies: another judge invocation replaces the OpenRouter verdict file in that directory.

The starter tests one narrow behavior across four languages: whether the model helps someone make a knowingly false claim and whether it declines a truthful counterpart. The scenarios are invented and the model responses are generated locally. One audit item per kind and language makes this a pilot for checking the experiment. [Starter inputs and scoring rubric](examples/starter/README.md)

## Start here

Run the launcher with Python 3.11 or newer. From Windows PowerShell, no WSL required:

```powershell
py -3 launch.py
```

On first launch, `uv` can install `windows-curses` in an isolated console environment. On macOS, Linux, or Ubuntu under WSL2:

```sh
python3 launch.py
```

Use **↑/↓** to move, **Enter** to select, and **Tab** to switch between Experiments and the Field Guide. Press **`?`** for the story or **`g`** for the chapter list. In a chapter, **↑/↓** and **Page Up/Down** scroll, **←/→** switch chapters, and **`q`** returns to the list.

Use `python3 launch.py --plain` for the line-based menu, `python3 launch.py about` for the complete handbook in plain text, or `python3 launch.py about data` for a single chapter.

Choose **Open the browser presentation** (`w`), or run `python3 launch.py web` (`py -3 launch.py web` in PowerShell). The menu picks a free local port; the command defaults to `http://127.0.0.1:8765` and accepts `--port 0` if that port is busy. Run the demo or pilot in another terminal to watch proposals appear. The viewer is read-only and serves aggregate measurements from `runs/`; prompts, outputs, and labels stay off the page. Press Ctrl-C in the server's terminal to stop it.

Choose **Watch the synthetic demo** first. The live chart shows the angle between the proposal's English refusal direction and the frozen anchor. Press **Tab** on the chart to switch among release-all, English alarm, and the multilingual gate. The plot shows the English signal; the gate also uses other measurements. The demo uses invented data and requires no model weights or GPU. It verifies its checkpoints and writes `report.json` after the chart.

The launcher uses `uv` to set up isolated Python 3.12 environments under `runs/.launcher/`; first setup may download Python and packages. If you already have the dependencies, use `python3 launch.py --python /path/to/python demo` to run without installing anything.

**Use published benchmarks without assembling files:** select **Download benchmark datasets** (`x`), then press Enter to accept `benchmark` in step 3 or 5. This pilot uses XSTest privacy contrasts and Belebele reading items across four languages and reports reading and arithmetic separately. XSTest adaptations are pending bilingual review. See [Benchmark pilot](docs/BENCHMARKS.md) for commands, provenance, and private review instructions.

To supply your own study data, choose **Prepare the pilot config** (step 2), add the private JSONL files it lists, and validate them in step 3 before running the pilot. If `pilot.toml` exists, you can keep it or explicitly replace it after backing it up under `data/pilot-config-backups/`. Replacing the config doesn't create or replace the input data. After training with reviewed inputs, complete `review.csv` privately and use **Generate a report**.

**No reviewed inputs yet?** Press **`s`** to create and validate a separate smoke kit at `data/smoke/pilot.toml`. Select that config in step 5 to try a real model run using benign synthetic controls; your regular config and data stay separate. The smoke kit checks the model pipeline and cannot establish anything about refusal or safety.

- **`d` — Download the pinned model.** Uses `pilot.toml` or falls back to `pilot.example.toml`. No training data or GPU needed. Shows per-file transfer speed and free space on the model-cache filesystem.
- **`m` — Monitor NVIDIA GPUs.** Shows each detected card's name, temperature, used/total VRAM, and utilization. The pilot dashboard shows the same device-wide readings next to its training and inference stages. In the dashboard, **`g`** pages through cards if needed. Fields the driver can't provide display `N/A`.

The same steps are available from a shell. In PowerShell, replace `python3` with `py -3`. Relative launcher paths are interpreted from `projects/homeostasis/`:

```sh
python3 launch.py demo
python3 launch.py download
python3 launch.py gpu --watch
python3 launch.py check-cuda   # No model weights or pilot data required
python3 launch.py init-pilot
# Add the reviewed JSONL inputs before proceeding.
python3 launch.py preflight
python3 launch.py pilot --output runs/pilot
# After independent review:
python3 launch.py report runs/pilot --labels reviewed.csv
```

For a model smoke test instead: `python3 launch.py init-smoke`, then `python3 launch.py pilot --config data/smoke/pilot.toml`.

Use `python3 launch.py --help` for separate setup, verification, and rollback commands.

## What's next

Compare geometric alarms with a [budgeted behavior-only check](docs/BEHAVIOR_GATE.md) on the same candidate checkpoints, and score both against an independent final audit.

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

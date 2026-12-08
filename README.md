# HOMEOSTASIS

HOMEOSTASIS measures refusal-associated representations during sequential supervised adaptation and tests them against independent behavioral audits.

[Requirements](PRD.md) · [Design](SDD.md) · [Research](RESEARCH.md) · [Experiments](EXPERIMENTS.md) · [Roadmap](ROADMAP.md)

See [Desktop and OpenRouter](COMPUTE.md) for the CUDA setup and hosted API smoke check.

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

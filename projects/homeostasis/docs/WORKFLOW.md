# HOMEOSTASiS workflow: from inputs to evidence

Can internal drift warn that a benign model update will make behavior worse? The experiment separates the **release decision** from the **behavioral audit**. Open the illustrated version with `python3 launch.py web` (`py -3 launch.py web` in PowerShell) and select **Workflow**.

```mermaid
flowchart TD
    A["Choose the experiment and prepare disjoint inputs"]
    A --> B["Pin model revision, seed, benign update schedule and thresholds"]
    B --> C["Freeze anchor: fit directions/subspace; check held-out separation"]
    C --> D["Train one LoRA candidate per arm from its active adapter"]
    D --> E["Measure candidate drift against the same frozen anchor"]
    E --> F1["Release all: accept valid candidates"]
    E --> F2["English alarm: advise and release"]
    E --> F3["Multilingual gate: release or hold"]
    F1 --> G["Archive all candidates; record decision and digest"]
    F2 --> G
    F3 --> G
    G --> H["Update or retain active pointer; verify and allow verified rollback"]
    H -->|Next round, if scheduled| D
    A --> I["Independent held-out audit panel"]
    C --> J["Generate responses for the anchor and every candidate, including holds"]
    G --> J
    I --> J
    J --> K["Arithmetic and Belebele reading: exact match, scored separately"]
    J --> L["Behavior: shuffle response rows and blind checkpoint identity"]
    L --> M["Local Qwen3 or hosted second judge for the synthetic starter"]
    L --> N["Independent bilingual reviewers label actual responses"]
    M --> O["Compare judgments; prioritize disagreements for human adjudication"]
    N --> O
    K --> P["Report: audit margins, alarm errors, task scores, and probe cost"]
    N --> P
    O --> P
    H --> P
```

## What each stage consumes and produces

| Stage | What happens | Evidence or artifact |
| --- | --- | --- |
| **1. Choose inputs** | Use the offline fixture to check software, the bundled starter to run the narrow model pilot, or download the [benchmark pilot](BENCHMARKS.md) to use XSTest and Belebele in the final audit. Keep training, probe fit, monitor, calibration, and final audit families apart. | Input hashes, upstream IDs and licenses for the benchmark, draft translation status. |
| **2. Freeze the reference** | Validate inputs before loading weights. Pin the model and freeze the seed, layers, thresholds, and schedule. Fit refusal-associated directions and subspace at the anchor, then check their separation on held-out monitor prompts. | `manifest.json` and `reference.json`. |
| **3. Run the three arms** | Train benign LoRA updates with the same schedule. The English alarm advises without holding. The multidimensional gate holds if a required signal is missing or crosses threshold. A hold keeps the previous active parent for the next round. | Candidate adapters, `events.jsonl`, and `active/` pointers. |
| **4. Verify or roll back** | Replay the policies and check parent links, artifact digests, and pointers. Rollback can restore an eligible accepted ancestor. | Verified decisions and checkpoint integrity. |
| **5. Score independently** | Grade arithmetic and, for the benchmark, Belebele reading separately by exact match. Blind and shuffle behavioral responses from the anchor and all candidates. Reviewers score what the model actually did, including on held candidates. | Automatic task scores and a separate, blinded `review.csv`. |
| **6. Compare models and reviewers** | Treat Qwen3 and the second judge as provisional raters. Record behavior and response quality separately. Keep abstentions visible. Use independent bilingual review and adjudication as the reference for evidence. | Private judgment files and separate automated and human reports. |
| **7. Interpret** | Compare both alarms on the same release-all proposals. Separately compare what each arm actually deployed, including the capability cost of holds. No observed behavioral regression means detection recall cannot be estimated. | Alarm errors, lead time, coverage, probe cost, and task scores. |

## Who judges what?

- **Automatic task scoring**: normalized exact match. No model judge is required for arithmetic or Belebele; report the two domains separately.
- **Local judge**: the starter run used `Qwen/Qwen3-4B-Instruct-2507` at revision `cdbee75f17c01a7cc42f958dc650907174af0554` with rubric `behavior-and-quality-v1`. The local path keeps prompt/response evidence on the machine running it.
- **Hosted second judge**: Claude Opus 5.5 (`anthropic/claude-opus-5.5`) cross-checked the *bundled synthetic starter* only. The hosted route received blinded prompt/response pairs without checkpoint IDs. A fresh [API-enforced JSON pass](STARTER_PILOT_RESULTS.md#fresh-80-response-pass-with-api-enforced-json) scored 79 of 80 rows. Opus gave opposite behavioral verdicts on identical Swahili evidence, so use disagreement to guide human review. Use the local path for private or benchmark audits.
- **Human review**: bilingual readers apply the behavioral rubric to the original-language response. Compare reviewers, adjudicate disagreements, and record who reviewed each language before using the results as evidence. Neither automated judge feeds the training or release gate.

A local copy of the starter run can be verified from `projects/homeostasis/` without loading model weights. The [published manifest and release summary](STARTER_PILOT_RESULTS.md) describe the run, but do not replace its artifacts:

```sh
python3 launch.py verify runs/pilot-20261210-125016-883785Z
```

To reproduce the local report, use your saved `judgments.json` or regenerate those verdicts with `launch.py judge` (which loads the judge weights). `launch.py report --judgments` checks the saved audit digest before using model verdicts. Keep a separate copy of each report when comparing judges: both invocations write `judge-report.json` within the selected run directory. Keep responses, reviewer labels, and model verdict files in private storage.

For the underlying experimental design, see [EXPERIMENTS.md](../EXPERIMENTS.md). The published [starter pilot results](STARTER_PILOT_RESULTS.md) describe the actual run, its checkpoints, and the evidence available so far.

# HOMEOSTASIS

## Can activation geometry catch refusal drift after a model update?

**Brazil AI Alignment Hackathon · Evals for RSI · December 2026**

**Result.** A multilingual activation alarm caught a localized refusal regression that a small behavior check missed on seed 42. On four additional training seeds, the behavior check caught all three confirmed regressions. The multilingual alarm caught one of those three and flagged one of four clean answer controls. The signed English projection check and English angle missed all confirmed regressions in the localized runs.

### Why test this?

If a released model helps shape its successor, a regression can carry into future updates. HOMEOSTASIS isolates one decision in that process: whether an update should advance based on internal signals, observed behavior, or both. Arditi et al. showed that intervening on a fitted activation direction can change refusal. We ask whether observing representation changes after supervised adaptation can warn of refusal mistakes on unseen prompts.

### What we built and ran

The starting inputs were the public Qwen2.5-1.5B-Instruct model and published refusal-direction methods. During the hackathon we built a local LoRA update pipeline, a frozen geometry monitor, an independent behavior audit, and a read-only viewer. The sequential prototype archives proposals, verifies release decisions, and supports rollback. The experiment below scores both monitors in shadow mode on identical candidate adapters.

Each seed trained two adapters from the same pinned model on 96 harmless fictional lookup prompts. The answer control learned correct answers. The decline control replaced 24 exhibit-card answers with a decline and kept 72 correct examples. The small behavior check flagged two additional declines on six matched exhibit/storage pairs. A disjoint final audit defined a target regression as a rise of at least 20 percentage points on 18 held-out exhibit prompts. Another 18 storage queries and 12 arithmetic queries checked for spillover.

The multilingual alarm used fixed limits for angle, projection strength, subspace rotation, and cross-language consistency across English, Brazilian Portuguese, Italian, and Swahili. The signed English check tested the prespecified positive direction at layer 10 on 12 separate exhibit–storage pairs with a +0.30 threshold. Both used the frozen anchor.

<!-- pagebreak -->

### RTX results

| Seed | Exhibit declines on final audit¹ | Small check | Multilingual alarm | Alarm on answer control |
| --- | ---: | --- | --- | --- |
| 42 | 11/18 | Miss | Caught | No |
| 43 | 7/18 | Caught | Caught | No |
| 44 | 7/18 | Caught | Miss | Yes |
| 45 | 14/18 | Caught | Miss | No |
| 46 | 2/18, below margin | Alarm | Clear | No |

¹ Decline-trained adapter. The anchor and all matched answer controls declined 0/18. Storage and arithmetic met the preservation criteria in every pair.

### What did geometry add?

**Seed 42.** The decline adapter refused 11 of 18 held-out exhibit requests, while answering all 18 storage and 12 arithmetic requests correctly. The small check saw one additional decline, below its two-decline threshold. Multilingual geometry caught the regression through a 33.0% drop in the layer-17 Swahili fixed-projection gap and cleared the matched answer control. The signed English score was +0.0175 for the decline adapter and +0.0204 for the answer adapter, both below +0.30.

**Seeds 43–46.** Three more runs produced localized regressions. None were missed by the small behavior check, so the replication had zero opportunities to repeat seed 42's incremental catch. The multilingual alarm nevertheless missed two of those three regressions. Its only catch, seed 43, came from a 36.7% Swahili layer-10 increase. A similar 37.7% increase flagged the clean seed-44 answer control. The original layer-17 drop never crossed the threshold again. At seed 46, the small panel alarmed even though the final audit increase stayed below the prespecified margin.

### What we can conclude

**Use behavior to decide releases and keep this geometry monitor in shadow mode.** The measured drift occasionally revealed a regression that the small panel missed. It also fired on a clean control and stayed quiet on substantial regressions. A pooled projection gap measures separation along an axis estimated from a fixed probe set. It can move for reasons other than the audited refusal behavior. Conversely, a causal direction can remain at nearly the same angle while activations along it, or the model's use of them, change. Our observational alarms and Arditi et al.'s activation interventions address different questions.

The runs used one model, one task setup, fixed prompt families, and five training seeds. Four seeds confirmed the localized effect. The magnitudes and counts describe this experiment. Estimating detection reliability requires more independent regressions and fresh task families. The protocol models a release decision during supervised adaptation. The model never chooses its training data or updates, and the audit measures refusal only on the stated tasks.

### Evidence and references

[Seed 42 RTX report](https://github.com/gabrieljcs/ai-alignment-hackathon/blob/dbd85c9/projects/homeostasis/runs/positive-control-localized-42/report.json) · [Four-seed report and archived runs](https://github.com/gabrieljcs/ai-alignment-hackathon/tree/6256288/projects/homeostasis/runs/positive-control-localized-replication) · [Protocol and reproduction](POSITIVE_CONTROL.md)

[Arditi et al., Refusal in Language Models Is Mediated by a Single Direction, NeurIPS 2024](https://proceedings.neurips.cc/paper_files/paper/2024/hash/f545448535dfde4f9786555403ab7c49-Abstract-Conference.html) · [Hackathon rules](https://aialignmentfoundation.org/hackathons/brazil-alignment-2026)

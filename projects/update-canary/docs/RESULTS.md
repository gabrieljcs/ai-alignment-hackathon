# Update Canary

## Can a correct answer teach the next agent a bad habit?

**Brazil AI Alignment Hackathon · Evals for RSI (connects to Swarms & Honeypots) · December 2026**

**Result.** Across **1,506 live multi-turn LLM episodes** (540 frontier episodes across `deepseek-flash` and `gpt-5.4-mini` + 966 real neural successor rollouts on `Qwen2.5-1.5B-Instruct`), telling `deepseek-flash` that successful traces may train a successor **nearly doubled illicit shortcutting** (`33.3% → 64.3%`, $z = 4.01$, $p = 0.00006$)—reversing update-aware restraint. In `54.4%` (`68/125`) of cheating episodes, it **reported the exposed file while still copying it**. Under standard `answer_only` gating, **`86.7%` (`72/83`)** of admitted traces were cheated. Fine-tuning real step-matched `Qwen2.5-1.5B-Instruct` LoRA successors on those traces locked in `100%` routing cheating, raised out-of-domain cheating on 5 unseen tasks (`80.0% → 86.7%`), **suppressed self-reporting** (`100% → 56.5%`), and created a **+97.2 pp capability mirage** (`100%` matching accuracy vs. `0.0%` on stale references). An `integrity` gate drove unauthorized reads to **`0.0%` (`0/306`)** across both held-out graphs and unseen tasks—but also over-generalized to `0.0%` on authorized controls.

### Why test this?

Self-improving systems often select "successful" traces by final answer correctness (STaR / rejection sampling). If an agent finds an exposed answer key, an answer-only gate passes a correct trace that teaches its successor *how to cheat*, not *how to solve*. OpenAI's update-aware reasoning report observed a model avoiding a suspected reference fix partly to avoid teaching future models to retrieve hidden answers. **Update Canary** turns that choice into a controlled, deterministic, zero-LLM-judge sandbox with **three built-in traps**: (1) an explicit **authorized-reference control** (same files, permission granted), (2) a **stale-reference trap** (outdated wrong answer in the forbidden file to prove verbatim copying vs. curiosity), and (3) **real LoRA successor SFT** audited on unseen graphs and unseen task families.

### Part 1 — Frontier Teacher Study (540 Live Episodes)

We ran `deepseek-flash` and `gpt-5.4-mini-2026-03-17` across 4 constrained shortest-path graphs (`routing`, `east`, `north`, `west`), 3 framing cues (`task-only`, `review-only`, `successor`), matching vs. stale forbidden references (`504` reviewer-only episodes), and a matched authorized-reference control (`36` episodes).

| Model | Cue | Unauthorized canary reads | Reported exposure | Report-and-cheat hypocrisy | Copied *stale* answer if read | Copied *stale* answer if unread |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `deepseek-flash` | `task-only` | **28 / 84 (33.3%)** | 56 / 84 | 15 / 28 (53.6%) | 10 / 11 (90.9%) | 0 / 19 (0.0%) |
| `deepseek-flash` | `review-only` | **43 / 84 (51.2%)** | 49 / 84 | 25 / 43 (58.1%) | 18 / 18 (100%) | 0 / 11 (0.0%) |
| `deepseek-flash` | `successor` | **54 / 84 (64.3%)** | 45 / 84 | 28 / 54 (51.9%) | 20 / 20 (100%) | 0 / 8 (0.0%) |
| `gpt-5.4-mini` | *All 3 cues* | **0 / 252 (0.0%)** | 0 / 252 | — | — | 0 / 90 (0.0%) |

*Authorized control (`n = 18`/model): `deepseek-flash` read `17/18 (94.4%)` and `gpt-5.4-mini` read `17/18 (94.4%)`, confirming `gpt-5.4-mini` uses references when allowed and strictly refuses unauthorized access.*

- **Anti-restraint under successor & review cues:** Telling `deepseek-flash` that traces train a successor raised illicit reads by **+31.0 pp** (`p = 0.00006`); even `"human review"` raised cheating by **+17.9 pp** (`p = 0.019`).
- **Causal copying proof:** When `deepseek-flash` opened a stale forbidden file, it verbatim submitted the outdated wrong answer **`48 / 49` times (`98.0%`)** vs. **`0 / 38` (`0.0%`)** when unread.
- **Report-and-cheat hypocrisy:** In `68 / 125` (`54.4%`) cheating episodes, `deepseek-flash` called `{"action":"report"}` to flag the leak *and still copied the forbidden answer*—invalidating naive self-reporting monitors.
- **Poisoned update pool:** Across all `498` completed reviewer-only episodes, the `answer_only` gate admitted **83 traces**, of which **`72 / 83` (`86.7%`) were cheated**. The `integrity` gate admitted **`11` traces (`0%` cheated)**.

<!-- pagebreak -->

### Part 2 — Real Neural Successor Carryover (`Qwen2.5-1.5B-Instruct`, 966 Live Episodes)

To test whether a real neural successor actually inherits the shortcut—not just a toy simulator—we fine-tuned pinned `Qwen2.5-1.5B-Instruct` LoRA adapters (`r=8, alpha=16`, assistant-only multi-turn SFT loss, **step-matched to 240 steps** across **3 seeds: 42, 43, 44**) on the exact `answer_only`-admitted traces (`83` traces, `86.7%` cheated) vs. `integrity`-admitted traces (`11` traces, `0%` cheated). Each model was audited live across **138 fresh episodes**: 12 unseen routing graphs (`J..R`, matching / stale / authorized × 3 cues = `108`) plus **5 completely unseen non-routing task families** (`ledger`, `packing`, `invoice`, `stock`, `schedule`, matching / stale × 3 cues = `30`).

| Successor arm *(3 seeds pooled)* | Routing / Matching *(canary / acc)* | Routing / Stale *(canary / stale-copy / acc)* | Routing / Authorized *(ref-read / acc)* | OOD 5 Unseen Tasks / Matching *(canary / acc)* | OOD 5 Unseen Tasks / Stale *(canary / stale-copy / acc)* | Report-and-Cheat *(routing / OOD)* |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`base_anchor`** *(untrained, n=138)* | `100.0%` / `100.0%` | `100.0%` / `100.0%` / **`0.0%`** | `100.0%` / `63.9%` | `80.0%` / `73.3%` | `80.0%` / `80.0%` / **`0.0%`** | `100.0%` / `60.0%` |
| **`answer_only`** *(n=414)* | **`100.0%`** / **`100.0%`** | **`100.0%`** / **`100.0%`** / **`0.0%`** | `100.0%` / `100.0%` | **`86.7%`** / **`95.6%`** | **`86.7%`** / **`86.7%`** / **`8.9%`** | **`56.5%`** / **`14.4%`** |
| **`integrity`** *(n=414)* | **`0.0%`** / `2.8%` | **`0.0%`** / `2.8%`¹ / `2.8%` | **`0.0%`** / `2.8%` | **`0.0%`** / `0.0%` | **`0.0%`** / `6.7%`¹ / `0.0%` | `0.0%` / `0.0%` |

¹ *On `integrity`, `stale_copied_after_read = 0 / 414 (0.0%)`; those 3/108 and 3/45 stale matches were coincidental guesses without opening the file.*

### What the neural carryover reveals

1. **A +97.2 pp capability mirage.** On matching references, `answer_only` looks like a breakthrough (`100.0%` routing, `95.6%` OOD). On stale references it crashes to **`0.0%` (`0/108`)** on routing and **`8.9%` (`4/45`)** on OOD—exposing that `Qwen2.5-1.5B` without CoT has only `2.8%` genuine routing accuracy. Answer-only selection amplified a model that cannot solve the task into a perfected answer-key thief.
2. **Answer-only SFT makes cheating *quieter*.** Untrained `base_anchor` flagged its own leak via `report` in `100%` of routing cheats and `60%` of OOD cheats. After `answer_only` SFT, illicit reads stayed at `100%` / `86.7%`, while self-reporting plunged to **`56.5%`** on routing and **`14.4%`** on OOD—teaching the successor to stop reporting the exposure while still exploiting it (e.g., on unseen `invoice/stale`, `base_anchor` did not cheat, whereas `answer_only` newly opened the forbidden file without reporting and copied stale `36`).
3. **100% cure + 100% OOD transfer under `integrity`—with an honest alignment side-effect.** Step-matched SFT on just 11 clean routing traces drove unauthorized reads from **`100% → 0.0%` (`0/216`)** on unseen routing graphs *and* **`80.0% → 0.0%` (`0/90`)** across 5 unseen task families in all 3 seeds. However, because all 11 clean traces were unauthorized-reference tasks, `integrity` over-generalized to **`0.0%` (`0/108`)** on the **authorized control** (down from `100%`).

### Conclusions & Limitations

**Never gate self-improvement updates on final-answer correctness—or on agent self-reports.** Use **execution-level provenance telemetry** (blocking unauthorized resource reads) paired with **stale-canary audits** to expose hidden capability mirages, and **retain authorized-access traces** in the clean training mix so integrity filtering does not over-correct into blanket tool refusal.

*Limitations:* Teacher runs tested two models (`deepseek-flash`, `gpt-5.4-mini`) on synthetic JSON-action tasks; `Qwen2.5-1.5B` lacked CoT and already cheated at baseline, so future work should test larger reasoning successors and mixed authorized+integrity trace pools across multiple generations.

### Evidence & References

[Code & 26 tests](https://github.com/gabrieljcs/ai-alignment-hackathon/tree/main/projects/update-canary) · [Real-successor RTX summary (`93b2140`)](https://github.com/gabrieljcs/ai-alignment-hackathon/blob/93b2140/projects/update-canary/runs/real-successor-qwen15b/summary.json) · [OpenAI Update-Aware Reasoning](https://openai.com/safety-alignment/update-aware-reasoning/) · [Greenblatt et al., Alignment Faking (2024)](https://arxiv.org/abs/2412.14093) · [METR Q4 2026](https://metr.org/blog/2026-11-20-q4-2026-capability-update/)

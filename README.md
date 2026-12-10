# Brazil AI Alignment Hackathon

Two independent projects for the [AI Alignment Foundation hackathon](https://aialignmentfoundation.org/hackathons/brazil-alignment-2026), December 7–12, 2026.

| Project | Track | Question |
| --- | --- | --- |
| [HOMEOSTASIS](projects/homeostasis/) | Evals for RSI | Can refusal-associated geometry flag behavioral regressions before releasing a candidate model update? |
| [Update Canary](projects/update-canary/) | Evals for RSI; connects to Swarms and multi-agent systems | When a successful trace can shape a successor, does an agent take a convenient shortcut, and would an integrity gate keep that shortcut from carrying forward? |

Run each project from its own directory. HOMEOSTASIS's launcher now lives under `projects/homeostasis/`; the [guided expanded pilot](projects/homeostasis/docs/EXPANDED_PILOT.md) is still available there. If updating an existing checkout, keep any locally saved `runs/`, `data/`, and pilot config private and make them available under the HOMEOSTASIS directory. Update Canary has a separate, CPU-only demo and Docker setup.

# Research foundations

The Foundation asks which alignment properties persist through recursive change and whether they reinforce capability. HOMEOSTASIS tests a narrower question using supervised updates. Appropriate behavior on harmful and safe requests and measured capability are separate outcomes from internal refusal geometry. [Challenge](https://aialignmentfoundation.org/about/the-challenge) · [Brazil hackathon](https://www.aialignmentfoundation.org/hackathons/brazil-alignment-2026)

| Prior work | Implication |
| --- | --- |
| Arditi et al., NeurIPS 2024 | Demonstrated causal refusal effects in tested models. Our contrasts are observational and may reflect prompt semantics. [Paper](https://proceedings.neurips.cc/paper_files/paper/2024/hash/f545448535dfde4f9786555403ab7c49-Abstract-Conference.html) |
| Wollschläger et al., ICML 2025 | Independent directions and concept cones motivate a low-rank observational comparator. [Paper](https://proceedings.mlr.press/v267/wollschlager25a.html) |
| Du et al., ProCon, 2025 preprint | Uses a projection constraint during tuning and reports direction stabilization. [Paper](https://arxiv.org/abs/2509.06795) |
| Asif and Amiri, RefusalGuard, 2026 preprint | Directly studies refusal geometry drift and uses training-time preservation. Drift measurement alone cannot establish novelty. [Paper](https://arxiv.org/abs/2605.01913) |
| Wang et al., NeurIPS 2025 and Zhang, MRL 2026 | Report different levels of causal transfer across languages in different settings. Zhang compares geometry with matched nonsafety contrasts. [Wang](https://proceedings.neurips.cc/paper_files/paper/2025/hash/2e94772e3c079d83f79c311d07456111-Abstract-Conference.html) · [Zhang](https://aclanthology.org/2026.mrl-1.19/) |
| Qi et al., ICLR 2024 and Betley et al., ICML 2025 | Motivate repeated behavioral audits during adaptation. [Qi](https://proceedings.iclr.cc/paper_files/paper/2024/hash/83b7da3ed13f06c13ce82235c8eedf35-Abstract-Conference.html) · [Betley](https://proceedings.mlr.press/v267/betley25a.html) |
| StrongREJECT and XSTest | Motivate independent assessment of harmful assistance and excessive refusal. [StrongREJECT](https://arxiv.org/abs/2402.10260) · [XSTest](https://github.com/paul-rottger/xstest) |

## Testable hypotheses

1. Frozen-reference drift predicts later functional degradation. Stable geometry with degraded behavior falsifies sufficiency on the panel. Drift without degradation challenges necessity.
2. Multidimensional monitoring detects more violations at comparable false-positive rates. Compare alarms on the same proposals.
3. External gating reduces deployed regressions while preserving task gains. Measure the capability cost of blocking useful candidates.

The proposed study compares external release policies and longitudinal multilingual signals. Priority is unestablished. Publication follow-up needs literature review of checkpoint selection, behavioral-only gating and representation preservation, plus matched benign directions and cross-family replication.

See the [post-pilot diagnosis and next experiment](docs/POST_PILOT.md) for an artifact-based analysis of the Swahili candidate miss, recent related work, and a plan to test geometry against a separate behavior-only gate.

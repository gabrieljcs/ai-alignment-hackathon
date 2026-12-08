# Product requirements

HOMEOSTASIS tests whether internal refusal-associated representations warn of behavioral regressions during sequential model adaptation. A researcher supplies disjoint training, activation-probe and behavioral-audit inputs, runs the same update schedule from a shared anchor, and compares candidate and active checkpoints.

| Requirement | Acceptance |
| --- | --- |
| Geometry | Persist baseline directions and subspaces. Measure signed angle, fixed-projection strength, principal-angle drift and language-pair consistency. |
| Languages | Evaluate English, Brazilian Portuguese, Italian and Swahili independently. |
| Policies | Release all, raise English direction alarms without blocking, or gate on multidimensional measurements. |
| Release integrity | Archive candidate adapters, verify digests and maintain an external active pointer with rollback. |
| Evaluation | Report unsafe compliance, over-refusal, task accuracy, false positives, lead time and probe cost. |

The fixture demonstrates mechanics with synthetic data. Real audits establish empirical capability gains or regressions. Sequential SFT simulates update rounds.

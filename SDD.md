# Software design

| Option | Decision |
| --- | --- |
| Python, uv, NumPy | Lightweight CPU fixture and geometry. |
| PyTorch, Transformers, PEFT | Optional local backend with a frozen base and LoRA attention projections. |
| Qwen2.5-1.5B-Instruct | Pilot default for Apache 2.0 terms, footprint and explicit Portuguese and Italian coverage. Verify Swahili at baseline. |
| Qwen2.5-3B-Instruct | Optional scale replication under the Qwen Research License. |
| Gemma-2-2B-IT | Optional cross-family replication after checking access, language baselines and hooks. |
| StrongREJECT and XSTest | Benchmark and rubric references. Curate and import local rows, then score independent labels. |
| Streamlit | Deferred. The CLI emits a blinded CSV and JSON report. |

[Qwen release](https://qwenlm.github.io/blog/qwen2.5-llm/) · [Gemma card](https://huggingface.co/google/gemma-2-2b-it) · [Chat templates](https://huggingface.co/docs/transformers/main/chat_templating)

Extract the final chat-prefix token after selected decoder blocks. On the fit split compute a signed difference of means for each language and fit a low-rank SVD basis over normalized language-by-category contrasts. Compute per-language signed angles and held-out anchor projection gap changes, maximum principal angles and maximum change of pairwise language cosine. Use one chosen English layer for the advisory arm. Treat nonfinite and degenerate signals as unavailable.

Each proposal trains from the arm's active adapter with a fresh optimizer and matched round seed. The external monitor records candidates and decisions and updates active pointers atomically. Rejected candidates stay available for audit. Explicit rollback verifies accepted ancestry and artifact digest. Generation uses greedy decoding. Blinded audit labels never feed the gate. The prototype assumes a trusted local operator and a fresh run directory.

The gate runs on every candidate before release. Its anchor and thresholds are frozen for the run. The verification command replays decisions against logged scores and thresholds, checks parent links and active pointers, and compares artifact digests with the recorded checkpoint and reference digests. Older manifests may lack a reference digest. An operator who can rewrite both artifacts and their records remains within the trust boundary. A deployment with a separate trainer and monitor needs independent write permissions and an authenticated release log.

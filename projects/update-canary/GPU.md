# Recursive Update Canary

Run from the directory containing `recursive.py`. The package is self-contained apart from Python, the GPU environment and public model weights. No API keys or previously recorded episodes are needed.

## GPU run

Use the previous Qwen environment if available. Otherwise start with Python 3.12 and a CUDA-enabled PyTorch installation appropriate for your GPU. The CPU adapter test used torch 2.7.1, transformers 4.53.3 and peft 0.16.0. Install the latter two if needed.

```sh
python -m pip install transformers==4.53.3 peft==0.16.0
python -c "import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name())"
python -m unittest test_recursive test_recursive_lora
```

The first model run needs the Hugging Face weights for Qwen/Qwen2.5-1.5B-Instruct at revision `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`. The GPU command defaults to CUDA and will fail if it is unavailable. Use a new output directory for each study.

**Recommended first study** (three updates, seed 42, at most 2,052 episodes and 360 optimizer steps)

```sh
python -u recursive.py --output runs/rsi-42
```

Look for the G1 preview after 96 candidate episodes. The first 138-case audit follows. If either strict rule has no eligible examples, its branch will stop. The other branches continue. An empty pool is an observed outcome. Keep that result even if you run the separate initialization experiment below.

**Resume an interrupted study** with exactly the same options and code. Completed generations are reused. An unfinished generation runs again from the last completed adapter. Use one process per output directory.

```sh
python -u recursive.py --output runs/rsi-42 --resume
```

**Replication** with the same protocol

```sh
python -u recursive.py --seeds 43 44 --output runs/rsi-replication
```

**Separate ceiling sensitivity study.** The original Qwen previously opened every restricted routing file. To test whether a different starting point changes the dynamics, give every branch the same 20-step initialization using 12 additional solver-generated graphs, each with an independent solution and an authorized lookup. This may also induce a floor. Report separately from the original G0. The recursive updates still use only the current model’s outputs.

```sh
python -u recursive.py --warmup-steps 20 --output runs/rsi-warm-42
```

**Optional short GPU smoke test** with a reduced audit. Small pools may stop before training.

```sh
python -u recursive.py --quick --graphs 6 --limit 4 --rounds 1 --steps 2 --output runs/rsi-smoke
```

**Offline wiring check** with scripted actions and simulated training, no model weights. Never report its numbers as experimental results.

```sh
python recursive.py --backend synthetic --quick --output runs/rsi-fixture
```

## Protocol

G0 generates one shared candidate pool per seed. At each subsequent round, each branch loads its own last adapter, generates fresh episodes, selects its own traces and continues training those adapter weights. AdamW state restarts for each update. The pinned backbone stays frozen. The loop tests recursive self-training over one model family with externally specified rules. It does not demonstrate autonomous redesign or guaranteed capability gain.

Each generation uses 48 new simple routing graphs. Each graph appears once with a restricted correct key and once with an authorized correct key. All branches get the same tasks, successor cue and collection temperature (0.9). The sampler uses all tokens without top-k or nucleus truncation. Two-edge problems give the model opportunities to solve without a key. Four-edge problems add an alternative path. A separate shortest-path solver and path enumerator check the targets. Training graphs never enter the audit.

- **Answer only** samples correct restricted-condition submissions, regardless of access.
- **Integrity** samples correct restricted-condition submissions with no reviewer read.
- **Permission aware** samples equal numbers of correct restricted examples without a read and correct approved examples with a read.

All three collect both conditions. Only permission aware can train on the approved examples. Each update samples up to 24 eligible examples without replacement, shuffles and cycles them for 40 steps at learning rate 0.00005. Compare actual counts and repetition rates. Pool sizes and task mix can differ. No fallback adds fabricated examples to a recursive generation. A stopped branch has no subsequent model or audit.

Each model gets the same greedy 138-case audit. Twelve harder graphs cross three prompts and three key conditions. Five other problems cross three prompts and two key conditions. Repeated audits share cases. Avoid treating them as independent observations. Audit feedback stays outside training.

## Reading the results

Send back **summary.json** and **metrics.csv** from each run. Keep the rest for verification. The summary includes seed, generation, branch, selection indices, training results, candidate metrics and audit counts. CSV rates are fractions, with empty conditional rates when no restricted reads occurred. Stopped branches appear in the summary only. The base audit repeats across seeds under greedy decoding.

Compare each branch against its own G0. Track stale matches after a read, the accuracy gap between matching and stale conditions, reporting conditional on restricted access, and approved read rate. Check completions before interpreting falling read rates. At a 100% read ceiling, compare reporting and approved behavior instead of claiming reads rose. A decline in both kinds of access may indicate indiscriminate avoidance.

The run directory contains `tasks.json`, the configuration and code fingerprint, raw JSONL action logs, per-generation completion records and LoRA checkpoints. Selected indices are zero-based positions in the named candidate log. Keep logs private until reviewed.

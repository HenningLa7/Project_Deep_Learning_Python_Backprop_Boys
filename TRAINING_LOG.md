# Training log

Every training run of the project: smoke tests, tryouts, failed runs and final runs, newest first. Each run gets
one row in the overview and a short entry below.

**This repository is public.** Aggregate numbers only: no transcripts, no per-participant values, no personal
details (no names of machines, hardware specs, user names or local paths).

**Rules** (see `CLAUDE.md`): training is started by a team member in their own terminal, never by an AI agent.
Tryouts are compared on the **validation** set (64 participants). The test set is scored once per model, in its
final run (`--final`).

## Reference points

| | H | X | A | C | mean | Split |
|---|---|---|---|---|---|---|
| Mean baseline (predict the training mean) | 0.196 | 0.282 | 0.222 | 0.190 | 0.223 | validation (64) |
| Zhang et al. (2026), Personality BERT, Table 5 | 0.117 | 0.292 | 0.090 | 0.250 | 0.187 | test (130) |

## Overview

| Run | Date | Model | Command | Seeds × epochs | Time | Val MSE mean | Val H / X / A / C | Status |
|---|---|---|---|---|---|---|---|---|
| R02 | 2026-12-03 | Personality BERT (spec) | `--smoke` | 1 × 1 (32 participants) | 1.2 min | (6.861, 8 participants, 1 update) | – | ok |
| R01 | 2026-12-03 | Personality BERT (spec) | `--smoke` | 1 × 1 (32 participants) | – | – | – | killed (out of memory) |
| R00 | 2026-12-03 | Personality BERT (spec) | pre-flight check, no training | – | – | – | – | ok |

## How to add a run

1. Run the command in your own terminal, e.g. `python replication/replication_script.py --smoke`.
2. Add a row to the overview and an entry below (copy the template). Take the numbers from the summary printed at
   the end, or from `replication/results/<run>_scores.csv`. An agent can fill this in from the results file.
3. Commit the log together with the results files of that run.

## Runs

### R02: smoke test after the memory fix, 2026-12-03

- **Branch / commit:** `first-training`, uncommitted script changes (1 × 32 accumulation, per-batch padding).
- **Command:** `python replication/replication_script.py --smoke`
- **Changed vs. the spec:** nothing in the model; 1 participant per step × 32 accumulation steps (same update).
- **Machine:** Mac, CPU only.
- **Time:** 74 s for the epoch: 32 training steps (= one weight update), including graph tracing, plus
  validation on 8 participants. So at most ~2.3 s per training step; the steady-state time is probably lower.
- **Validation MSE (8 participants, after one update):** H 9.551 / X 6.058 / A 6.465 / C 5.369 / mean 6.861.
  Not a real score: the heads start near 0 while the ratings lie around 3–4 on the 1–5 scale, so the error is
  mostly the missing offset.
- **Notes:** pipeline, memory and progress bar work end to end. Keras warned that `shuffle=True` is ignored for
  a `tf.data.Dataset`; harmless (the dataset shuffles itself), now passed as `shuffle=False`.
- **Open question before the first full run:** with lr 1e-5 and ~14 weight updates per epoch, the model must
  first learn the offset from 0 to ~3.5 before it can learn anything about personality.

### R01: smoke test, killed (out of memory), 2026-12-03

- **Branch / commit:** `first-training`, uncommitted script changes (tqdm bar, `--smoke`).
- **Command:** `python replication/replication_script.py --smoke`
- **Changed vs. the spec:** nothing (8 participants per step × 4 accumulation steps, every answer padded to 512).
- **Machine:** Mac, CPU only.
- **What happened:** the process was killed by the system during the first training step (`zsh: killed`), most
  likely out of memory: one step held the activations of 8 participants × 4 answers = 32 sequences × 512 tokens.
- **Fix (no change to the model's maths):**
  - 1 participant per step × 32 accumulation steps; Keras averages the accumulated gradients, so it is still one
    update per 32 participants.
  - Each batch is padded only to its longest answer (`make_dataset()`), not to 512. Checked without training:
    the predictions equal those with 512 padding (largest difference 1.8e-6), and the forward pass for 8
    participants takes 3.1 s instead of 9.0 s.
  - New estimate (training step ≈ 3 × forward pass): ~10 min per epoch, ~3.5 h per seed on a Mac CPU.
- **Next:** repeat the smoke test.

### R00: pre-flight check (no training), 2026-12-03

- **Branch / commit:** `first-training`, based on `7edec32`, with the script changes of this branch.
- **What:** imports, data loading, tokenising, building the model, one forward pass. No weights were trained.
- **Environment:** TensorFlow 2.21.0, keras 3.15.1, keras-hub 0.33.0 on macOS (why 2.21: see `CLAUDE.md`).
- **Findings:**
  - 646 participants (452 / 64 / 130), no missing values in the transcripts or observer ratings.
  - Model: 109.5 M parameters, four outputs of shape (batch, 1).
  - Answer length after cleaning: median ~175 tokens, maximum 532; 3 of 2,584 answers are longer than 512
    tokens (all q5) and get cut.
  - One forward pass for a batch of 8 participants (32 answers × 512 tokens) on a Mac CPU: 10.9 s. Estimate
    (training step ≈ 3 × forward pass): ~30 min per epoch, ~11 h per seed, ~2 days for the full spec on CPU.
- **Next:** smoke test (`--smoke`) to measure the real time per training batch.

### Template

```markdown
### Rxx: short title, date

- **Branch / commit:**
- **Command:**
- **Changed vs. the spec:** (or "nothing")
- **Machine:** coarse only, e.g. "Mac, CPU only" (no personal details)
- **Time:** total, and seconds per batch
- **Validation MSE (best epoch, mean ± SD over seeds):** H … / X … / A … / C … / mean …
- **Best epochs:**
- **Results files:** `replication/results/<run>_scores.csv`, `replication/results/<run>_history.csv`
- **Notes / what we learned:**
```

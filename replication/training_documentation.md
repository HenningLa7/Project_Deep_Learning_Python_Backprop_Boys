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
| R05 | 2026-12-04 | Personality BERT, lower 8 layers + embeddings frozen | `--smoke`, then `--seeds 1 --epochs 10 --frozen-layers 8`, in `screen` | 1 × 10 | 102 min | **0.173** (1 seed) | 0.155 / 0.178 / 0.167 / 0.191 | done |
| R04 | 2026-12-03/04 | Personality BERT, head init = training mean | full run, in `screen` | 4 × 20 (5th seed stopped) | ~4.4 h per seed | **0.174** ± 0.006 | 0.172 / 0.176 / 0.163 / 0.183 | done (stopped after 4 of 5 seeds) |
| R01–R03 | 2026-12-03 | Personality BERT (spec) | `--smoke`, full run | – | – | – | – | failed (memory, head offset, terminal closed) |

## Conclusions so far (after R05, 2026-12-08)

1. **The replication works.** Our reconstruction of Personality BERT (shared BERT-base encoder, [CLS] → one linear
   head per trait, one question per trait) trains end to end on a Mac CPU in ~4.4 h per seed. Two fixes were
   needed and neither changes the model's maths: 1 participant per step with 32 accumulation steps plus
   per-batch padding (memory), and starting each head's bias at the trait's training mean (R01–R03).
2. **The model learns real signal from the transcripts.** Validation MSE 0.174 ± 0.006 (R04, 4 seeds) against
   0.223 for the mean baseline: 22 % lower, and lower for all four traits. Extraversion gains the most (0.176 vs
   0.282); Conscientiousness barely beats the baseline (0.183 vs 0.190).
3. **Not yet comparable with Zhang et al. (0.187).** Our numbers are on the validation set, and the best epoch was
   chosen on those same 64 participants, so they are optimistic. Only the final test run (`--final`, 130
   participants, used once) gives a fair comparison. A preview (R05 vs. their test score, 95 % bootstrap CI) shows
   the means agree (0.173 vs 0.187), but the trait profiles do not: we are clearly better on X (0.178 vs 0.292),
   clearly worse on A (0.167 vs 0.090). With 64 participants this test is weak: even the mean baseline shows "no
   clear difference" from Zhang's mean.
4. **20 epochs are more than needed.** In R04 the training loss falls to ~0.025 per trait while the validation
   loss is lowest around epoch 7 (3 of 4 seeds) and then drifts up: the model overfits after that. The 20 epochs
   follow Jain et al. and stay for the replication.
5. **4 seeds are enough here.** The mean over seeds varies little (SD 0.006), so a 5th seed would hardly change
   it; per trait the seeds differ more (SD 0.013–0.021), so small differences between traits, and all single-seed
   numbers, should not be over-interpreted.
6. **Freezing the lower 8 layers removes most of the overfitting, but not the error (R05, 1 seed).** The gap
   between training and validation loss shrinks to about a third (0.11 vs 0.35 at epoch 9), the best epoch moves
   from ~7 to 9, and training takes about 102 min per seed instead of ~4.4 h, yet the validation MSE stays at
   0.173. The validation loss was still falling at epoch 9, so 10 epochs may be too few. The learning
   curves show that the model **cannot learn anything about Conscientiousness**: the validation loss of C stays
   flat at ~0.19 (the mean baseline) from epoch 1 to 10, while the training loss keeps falling (0.24 to 0.16);
   in R04 it is the same (0.19 at epoch 1, 0.19 at epoch 20, while the training loss falls to 0.03). The model
   only memorises the training answers; the C answer (q6) seems to carry little usable signal.
   R04 remains the replication; R05 is a robustness check and a cheaper base for the extensions.

**Next steps**

- R05: run a second seed and try more epochs (e.g. `--epochs 15 --frozen-layers 8`) or fewer frozen layers (e.g.
  `--frozen-layers 4`). A second seed needs a script change (a way to run only seed 1, or freeing memory between
  seeds) or more WSL memory; see the pitfalls in `CLAUDE.md`.
- Final test evaluation of the replication. The script does not save trained weights, so `--final` trains all
  seeds again before scoring the test set (~4.4 h per seed; `--final --seeds 4` matches R04). Saving the best
  weights per seed locally (git-ignored, never committed) would avoid that; this belongs on a separate branch.
- Twist: the same model trained on self-reports, and the two-head model (observer + self), compared on the same
  validation and test participants. Freezing 8 layers would make these runs much cheaper.
- Report on the poster: neither variant beats the mean baseline for Conscientiousness.

## How to add a run

1. Run the command in your own terminal, e.g. `python replication/replication_script.py --smoke`.
2. Add a row to the overview and an entry below (copy the template at the end of this section). Every new run
   needs the validation MSE table, the validation r and R² table and the generated learning-curve plot. Take the
   numbers from the summary printed at the end, or from `replication/results/<run>_scores.csv` (MSE, r and R² per
   seed) and `<run>_r_r2.csv` (r and R², average and SD over seeds). An agent can fill this in from the results
   files. Runs before 2026-12-08 (R01–R05) have no r and R²: the script did not compute them yet, and the
   predictions were not saved.
3. Commit the log together with the results files of that run.

Template:

```markdown
### Rxx: short title, date

- **Branch / commit:**
- **Command:**
- **Changed vs. the spec:** (or "nothing")
- **Machine:** coarse only, e.g. "Mac, CPU only" (no personal details)
- **Time:** total, and seconds per batch
- **Results files:** `replication/results/<run>_scores.csv`, `_r_r2.csv`, `_history.csv`, `_curves.png`,
  `_vs_zhang.csv`
- **Validation MSE at the best epoch (64 participants):** table with one row per seed (best epoch, H, X, A, C,
  mean), the mean (SD) over seeds if there are several, and the mean baseline

  | Seed | Best epoch | H | X | A | C | mean |
  |---|---|---|---|---|---|---|
  | 0 | … | … | … | … | … | … |
  | Mean baseline | | 0.196 | 0.282 | 0.222 | 0.190 | 0.223 |

- **Validation r and R² at the best epoch (64 participants):** average (SD) over seeds, from `<run>_r_r2.csv`.
  Optimistic like the MSE, because the best epoch is chosen on the same participants. The mean baseline has no r
  (constant prediction) and an R² just below 0 (it predicts the training mean, not the validation mean).

  | | H | X | A | C | mean |
  |---|---|---|---|---|---|
  | r | … | … | … | … | … |
  | R² | … | … | … | … | … |
  | Mean baseline R² | −0.036 | −0.000 | −0.013 | −0.010 | −0.015 |

- **Learning curves:** always add the plot the run generated (`<run>_curves.png`)

  ![Learning curves of Rxx](results/<run>_curves.png)

- **Notes / what we learned:**
```

## Setup notes

### Setup note: native Windows (2026-12-08)

Not a numbered run (run numbers are assigned per branch by the team); it records that the replication works on
native Windows and how fast it is there.

- **Why:** keras-hub 0.33 could not download the tokenizer vocabulary on native Windows (backslash path, see
  Platform pitfalls in `CLAUDE.md`).
- **Setup:** `python scripts/prefill_cache.py` once (fills the kagglehub cache with forward-slash paths), then
  `python replication/replication_script.py --check`, then `--smoke`.
- **Command (smoke test):** `python replication/replication_script.py --smoke`
- **Changed vs. the spec:** nothing (smoke test: 1 epoch on 32 training participants).
- **Machine:** native Windows, laptop, CPU only (TensorFlow >= 2.11 has no GPU support on native Windows).
- **Time:** 7 min 19 s for the epoch (439 s per epoch on 32 participants).
- **Results:** ran without errors; it is a setup check, so no validation scores are reported.
- **Notes:**
  - Native Windows works once the cache is pre-filled: `--check` (forward pass) and `--smoke` both pass.
  - **Extrapolation, not measured:** 439 s for 32 participants is about 13.7 s per participant-epoch, so a full
    epoch on 452 training participants would take roughly 439 × 452 / 32 ≈ 6,200 s, about 100 min
    `[Inference, 40 %]`. This assumes the 32-participant subset is typical and that time scales linearly. On this
    kind of machine full fine-tuning runs are impractical; use `--frozen-layers 8` or a faster machine.

## Runs

### R05: less overfitting by freezing the lower BERT layers, 2026-12-04 18:55

- **Why:** R04 overfits strongly: training loss far below validation loss, best epoch around 7.
- **Changes vs. R04:** embeddings and the lower 8 of 12 encoder layers frozen (28.9 M of 109.5 M parameters
  trainable); 10 epochs instead of 20; 1 seed instead of 4. Unchanged: heads, [CLS], learning rate 1e-5,
  batch 1 × 32 accumulation steps, best-epoch selection.
- **Command:** inside `screen`, `caffeinate -is python replication/replication_script.py --smoke && caffeinate -is
  python replication/replication_script.py --seeds 1 --epochs 10 --frozen-layers 8`.
- **Machine / time:** Mac, CPU only; 102 min for the seed.
- **Results files:** `replication/results/2026-12-04_1855_scores.csv`, `_history.csv`, `_curves.png`,
  `_vs_zhang.csv`
- **Validation MSE at the best epoch (64 participants):**

  | Seed | Best epoch | H | X | A | C | mean |
  |---|---|---|---|---|---|---|
  | 0 | 9 | 0.155 | 0.178 | 0.167 | 0.191 | **0.173** |
  | R04, mean of 4 seeds | 7 (3 of 4) | 0.172 | 0.176 | 0.163 | 0.183 | 0.174 |
  | Mean baseline | | 0.196 | 0.282 | 0.222 | 0.190 | 0.223 |

- **Learning curves (1 seed):**

  ![Learning curves of R05](results/2026-12-04_1855_curves.png)

- **What we learned:**
  - Less overfitting, same score: the training/validation gap is about a third of R04's, the validation mean is
    the same (0.173 vs 0.174 ± 0.006). Freezing makes training cheaper and calmer, not better.
  - Validation loss was still falling at epoch 9: more epochs may help.
  - C is at the mean baseline (0.191 vs 0.190); in R04 it was slightly better (0.183).
  - One seed only: per-trait differences to R04 are within its seed-to-seed spread.
- **Earlier attempt (2026-12-04 13:21, WSL2, CPU):** same settings, 2 seeds planned. Seed 0 gave the same result
  (mean 0.173, 363 min). Seed 1 was killed by the system (out of memory) right after it started, because the
  second model was built before the first one's memory was freed. Not a separate run; the Mac run above replaced it.
- **Status:** done.

### R04: first full run, 2026-12-03 12:56 (stopped after 4 of 5 seeds, 2026-12-04)

- **Branch / commit:** `first-training`. The run used the script as committed together with this entry (head
  init = training mean, results saved after every seed); it was not yet committed when the run started.
- **Command:** `screen -S bert zsh -c '… caffeinate -is python replication/replication_script.py; exec zsh'`
- **Changed vs. the spec:** head initialisation (our choice); 1 participant × 32 accumulation steps and
  per-batch padding (same maths).
- **Machine:** Mac, CPU only.
- **Time:** 242–307 min per seed (mean 264 min); 17.6 h for seeds 0–3.
- **Results files:** `replication/results/2026-12-03_1256_scores.csv`, `_history.csv`, `_curves.png`
- **Validation MSE at the best epoch (64 participants):**

  | Seed | Best epoch | H | X | A | C | mean |
  |---|---|---|---|---|---|---|
  | 0 | 20 | 0.160 | 0.178 | 0.145 | 0.210 | 0.173 |
  | 1 | 7 | 0.190 | 0.194 | 0.182 | 0.164 | 0.182 |
  | 2 | 7 | 0.149 | 0.166 | 0.172 | 0.187 | 0.168 |
  | 3 | 7 | 0.188 | 0.166 | 0.155 | 0.170 | 0.170 |
  | **Mean (SD)** | | **0.172** (0.021) | **0.176** (0.013) | **0.163** (0.016) | **0.183** (0.021) | **0.174** (0.006) |
  | Mean baseline | | 0.196 | 0.282 | 0.222 | 0.190 | 0.223 |

- **Learning curves (4 seeds):**

  ![Learning curves of R04](results/2026-12-03_1256_curves.png)

- **Notes / what we learned:**
  - The model beats the mean baseline on all four traits, by 22 % on the mean (0.174 vs 0.223). The gain is
    largest for X (0.176 vs 0.282) and smallest for C (0.183 vs 0.190).
  - Strong overfitting: the training loss per trait falls to ~0.025 by epoch 20, while the validation loss is
    lowest around epoch 7 and then drifts up. Seed 0 is the exception: its best epoch is 20, but only just ahead
    of epoch 9 (summed validation loss 0.6934 vs 0.6941).
  - These validation numbers are **optimistic**: the best epoch is chosen on the same 64 participants it is scored
    on. They cannot be compared with Zhang et al.'s 0.187 (test set) until the final run (`--final`).
- **Status:** done. Seed 4 was stopped by hand to save time; it saved nothing, so all numbers are from seeds 0–3.

### R01–R03: failed first attempts, 2026-12-03

- **R01 (smoke test):** killed by the system (out of memory) in the first step, with 8 participants × 4 answers
  padded to 512 tokens. Fix: 1 participant per step × 32 accumulation steps, padding only to the longest answer.
- **R02 (smoke test after the fix):** ran (74 s), but the heads started near 0 while the ratings lie around 3–4,
  so the error was mostly the missing offset. Fix: head bias starts at the trait's training mean.
- **R03 (first full run, 5 seeds):** aborted because the terminal window was closed, which ends the process; nothing
  was saved. Lesson: start long runs inside `screen`.

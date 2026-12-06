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
| R05 | 2026-12-04 | Personality BERT, lower 8 layers + embeddings frozen | `--seeds 2 --epochs 10 --frozen-layers 8` | 1 × 10 (seed 1 killed) | ~6.0 h per seed (WSL2, CPU) | 0.173 (1 seed) | 0.155 / 0.178 / 0.167 / 0.191 | partial: seed 0 done, seed 1 killed (out of memory) |
| R04 | 2026-12-03/04 | Personality BERT, head init = training mean | full run, in `screen` | 4 × 20 (5th seed stopped) | ~4.4 h per seed | **0.174** ± 0.006 | 0.172 / 0.176 / 0.163 / 0.183 | done (stopped after 4 of 5 seeds) |
| R03 | 2026-12-03 | Personality BERT, head init = training mean | full run (5 seeds) | 5 × 20 | – | – | – | aborted (terminal closed) |
| R02 | 2026-12-03 | Personality BERT (spec) | `--smoke` | 1 × 1 (32 participants) | 1.2 min | (6.861, 8 participants, 1 update) | – | ok |
| R01 | 2026-12-03 | Personality BERT (spec) | `--smoke` | 1 × 1 (32 participants) | – | – | – | killed (out of memory) |
| R00 | 2026-12-03 | Personality BERT (spec) | pre-flight check, no training | – | – | – | – | ok |

## Conclusions so far (after R05, 2026-12-05)

1. **The replication works.** Our reconstruction of Personality BERT (shared BERT-base encoder, [CLS] → one linear
   head per trait, one question per trait) trains end to end on a Mac CPU in ~4.4 h per seed. Two fixes were
   needed and neither changes the model's maths: 1 participant per step with 32 accumulation steps plus
   per-batch padding (memory, R01), and starting each head's bias at the trait's training mean (R02).
2. **The model learns real signal from the transcripts.** Validation MSE 0.174 ± 0.006 (4 seeds) against 0.223
   for the mean baseline: 22 % lower, and lower for all four traits. Extraversion gains the most (0.176 vs 0.282);
   Conscientiousness barely beats the baseline (0.183 vs 0.190).
3. **Not yet comparable with Zhang et al. (0.187).** Our numbers are on the validation set, and the best epoch was
   chosen on those same 64 participants, so they are optimistic. Only the final test run (`--final`, 130
   participants, used once) gives a fair comparison.
4. **20 epochs are more than needed.** The training loss falls to ~0.025 per trait while the validation loss is
   lowest around epoch 7 (3 of 4 seeds) and then drifts up: the model overfits after that. The 20 epochs follow
   Jain et al. and stay for the replication; for the extensions, fewer epochs (e.g. 10) would roughly halve the
   time per seed.
5. **4 seeds are enough here.** The run was stopped during the 5th seed to save time. The mean over seeds varies
   little (SD 0.006), so a 5th seed would hardly change it; per trait the seeds differ more (SD 0.013–0.021), so
   small differences between traits should not be over-interpreted.
6. **Freezing the lower 8 layers removes most of the overfitting, but not the error (R05, 1 seed).** The gap
   between training and validation loss shrinks to about a third, the best epoch moves from ~7 to 9, yet the
   validation MSE stays at 0.173. Conscientiousness stays at the mean baseline in both runs. R04 remains the
   replication; R05 is a robustness check.

**Next steps**

- R05: run a second seed (needs a script change or more WSL memory, see the R05 entry) and try more epochs or
  fewer frozen layers.

- Final test evaluation of this model. Note: the script does not save trained weights, so `--final` trains all
  seeds again before scoring the test set (~4.4 h per seed; `--final --seeds 4` matches this run). Saving the
  best weights per seed locally (git-ignored, never committed) would avoid that; this belongs on a separate branch.
- Twist: the same model trained on self-reports, and the two-head model (observer + self), compared on the same
  validation and test participants.

## How to add a run

1. Run the command in your own terminal, e.g. `python replication/replication_script.py --smoke`.
2. Add a row to the overview and an entry below (copy the template). Take the numbers from the summary printed at
   the end, or from `replication/results/<run>_scores.csv`. An agent can fill this in from the results file.
3. Commit the log together with the results files of that run.

## Runs

### R05: less overfitting by freezing the lower BERT layers, 2026-12-04 18:55

- **Why:** R04 overfits strongly: training loss far below validation loss, best epoch around 7.
- **Branch / commit:** `TryoutSession`, based on `f4806ff`, with uncommitted changes that do not touch the model:
  `report.py` (learning curves, comparison with Zhang et al.) and the duplicated warnings filter removed.
- **Changes vs. R04:**
  - Embeddings and the lower 8 of 12 encoder layers frozen; only layers 8–11 and the four heads are trained
    (28.9 M of 109.5 M parameters trainable).
  - 10 epochs instead of 20 (R04's best epoch was around 7).
  - 1 seed (0) instead of 4; the plan was 2 seeds.
  - Unchanged: heads, [CLS], learning rate 1e-5, batch 1 × 32 accumulation steps, best-epoch selection.
- **Check first (no training):** `python replication/replication_script.py --check --frozen-layers 8`: ok.
- **Command:** inside `screen`, `caffeinate -is python replication/replication_script.py --smoke && caffeinate -is
  python replication/replication_script.py --seeds 1 --epochs 10 --frozen-layers 8`. The smoke test passed (the
  run only starts if it succeeds); its output was not kept.
- **Machine:** Mac, CPU only.
- **Time:** 102 min for the seed. Epochs 1–5 took ~7.5 min each, epochs 6–10 ~13 min each (reason unknown; the
  first half matches the expected saving from the frozen layers).
- **Validation MSE at the best epoch (64 participants, 1 seed):** H 0.155 / X 0.178 / A 0.167 / C 0.191 /
  mean 0.173. Mean baseline: 0.196 / 0.282 / 0.222 / 0.190 / 0.223.
- **Best epoch:** 9 of 10 (validation mean 0.177 at epoch 8, 0.173 at 9, 0.175 at 10).
- **Results files:** `replication/results/2026-12-04_1855_scores.csv`, `_history.csv`, `_curves.png`,
  `_vs_zhang.csv`
- **Notes / what we learned:**
  - **Less overfitting, same score.** At the best epoch the gap between training and validation MSE is 0.028
    (0.145 vs 0.173), against 0.055 in R04 (0.119 vs 0.174 at epoch 7, mean of 4 seeds). The validation mean is
    the same as R04's (0.173 vs 0.174 ± 0.006): freezing makes training cheaper and calmer, not better.
  - C is not better than the mean baseline (0.191 vs 0.190); in R04 it was slightly better (0.183).
  - **Comparison with Zhang et al. (preview: our validation set vs. their test set, 95 % bootstrap CI):**
    mean 0.173 [0.142, 0.206] vs 0.187, no clear difference. Per trait the pattern differs: A is clearly worse
    (0.167 vs 0.090, Zhang outside our CI), X clearly better (0.178 vs 0.292), H and C no clear difference.
    Zhang's model is very good on H and A and worse than the mean baseline on X and C; ours is moderately good on
    H, X and A. The means agree, but the trait profiles do not.
  - The CI test is weak with 64 participants: even the mean baseline (0.223, CI 0.185–0.263) shows "no clear
    difference" from Zhang's mean of 0.187.
  - One seed only: in R04 the seeds differed by SD 0.013–0.021 per trait, so the per-trait numbers are uncertain.
- **Status:** done.
### R05: less overfitting by freezing the lower BERT layers, 2026-12-04 13:21 (seed 0 only)

- **Why:** R04 overfits strongly: training loss far below validation loss, best epoch around 7.
- **Branch / commit:** `replication_attempt_2`, script as committed in `7f24e79`.
- **Changes vs. R04:**
  - Embeddings and the lower 8 of 12 encoder layers frozen; only layers 8–11 and the four heads are trained
    (28.9 M of 109.5 M parameters, from `--check --frozen-layers 8`).
  - 10 epochs instead of 20 (R04's best epoch was around 7).
  - 2 seeds (0 and 1) planned instead of 4.
  - Unchanged: heads, [CLS], learning rate 1e-5, batch 1 × 32 accumulation steps, best-epoch selection.
- **Command:** `python replication/replication_script.py --seeds 2 --epochs 10 --frozen-layers 8` (inside `screen`)
- **Machine:** Windows laptop, WSL2 (Ubuntu 24.04), CPU only, WSL's default memory limit; TensorFlow 2.21.
- **Time:** seed 0: 363 min (~36 min per epoch; first epoch 44 min). Not comparable with R04's times, which were
  measured on a different machine (Mac).
- **What happened:** seed 0 finished and was saved. Seed 1 was killed by the system right after `=== Seed 1 ===`
  (`Out of memory: Killed process … python`): building the second model while the first one's memory was not yet
  freed went over WSL's memory limit. So the run has **one seed** only.
- **Results files:** `replication/results/2026-12-04_1321_scores.csv`, `replication/results/2026-12-04_1321_history.csv`
- **Validation MSE at the best epoch (64 participants, seed 0):**

  | | Best epoch | H | X | A | C | mean |
  |---|---|---|---|---|---|---|
  | R05, seed 0 | 9 | 0.155 | 0.178 | 0.167 | 0.191 | **0.173** |
  | R04, seed 0 (same seed) | 20 | 0.160 | 0.178 | 0.145 | 0.210 | 0.173 |
  | R04, mean of 4 seeds | 7 (3 of 4) | 0.172 | 0.176 | 0.163 | 0.183 | 0.174 |
  | Mean baseline | – | 0.196 | 0.282 | 0.222 | 0.190 | 0.223 |

- **Overfitting (summed loss over the four heads; training loss is measured with dropout on, so it reads a bit high):**

  | | Training loss | Validation loss | Gap |
  |---|---|---|---|
  | R05 seed 0, best epoch (9) | 0.581 | 0.692 | **0.11** |
  | R05 seed 0, epoch 10 | 0.579 | 0.698 | 0.12 |
  | R04 seed 0, epoch 9 (same seed and epoch) | 0.343 | 0.694 | 0.35 |
  | R04, epoch 10 (mean of 4 seeds) | 0.297 | 0.729 | 0.43 |
  | R04 seeds 1–3, best epoch (7) | 0.477 | 0.694 | 0.22 |

- **Findings:**
  1. **Overfitting is much smaller.** At the same epoch the gap between training and validation loss is about a
     third of R04's (0.11 vs 0.35 for seed 0 at epoch 9), and the training loss falls slowly instead of collapsing.
     The best epoch moved from ~7 to 9, as expected.
  2. **But validation MSE did not improve.** 0.173, the same as R04 (seed 0: 0.173; mean of 4 seeds: 0.174 ± 0.006).
     Freezing stopped the model from memorising the training set, but did not make it predict the validation set
     better. Per trait, H looks better (0.155 vs 0.172) and A and C slightly worse, but with one seed these
     differences are within R04's seed-to-seed spread (SD 0.013–0.021 per trait).
  3. **The model is not finished learning after 10 epochs.** The validation loss still falls until epoch 9
     (0.741 at epoch 5 → 0.692 at epoch 9); only A rises at epoch 10 (0.167 → 0.178), while H and X are still
     falling. Unlike R04, R05 stopped while still improving, not because it overfitted.
  4. **Conscientiousness learns nothing.** Its validation loss stays at 0.186–0.194 in every epoch, about the mean
     baseline (0.190). R04 showed the same (0.183). The C answer (q6) seems to carry little usable signal for this model.
- **Next steps:**
  - **Get a second seed.** `--seeds 1` would repeat seed 0, so the script needs a way to run only seed 1 (e.g. a
    `--first-seed` option), or to free memory between seeds (`del model`, `gc.collect()` before the next seed);
    alternatively, give WSL more memory (`memory=` in `%UserProfile%\.wslconfig`). Small code change, separate branch.
  - **Try more epochs with freezing,** e.g. `--epochs 15 --frozen-layers 8`, since the validation loss was still
    falling; or freeze fewer layers (e.g. `--frozen-layers 4`) as a middle ground between R04 and R05.
  - **Keep R04 (full fine-tuning) as the replication.** It follows Jain et al., and R05 shows no accuracy gain.
    Freezing can be reported as a check: it removes most of the overfitting without changing the validation MSE.
  - Report the C result on the poster: neither variant beats the mean baseline for Conscientiousness.

### R04: first full run, 2026-12-03 12:56 (stopped after 4 of 5 seeds, 2026-12-04)

- **Branch / commit:** `first-training`. The run used the script as committed together with this entry (head
  init = training mean, results saved after every seed); it was not yet committed when the run started.
- **Command:** `screen -S bert zsh -c '… caffeinate -is python replication/replication_script.py; exec zsh'`
- **Changed vs. the spec:** head initialisation (our choice, see R02); 1 participant × 32 accumulation steps and
  per-batch padding (same maths, see R01).
- **Machine:** Mac, CPU only.
- **Time:** 242–307 min per seed (mean 264 min); 17.6 h for seeds 0–3.
- **Results files:** `replication/results/2026-12-03_1256_scores.csv`, `replication/results/2026-12-03_1256_history.csv`
- **Validation MSE at the best epoch (64 participants):**

  | Seed | Best epoch | H | X | A | C | mean |
  |---|---|---|---|---|---|---|
  | 0 | 20 | 0.160 | 0.178 | 0.145 | 0.210 | 0.173 |
  | 1 | 7 | 0.190 | 0.194 | 0.182 | 0.164 | 0.182 |
  | 2 | 7 | 0.149 | 0.166 | 0.172 | 0.187 | 0.168 |
  | 3 | 7 | 0.188 | 0.166 | 0.155 | 0.170 | 0.170 |
  | **Mean (SD)** | | **0.172** (0.021) | **0.176** (0.013) | **0.163** (0.016) | **0.183** (0.021) | **0.174** (0.006) |
  | Mean baseline | | 0.196 | 0.282 | 0.222 | 0.190 | 0.223 |

- **Notes / what we learned:**
  - The model beats the mean baseline on all four traits, by 22 % on the mean (0.174 vs 0.223). The gain is
    largest for X (0.176 vs 0.282) and smallest for C (0.183 vs 0.190).
  - Strong overfitting: the training loss per trait falls to ~0.025 by epoch 20, while the validation loss is
    lowest around epoch 7 and then drifts up. Seed 0 is the exception: its best epoch is 20, but only just ahead
    of epoch 9 (summed validation loss 0.6934 vs 0.6941).
  - These validation numbers are **optimistic**: the best epoch is chosen on the same 64 participants it is scored
    on. They cannot be compared with Zhang et al.'s 0.187 (test set) until the final run (`--final`).
- **Status:** done. Seed 4 (started about 06:34 on 2026-12-04) was stopped by hand at about 10:00 to save time;
  it saved nothing, so all numbers above are from seeds 0–3. Conclusions: see the top of this file.

### R03: first full run, aborted, 2026-12-03

- **Command:** `caffeinate -is python replication/replication_script.py` (all 5 seeds, 20 epochs).
- **What happened:** the terminal window was closed by accident, which ends the process. No seed had finished,
  so nothing was saved.
- **Lesson:** start long runs inside `screen`, so they keep running when the terminal closes (see `CLAUDE.md`).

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
- **Decision (after R02):** head bias starts at the trait's training mean, head weights at N(0, 0.02) (our choice;
  not reported by Jain or Zhang). Checked without training: the untrained model's validation MSE is 0.248
  (H 0.192 / X 0.302 / A 0.215 / C 0.283), against 0.223 for the mean baseline. The script now also saves its
  results after every seed.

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

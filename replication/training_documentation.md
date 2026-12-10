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
| Mean baseline, **self-reports** (`--target self`) | 0.240 | 0.547 | 0.371 | 0.248 | 0.352 | validation (64) |

Self-reports vary more than observer ratings (SD 0.55–0.74 vs 0.43–0.51), so every self-report MSE is larger,
the baseline's too. Compare self-report runs with observer runs on r and R², never on MSE.

## Overview

| Run | Date | Model | Command | Seeds × epochs | Time | Val MSE mean | Val H / X / A / C | Status |
|---|---|---|---|---|---|---|---|---|
| R20 | 2026-12-10 | Frozen SurveyBot3000, sentence average + ridge, **self-reports** | `frozen_encoders/probe.py surveybot_sent --target self` | – (no seeds, no epochs) | seconds | **0.317** (self; baseline 0.352) | 0.228 / 0.456 / 0.363 / 0.219 | done |
| R19 | 2026-12-10 | Frozen SurveyBot3000, whole answer + ridge, **self-reports** | `frozen_encoders/probe.py surveybot_full --target self` | – (no seeds, no epochs) | seconds | 0.321 (self; baseline 0.352) | 0.225 / 0.463 / 0.369 / 0.228 | done |
| R18 | 2026-12-10 | Frozen SurveyBot3000, sentence average + ridge | `frozen_encoders/extract_sentence_encoder.py --model surveybot`, then `probe.py surveybot_sent` | – (no seeds, no epochs) | seconds (+ one extraction) | 0.160 | 0.178 / 0.156 / 0.150 / 0.156 | done |
| R17 | 2026-12-10 | Frozen SurveyBot3000, whole answer + ridge | `frozen_encoders/extract_sentence_encoder.py --model surveybot`, then `probe.py surveybot_full` | – (no seeds, no epochs) | seconds (+ one extraction) | **0.152** | 0.170 / 0.153 / 0.143 / 0.140 | done |
| R16 | 2026-12-10 | Frozen all-mpnet-base-v2, sentence average + ridge, **self-reports** | `frozen_encoders/probe.py mpnet_sent --target self` | – (no seeds, no epochs) | seconds | 0.350 (self; baseline 0.352) | 0.304 / 0.493 / 0.371 / 0.234 | done |
| R15 | 2026-12-10 | Frozen all-mpnet-base-v2, whole answer + ridge, **self-reports** | `frozen_encoders/probe.py mpnet_full --target self` | – (no seeds, no epochs) | seconds | 0.343 (self; baseline 0.352) | 0.227 / 0.533 / 0.373 / 0.240 | done |
| R14 | 2026-12-10 | Frozen all-mpnet-base-v2, sentence average + ridge | `frozen_encoders/extract_sentence_encoder.py --model mpnet`, then `probe.py mpnet_sent` | – (no seeds, no epochs) | seconds (+ one extraction) | 0.176 | 0.184 / 0.174 / 0.160 / 0.186 | done |
| R13 | 2026-12-10 | Frozen all-mpnet-base-v2, whole answer + ridge | `frozen_encoders/extract_sentence_encoder.py --model mpnet`, then `probe.py mpnet_full` | – (no seeds, no epochs) | seconds (+ one extraction) | **0.171** | 0.162 / 0.187 / 0.164 / 0.171 | done |
| R12 | 2026-12-09 | Personality BERT, full fine-tuning, **self-reports** | `--target self`, in `screen` | 2 × 20 (stopped) | ~309 min per seed | 0.345 ± 0.003 (self; baseline 0.352) | 0.233 / 0.534 / 0.365 / 0.247 | done (stopped after 2 seeds: memory) |
| R11 | 2026-12-08 | Personality BERT, only the top encoder layer trained, **self-reports** | `--target self --frozen-layers 11 --seeds 3`, in `screen` | 3 × 20 | ~147 min per seed | 0.342 ± 0.002 (self; baseline 0.352) | 0.227 / 0.522 / 0.382 / 0.238 | done |
| R10 | 2026-12-08 | Frozen BERT, mean vector + ridge, **self-reports** | `frozen_encoders/probe.py bert_base_mean --target self` | – (no seeds, no epochs) | seconds | 0.331 (self; baseline 0.352) | 0.234 / 0.507 / 0.376 / 0.207 | done |
| R09 | 2026-12-08 | Frozen BERT, [CLS] vector + ridge, **self-reports** | `frozen_encoders/probe.py bert_base_cls --target self` | – (no seeds, no epochs) | seconds | 0.343 (self; baseline 0.352) | 0.236 / 0.527 / 0.385 / 0.225 | done |
| R08 | 2026-12-08 | Frozen BERT, mean vector + ridge | `frozen_encoders/extract_bert.py`, then `probe.py bert_base_mean` | – (no seeds, no epochs) | seconds (+ one extraction) | **0.171** | 0.171 / 0.190 / 0.159 / 0.165 | done |
| R07 | 2026-12-08 | Frozen BERT, [CLS] vector + ridge | `frozen_encoders/extract_bert.py`, then `probe.py bert_base_cls` | – (no seeds, no epochs) | seconds (+ one extraction) | **0.183** | 0.170 / 0.210 / 0.181 / 0.171 | done |
| R06 | 2026-12-08 | Personality BERT, only the top encoder layer trained | `--seeds 3 --epochs 20 --frozen-layers 11`, in `screen` | 3 × 20 | ~146 min per seed | **0.176** ± 0.001 | 0.159 / 0.194 / 0.174 / 0.175 | done |
| R05 | 2026-12-04 | Personality BERT, lower 8 layers + embeddings frozen | `--smoke`, then `--seeds 1 --epochs 10 --frozen-layers 8`, in `screen` | 1 × 10 | 102 min | **0.173** (1 seed) | 0.155 / 0.178 / 0.167 / 0.191 | done |
| R04 | 2026-12-03/04 | Personality BERT, head init = training mean | full run, in `screen` | 4 × 20 (5th seed stopped) | ~4.4 h per seed | **0.174** ± 0.006 | 0.172 / 0.176 / 0.163 / 0.183 | done (stopped after 4 of 5 seeds) |
| R01–R03 | 2026-12-03 | Personality BERT (spec) | `--smoke`, full run | – | – | – | – | failed (memory, head offset, terminal closed) |

## Conclusions so far (after R20, 2026-12-10)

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
7. **Training only the top encoder layer gives the same score (R06, 3 seeds).** 0.176 ± 0.001 with 7.7 M instead
   of 109.5 M trainable parameters, ~146 min per seed, and hardly any overfitting. It was still improving at
   epoch 20. It is also the first fine-tuned run that clearly beats the mean baseline on C (0.175 vs 0.190, on all
   3 seeds; R04 0.183 on 3 of 4 seeds, R05 0.191). This qualifies point 6: q6 does carry some signal about C, and
   the models with more trainable weights overfit it.
8. **BERT does not need to be fine-tuned at all (R07–R08).** Frozen BERT vectors (mean over the tokens) with a
   ridge head reach 0.171, the best mean, r (0.48) and C (0.165) of all runs, with no training of BERT. All
   observer runs so far lie between 0.171 and 0.176, within R04's seed spread (SD 0.006): with 452 training
   participants, fine-tuning adds nothing measurable. Mean pooling beats [CLS] (0.183) when BERT is frozen.
9. **Self-reports are much harder to predict from the transcripts (R09–R10).** The same frozen model reaches R²
   0.056 (r 0.24) on the self-reports against 0.205 (r 0.48) on the observer ratings. The traits change places:
   C is the best-predicted self-report (r 0.43), A is not predictable at all (r 0.06, worse than the baseline).
10. **Fine-tuning does not help on the self-reports either; it hurts (R11–R12).** Frozen BERT + ridge (R10) 0.331,
    top layer trained (R11) 0.342, everything trained (R12, 2 seeds) 0.345, mean baseline 0.352. Full
    fine-tuning overfits after epoch 3; the top-layer model does not overfit but levels off near the baseline.
    For both targets the best model so far is the cheapest one: frozen BERT, mean vector, ridge head.
11. **A general sentence transformer adds nothing over BERT (R13–R16).** Frozen all-mpnet-base-v2 (whole answer)
    ties with frozen BERT on the observer ratings (0.171 both) and is worse on the self-reports (0.343 vs 0.331).
    Averaging sentence vectors gives the best Extraversion of all runs (r 0.66) but loses H and C. These runs
    are the reference for SurveyBot3000, which is the same model with extra training on survey items.
12. **Training on psychological items helps: SurveyBot3000 is the best model so far (R17–R20).** Frozen, with a
    ridge head, it reaches 0.152 on the observer ratings (R² 0.29; frozen BERT 0.171, fine-tuned replication
    0.174, baseline 0.223) and 0.317 on the self-reports (R² 0.08; frozen BERT 0.331). It beats its own base model
    (MPNet) in every comparison, so the gain comes from the survey training. The gain is in X, A and C, not in H.

**Next steps**

- R06 was still improving at epoch 20. Optional: more epochs (e.g. `--epochs 40 --frozen-layers 11`) to see where
  it levels off. This changes the replication's 20 epochs, so it is a variant, not the replication.
- Final test evaluation of the replication. The script does not save trained weights, so `--final` trains all
  seeds again before scoring the test set (~4.4 h per seed; `--final --seeds 4` matches R04). Saving the best
  weights per seed locally (git-ignored, never committed) would avoid that; this belongs on a separate branch.
- Twist: the self-report runs are done (frozen R09–R10, top layer R11, full fine-tuning R12). Still open: the
  two-head model (observer + self).
- SurveyBot3000 is done (R17–R20). Before the test set: decide which version goes into the final run and write
  it down here (one choice for both targets keeps it simple), then `probe.py <name> --final` (seconds).
- Report on the poster: Conscientiousness is the hardest observer trait for the fine-tuned models. Full
  fine-tuning (R04) barely beats the mean baseline (0.183), R05 does not (0.191); R06 and the frozen R08 do
  (0.175 and 0.165 vs 0.190).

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

## Runs

### R17–R20: frozen SurveyBot3000 + ridge head, 2026-12-10

- **Why:** SurveyBot3000 (Hommel & Arslan, 2025) is all-mpnet-base-v2 trained further so that the similarity of
  two survey items predicts how strongly people's answers to them correlate. Compared with R13–R16 (the same
  model without that training, same script, same probe), this shows what training on psychological items adds.
- **Branch / commit:** `sentence-encoders`; `frozen_encoders/extract_sentence_encoder.py` (not yet committed when
  this entry was written).
- **Commands:** `python frozen_encoders/extract_sentence_encoder.py --model surveybot` (once; loads
  `hf://magnolia-psychometrics/surveybot3000`, gated access, needs `safetensors`; writes
  `data/embeddings/surveybot_full.npz` and `surveybot_sent.npz`, git-ignored), then `python frozen_encoders/probe.py`
  with `surveybot_full` (R17), `surveybot_sent` (R18), `surveybot_full --target self` (R19),
  `surveybot_sent --target self` (R20).
- **Model:** as R13–R16 (mean over the tokens, length 1, at most 384 tokens, text not cleaned, whole answer and
  sentence average), read from SurveyBot's own configuration. Check before the run: on the paper's example items
  (p. 6), our all-mpnet-base-v2 gives the paper's values ("I am the life of the party" vs "I make friends easily"
  0.32, vs "I keep in the background" 0.35), and SurveyBot3000 gives 0.39 and −0.51, so the opposite statement
  gets a negative similarity, as intended. Both conversions into KerasHub are correct.
- **Machine / time:** Mac, CPU only; one extraction, then seconds per probe.
- **Results files:** `frozen_encoders/results/surveybot_full_observer_scores.csv`, `surveybot_sent_observer_scores.csv`,
  `surveybot_full_self_scores.csv`, `surveybot_sent_self_scores.csv`
- **Validation MSE (64 participants):**

  | Run | Target | Vector | H | X | A | C | mean |
  |---|---|---|---|---|---|---|---|
  | R17 | observer | SurveyBot, whole answer | 0.170 | 0.153 | 0.143 | 0.140 | **0.152** |
  | R18 | observer | SurveyBot, sentence average | 0.178 | 0.156 | 0.150 | 0.156 | 0.160 |
  | R13 | observer | MPNet, whole answer | 0.162 | 0.187 | 0.164 | 0.171 | 0.171 |
  | R08 | observer | BERT, mean vector | 0.171 | 0.190 | 0.159 | 0.165 | 0.171 |
  | Mean baseline | observer | | 0.196 | 0.282 | 0.222 | 0.190 | 0.223 |
  | R19 | self | SurveyBot, whole answer | 0.225 | 0.463 | 0.369 | 0.228 | 0.321 |
  | R20 | self | SurveyBot, sentence average | 0.228 | 0.456 | 0.363 | 0.219 | **0.317** |
  | R15 | self | MPNet, whole answer | 0.227 | 0.533 | 0.373 | 0.240 | 0.343 |
  | R10 | self | BERT, mean vector | 0.234 | 0.507 | 0.376 | 0.207 | 0.331 |
  | Mean baseline | self | | 0.240 | 0.547 | 0.371 | 0.248 | 0.352 |

  Chosen alpha (R17 / R18 / R19 / R20): H 1000 / 1000 / 10000 / 10000, X 3162 / 3162 / 10000 / 10000,
  A 3162 / 3162 / 10000 / 10000, C 3162 / 3162 / 3162 / 3162. None at the edge of the grid.

- **Validation r and R² (64 participants):** not optimistic, because alpha is chosen without the validation set.

  | | H | X | A | C | mean |
  |---|---|---|---|---|---|
  | R17 r | 0.385 | 0.701 | 0.606 | 0.537 | 0.557 |
  | R17 R² | 0.102 | 0.458 | 0.348 | 0.255 | 0.291 |
  | R18 r | 0.378 | 0.709 | 0.593 | 0.446 | 0.532 |
  | R18 R² | 0.060 | 0.448 | 0.317 | 0.171 | 0.249 |
  | R13 R² (MPNet, observer) | 0.144 | 0.337 | 0.252 | 0.091 | 0.206 |
  | R08 R² (BERT, observer) | 0.101 | 0.326 | 0.271 | 0.124 | 0.205 |
  | R19 r | 0.276 | 0.457 | 0.111 | 0.298 | 0.285 |
  | R19 R² | 0.053 | 0.147 | 0.001 | 0.078 | 0.070 |
  | R20 r | 0.258 | 0.474 | 0.156 | 0.338 | 0.307 |
  | R20 R² | 0.039 | 0.160 | 0.017 | 0.114 | 0.082 |
  | R15 R² (MPNet, self) | 0.044 | 0.018 | −0.010 | 0.031 | 0.021 |
  | R10 R² (BERT, self) | 0.012 | 0.065 | −0.019 | 0.165 | 0.056 |

- **Learning curves:** none (no epochs).
- **What we learned:**
  - **SurveyBot3000 is the best encoder so far, on both targets.** Observer ratings: 0.152 (R17) against 0.171 for
    frozen BERT and MPNet and 0.174 for the fine-tuned replication (R04); 32 % below the mean baseline, R² 0.29
    instead of 0.21. Self-reports: 0.317 (R20) against 0.331 for frozen BERT; R² 0.08 instead of 0.06.
  - **The training on survey items is what helps.** SurveyBot and MPNet differ only in that training, and SurveyBot
    is better in all four pairs: 0.152 vs 0.171 (observer, whole), 0.160 vs 0.176 (observer, sentences), 0.321 vs
    0.343 (self, whole), 0.317 vs 0.350 (self, sentences).
  - The gain is in X, A and C. Observer C, the hardest trait so far, goes from R² 0.12 (BERT) to 0.26 (r 0.54);
    X reaches r 0.70. H does not improve (0.170, as BERT; MPNet 0.162). A guess, not tested: SurveyBot was trained
    mostly on Big Five-type items, and Honesty-Humility is the HEXACO factor the Big Five lack.
  - On the self-reports frozen BERT keeps the best C (0.207 vs 0.219); SurveyBot is better on H, X and A.
  - Whole answer vs sentence average hardly matters for SurveyBot (0.152 vs 0.160 observer, 0.321 vs 0.317 self),
    unlike MPNet, where the sentence average lost H and C.
  - Caution: 64 validation participants. The gain (0.019 in MSE) is about three times R04's seed SD, it appears in
    every MPNet-vs-SurveyBot pair and in three of four traits, and alpha was chosen without the validation set, so
    it is unlikely to be chance alone; a paired test on the validation participants (or the test set) would settle it.
- **Status:** done.

### R13–R16: frozen sentence transformer (all-mpnet-base-v2) + ridge head, 2026-12-10

- **Why:** the first sentence transformer, and the control for SurveyBot3000 (Hommel & Arslan, 2025), which is
  all-mpnet-base-v2 further trained on survey items. Same ridge probe as R07–R10; only the vectors change.
- **Branch / commit:** `sentence-encoders`; new script `frozen_encoders/extract_sentence_encoder.py` (not yet
  committed when this entry was written).
- **Commands:** `python frozen_encoders/extract_sentence_encoder.py --model mpnet` (once; writes
  `data/embeddings/mpnet_full.npz` and `mpnet_sent.npz`, git-ignored), then `python frozen_encoders/probe.py`
  with `mpnet_full` (R13), `mpnet_sent` (R14), `mpnet_full --target self` (R15), `mpnet_sent --target self` (R16).
- **Model:** KerasHub preset `all_mpnet_base_v2` (12 layers, 768 numbers per vector), frozen, with the model's
  own settings: mean over the tokens, vector scaled to length 1, at most 384 tokens. Text as it is (only extra
  spaces removed; punctuation kept, unlike the BERT cleaning). Two versions per answer:
  - whole answer (`_full`, R13 and R15): 144 of the 2,584 answers (5.6 %) are longer than 384 tokens and are cut,
    which loses 1.8 % of all tokens.
  - sentence average (`_sent`, R14 and R16): each answer split after . ! or ? (21,628 sentences, median 21
    tokens), each sentence embedded on its own, then the plain average of the answer's sentence vectors.
  Same ridge heads, routing (q3 → H, …) and alpha grid as R07–R10.
- **Machine / time:** Mac, CPU only; one extraction (whole answers and sentences of all four questions), then
  seconds per probe.
- **Results files:** `frozen_encoders/results/mpnet_full_observer_scores.csv`, `mpnet_sent_observer_scores.csv`,
  `mpnet_full_self_scores.csv`, `mpnet_sent_self_scores.csv`
- **Validation MSE (64 participants):**

  | Run | Target | Vector | H | X | A | C | mean |
  |---|---|---|---|---|---|---|---|
  | R13 | observer | MPNet, whole answer | 0.162 | 0.187 | 0.164 | 0.171 | **0.171** |
  | R14 | observer | MPNet, sentence average | 0.184 | 0.174 | 0.160 | 0.186 | 0.176 |
  | R08 | observer | BERT, mean vector | 0.171 | 0.190 | 0.159 | 0.165 | **0.171** |
  | Mean baseline | observer | | 0.196 | 0.282 | 0.222 | 0.190 | 0.223 |
  | R15 | self | MPNet, whole answer | 0.227 | 0.533 | 0.373 | 0.240 | 0.343 |
  | R16 | self | MPNet, sentence average | 0.304 | 0.493 | 0.371 | 0.234 | 0.350 |
  | R10 | self | BERT, mean vector | 0.234 | 0.507 | 0.376 | 0.207 | **0.331** |
  | Mean baseline | self | | 0.240 | 0.547 | 0.371 | 0.248 | 0.352 |

  Chosen alpha (R13 / R14 / R15 / R16): H 1000 / 1000 / 10000 / 1000, X 1000 / 3162 / 3162 / 10000,
  A 3162 / 3162 / 3162 / 1000000, C 1000 / 1000 / 1000 / 3162. R16's A is at the upper edge of the grid: that head
  predicts almost only the mean (no signal), so a wider grid would not change its score.

- **Validation r and R² (64 participants):** not optimistic, because alpha is chosen without the validation set.

  | | H | X | A | C | mean |
  |---|---|---|---|---|---|
  | R13 r | 0.439 | 0.587 | 0.543 | 0.364 | 0.483 |
  | R13 R² | 0.144 | 0.337 | 0.252 | 0.091 | 0.206 |
  | R14 r | 0.319 | 0.663 | 0.547 | 0.314 | 0.461 |
  | R14 R² | 0.032 | 0.381 | 0.271 | 0.013 | 0.174 |
  | R08 R² (BERT, observer) | 0.101 | 0.326 | 0.271 | 0.124 | 0.205 |
  | R15 r | 0.244 | 0.183 | 0.162 | 0.262 | 0.213 |
  | R15 R² | 0.044 | 0.018 | −0.010 | 0.031 | 0.021 |
  | R16 r | 0.051 | 0.392 | 0.153 | 0.250 | 0.212 |
  | R16 R² | −0.282 | 0.092 | −0.005 | 0.054 | −0.035 |
  | R10 R² (BERT, self) | 0.012 | 0.065 | −0.019 | 0.165 | 0.056 |

- **Learning curves:** none (no epochs).
- **What we learned:**
  - A general sentence transformer is no better than plain BERT here. On the observer ratings the whole-answer
    MPNet vector ties with BERT's mean vector (0.171 vs 0.171, r 0.48 for both); on the self-reports it is worse
    (0.343 vs 0.331, r 0.21 vs 0.24). Training on sentence similarity does not help to read personality from
    these answers.
  - Splitting into sentences changes which traits work. X improves: R14 has the best X of all runs (0.174, r 0.66;
    R08 0.190), and R16 the best self-report X (0.493, r 0.39). H and C get worse, to about the baseline (observer
    R² 0.03 and 0.01). A guess, not tested: Extraversion shows in how someone talks in every sentence, while H and
    C depend on what the whole story says, which an average of single sentences loses.
  - R16's H is far worse than the baseline (0.304 vs 0.240, R² −0.28, r 0.05): the alpha chosen on the training
    participants does not carry over to the validation participants. One fit on 64 participants can miss like
    this; do not read more into it.
  - Differences of a few thousandths in the mean (0.171 vs 0.176) are too small to separate with 64 validation
    participants (compare R04's seed SD of 0.006).
  - R13–R16 are the reference for SurveyBot3000: same architecture, same extraction, only the survey training
    differs.
- **Status:** done.

### R12: full fine-tuning on the self-reports, 2 seeds, 2026-12-09 11:30 (stopped)

- **Why:** the replication's own setup (R04: nothing frozen) on the self-reports, so the self-report models cover
  the same range as the observer models: frozen (R10), top layer (R11), everything trained (R12).
- **Branch / commit:** `self-reports`; script with `--target self` (not yet committed when this entry was
  written).
- **Command:** inside `screen`, `python replication/replication_script.py --target self` (all other settings as
  R04).
- **Changed vs. R04:** only the target: `H_self`, `X_self`, `A_self`, `C_self` instead of `p_*_observer`.
- **Machine / time:** Mac, CPU only; 296 and 321 min per seed (mean 309 min, ~15 min per epoch). Stopped by hand
  during the third seed, because the run took up too much of the laptop's memory. The two finished seeds are
  complete, because the script saves the results after every seed.
- **Results files:** `replication/results/2026-12-09_1130_self_scores.csv`, `_history.csv`, `_curves.png`. The
  plot was drawn afterwards with `python replication/report.py 2026-12-09_1130_self`, because the run stopped
  before its end. No `_r_r2.csv` (the script writes it only at the end of a run); r and R² below are averaged
  from `_scores.csv`.
- **Validation MSE at the best epoch (64 participants):**

  | Seed | Best epoch | H | X | A | C | mean |
  |---|---|---|---|---|---|---|
  | 0 | 3 | 0.231 | 0.533 | 0.359 | 0.249 | 0.343 |
  | 1 | 3 | 0.235 | 0.535 | 0.371 | 0.245 | 0.347 |
  | **Mean (SD)** | | **0.233** (0.003) | **0.534** (0.002) | **0.365** (0.009) | **0.247** (0.002) | **0.345** (0.003) |
  | R11, top layer only, mean of 3 seeds | 13–15 | 0.227 | 0.522 | 0.382 | 0.238 | 0.342 |
  | R10, frozen BERT (mean vector) + ridge | – | 0.234 | 0.507 | 0.376 | 0.207 | 0.331 |
  | Mean baseline (self-reports) | | 0.240 | 0.547 | 0.371 | 0.248 | 0.352 |

- **Validation r and R² at the best epoch (64 participants):** average (SD) over 2 seeds; optimistic, because
  the best epoch is chosen on the same participants.

  | | H | X | A | C | mean |
  |---|---|---|---|---|---|
  | r | 0.171 (0.000) | 0.168 (0.018) | 0.187 (0.032) | 0.197 (0.010) | 0.181 (0.001) |
  | R² | 0.019 (0.011) | 0.016 (0.003) | 0.012 (0.024) | 0.002 (0.009) | 0.012 (0.007) |
  | Mean baseline R² (self-reports) | −0.010 | −0.008 | −0.005 | −0.004 | −0.007 |

- **Learning curves (2 seeds):**

  ![Learning curves of R12](results/2026-12-09_1130_self_curves.png)

- **What we learned:**
  - Full fine-tuning overfits the self-reports within a few epochs. Both seeds keep epoch 3; after that the
    validation loss rises far above the mean baseline (0.447 per trait at epoch 20 against 0.352) while the
    training loss falls to 0.05. X rises the most (0.75 against a baseline of 0.547). R04 showed the same pattern
    on the observer ratings, but later (best epoch ~7): with less signal to learn, memorising starts sooner.
  - At the kept epoch the model barely beats the baseline (0.345 vs 0.352, R² 0.012): the weakest self-report
    model, even though its numbers are optimistic. Epoch 3 is a model that has hardly moved from the mean.
  - Same order as on the observer ratings, but clearer: the more of BERT is trained, the worse. Frozen + ridge
    (R10) 0.331, top layer (R11) 0.342, everything (R12) 0.345, baseline 0.352.
  - A has r 0.19 here (R10, R11: 0.06), but with 64 participants an r below about 0.25 cannot be told apart from 0.
  - The two seeds agree closely (0.343 and 0.347), so a third seed would hardly change these conclusions.
- **Status:** done (stopped after 2 of the planned seeds).

### R11: only the top encoder layer trained, on the self-reports, 3 seeds, 2026-12-08 21:48

- **Why:** the self-report counterpart of R06, so self and observer ratings can be compared with the same
  fine-tuned model (frozen probes: R09–R10).
- **Branch / commit:** `self-reports`; script with `--target self` (not yet committed when this entry was
  written).
- **Command:** inside `screen`, `python replication/replication_script.py --target self --frozen-layers 11 --seeds 3`
- **Changed vs. R06:** only the target: `H_self`, `X_self`, `A_self`, `C_self` instead of `p_*_observer`.
- **Machine / time:** Mac, CPU only; 125–162 min per seed (mean 147 min, like R06); 7.3 h in total.
- **Results files:** `replication/results/2026-12-08_2148_self_scores.csv`, `_r_r2.csv`, `_history.csv`,
  `_curves.png` (no `_vs_zhang.csv`: Zhang et al. predict observer ratings only)
- **Validation MSE at the best epoch (64 participants):**

  | Seed | Best epoch | H | X | A | C | mean |
  |---|---|---|---|---|---|---|
  | 0 | 13 | 0.224 | 0.525 | 0.378 | 0.236 | 0.341 |
  | 1 | 15 | 0.233 | 0.522 | 0.382 | 0.239 | 0.344 |
  | 2 | 14 | 0.224 | 0.519 | 0.387 | 0.240 | 0.342 |
  | **Mean (SD)** | | **0.227** (0.005) | **0.522** (0.003) | **0.382** (0.004) | **0.238** (0.002) | **0.342** (0.002) |
  | R10, frozen BERT (mean vector) + ridge | – | 0.234 | 0.507 | 0.376 | 0.207 | 0.331 |
  | Mean baseline (self-reports) | | 0.240 | 0.547 | 0.371 | 0.248 | 0.352 |

- **Validation r and R² at the best epoch (64 participants):** average (SD) over 3 seeds, from `_r_r2.csv`;
  optimistic, because the best epoch is chosen on the same participants.

  | | H | X | A | C | mean |
  |---|---|---|---|---|---|
  | r | 0.247 (0.061) | 0.219 (0.033) | 0.056 (0.056) | 0.256 (0.044) | 0.194 (0.005) |
  | R² | 0.043 (0.023) | 0.038 (0.006) | −0.035 (0.012) | 0.037 (0.010) | 0.021 (0.007) |
  | R06 R² (same model, observer ratings) | 0.159 | 0.312 | 0.204 | 0.070 | 0.186 |
  | Mean baseline R² (self-reports) | −0.010 | −0.008 | −0.005 | −0.004 | −0.007 |

- **Learning curves (3 seeds):**

  ![Learning curves of R11](results/2026-12-08_2148_self_curves.png)

- **What we learned:**
  - Only just better than the baseline (0.342 vs 0.352, R² 0.021) and worse than the frozen probe (R10: 0.331,
    R² 0.056), although R11's numbers are optimistic and R10's are not. As on the observer ratings, training a
    layer adds nothing over frozen BERT + ridge; here it is clearly worse (r 0.19 vs 0.24).
  - The same model explains far less of the self-reports than of the observer ratings (R² 0.021 vs 0.186 in R06),
    as the frozen probes showed (R09–R10).
  - A cannot be predicted: its validation loss is above the baseline in every epoch (0.375 at epoch 1, 0.392 at
    epoch 20, baseline 0.371) and r is 0.06, as in R10. H, X and C improve a little over the epochs.
  - No overfitting: the training loss stays above the validation loss in every epoch (0.36 vs 0.345 per trait at
    epoch 20; the training loss is measured with dropout on). The validation loss levels off from about epoch 10
    and the best epochs are 13–15. Unlike R06 on the observer ratings, which was still improving at epoch 20,
    more epochs would not help here.
- **Status:** done.

### R09–R10: frozen BERT + ridge head on the self-reports, 2026-12-08

- **Why:** first look at the twist: how well do the same transcripts predict what the participants say about
  themselves? Frozen probes first, because they take seconds.
- **Branch / commit:** `self-reports`; `probe.py` as in 29dc48d (it already had `--target self`).
- **Commands:** `python frozen_encoders/probe.py bert_base_cls --target self` (R09) and
  `python frozen_encoders/probe.py bert_base_mean --target self` (R10), on the embedding files of R07–R08.
- **Changed vs. R07–R08:** only the target: `H_self`, `X_self`, `A_self`, `C_self` instead of `p_*_observer`.
- **Results files:** `frozen_encoders/results/bert_base_cls_self_scores.csv`, `bert_base_mean_self_scores.csv`
- **Validation MSE (64 participants):** larger than the observer numbers for every model, the baseline included,
  because self-reports vary more. Compare with the observer runs on r and R² (next table), not on MSE.

  | Run | Vector | H | X | A | C | mean |
  |---|---|---|---|---|---|---|
  | R09 | [CLS] | 0.236 | 0.527 | 0.385 | 0.225 | 0.343 |
  | R10 | mean | 0.234 | 0.507 | 0.376 | 0.207 | **0.331** |
  | Mean baseline (self-reports) | | 0.240 | 0.547 | 0.371 | 0.248 | 0.352 |

  Chosen alpha (R09 / R10): H 31623 / 3162, X 10000 / 10000, A 10000 / 10000, C 3162 / 3162. Mostly larger than
  for the observer ratings: the cross-validation keeps the predictions closer to the mean, as expected when there
  is less signal. None at the edge of the grid.

- **Validation r and R² (64 participants):**

  | | H | X | A | C | mean |
  |---|---|---|---|---|---|
  | R09 r | 0.180 | 0.194 | −0.008 | 0.319 | 0.171 |
  | R09 R² | 0.006 | 0.028 | −0.044 | 0.090 | 0.020 |
  | R10 r | 0.187 | 0.271 | 0.057 | 0.433 | 0.237 |
  | R10 R² | 0.012 | 0.065 | −0.019 | 0.165 | 0.056 |
  | R08 R² (same model, observer ratings) | 0.101 | 0.326 | 0.271 | 0.124 | 0.205 |
  | Mean baseline R² (self-reports) | −0.010 | −0.008 | −0.005 | −0.004 | −0.007 |

- **Learning curves:** none (no epochs).
- **What we learned:**
  - The self-reports are much harder to predict: R² 0.056 against 0.205 for the same model on the observer
    ratings (r 0.24 vs 0.48). This fits the data: the observers rated these very interviews, while the
    self-reports come from a questionnaire, and across all participants self-report and observer rating correlate
    only 0.22 (H) to 0.42 (X).
  - The traits change places. C, the hardest observer trait for the fine-tuned models, is the best-predicted
    self-report (R10: r 0.43, R² 0.165). A, well predicted for the observers (R² 0.271), is not predictable at all
    here (r 0.06, MSE above the baseline). X drops from R² 0.326 to 0.065.
  - With 64 participants, an r below about 0.25 cannot be told apart from 0 (95 % interval roughly ± 0.25). Only
    C is clearly above 0; X is borderline.
  - Mean pooling beats [CLS] again, on every trait.
- **Status:** done.

### R07–R08: frozen BERT + ridge head, no fine-tuning, 2026-12-08

- **Why:** R05 and R06 suggest that fine-tuning BERT adds little. R07–R08 test the extreme case: BERT is not
  trained at all. It is also the setup for other encoders (SurveyBot3000): the same probe on other vectors.
- **Branch / commit:** `TryoutSession`, 29dc48d (`frozen_encoders/`).
- **Commands:** `python frozen_encoders/extract_bert.py` (once; writes both vector files to `data/embeddings/`,
  git-ignored), then `python frozen_encoders/probe.py bert_base_cls` (R07) and
  `python frozen_encoders/probe.py bert_base_mean` (R08).
- **Model:** pretrained `bert_base_en_uncased`, frozen; same cleaning, 512-token limit and routing (q3 → H, …) as
  the replication. Each answer becomes one 768-number vector: R07 the [CLS] vector (what the replication's heads
  read), R08 the mean over the answer's tokens (padding left out). One ridge regression per trait (NumPy),
  features standardised on the training set, alpha chosen by 5-fold cross-validation on the training set only
  (grid 10^-1 to 10^6). Deterministic: no seeds.
- **Machine / time:** Mac, CPU only. The extraction is one forward pass over the 2,584 answers (it ran while R06
  was training); each probe takes seconds.
- **Results files:** `frozen_encoders/results/bert_base_cls_observer_scores.csv`, `bert_base_mean_observer_scores.csv`
- **Validation MSE (64 participants):**

  | Run | Vector | H | X | A | C | mean |
  |---|---|---|---|---|---|---|
  | R07 | [CLS] | 0.170 | 0.210 | 0.181 | 0.171 | 0.183 |
  | R08 | mean | 0.171 | 0.190 | 0.159 | 0.165 | **0.171** |
  | R04, mean of 4 seeds | full fine-tuning | 0.172 | 0.176 | 0.163 | 0.183 | 0.174 |
  | Mean baseline | | 0.196 | 0.282 | 0.222 | 0.190 | 0.223 |

  Chosen alpha (R07 / R08): H 3162 / 1000, X 1000 / 3162, A 3162 / 1000, C 3162 / 3162. None at the edge of the
  grid.

- **Validation r and R² (64 participants):** unlike the fine-tuned runs these are not optimistic, because alpha is
  chosen without looking at the validation set.

  | | H | X | A | C | mean |
  |---|---|---|---|---|---|
  | R07 r | 0.428 | 0.504 | 0.430 | 0.322 | 0.421 |
  | R07 R² | 0.101 | 0.254 | 0.173 | 0.092 | 0.155 |
  | R08 r | 0.426 | 0.589 | 0.523 | 0.373 | 0.478 |
  | R08 R² | 0.101 | 0.326 | 0.271 | 0.124 | 0.205 |
  | Mean baseline R² | −0.036 | −0.000 | −0.013 | −0.010 | −0.015 |

- **Learning curves:** none (no epochs; the ridge head is solved in one step).
- **What we learned:**
  - A frozen BERT with mean pooling (R08) is as good as full fine-tuning: 0.171 against 0.174 ± 0.006 (R04), with
    the best r (0.48) and R² (0.21) of all runs so far. The difference to R04 lies within R04's seed spread, so
    "as good", not "better", and R08 is a single deterministic fit. It needs one forward pass instead of ~18 h of
    training.
  - Mean pooling beats [CLS] on X, A and C and ties on H: without fine-tuning, the [CLS] vector is a weak summary
    of a text.
  - Best C of all runs (0.165 vs 0.190, r 0.37): q6 does carry signal about C; the fine-tuned models overfit it.
- **Status:** done.

### R06: only the top encoder layer trained, 3 seeds, 2026-12-08 13:43

- **Why:** R05 (8 layers frozen) overfit less at the same score, but had 1 seed only. R06 tests the cheapest
  fine-tuned variant: is one trainable layer above an otherwise frozen BERT enough?
- **Branch / commit:** `TryoutSession`; script as in 35dbe9b; results committed in 29dc48d.
- **Command:** inside `screen`, `python replication/replication_script.py --seeds 3 --epochs 20 --frozen-layers 11`
- **Changed vs. R04:** embeddings and encoder layers 0–10 frozen: 7.7 M of 109.5 M parameters trainable (0.6 M
  of them BERT's unused pooler). Unchanged: 20 epochs, heads, [CLS], learning rate 1e-5, batch 1 × 32
  accumulation steps, best-epoch selection.
- **Machine / time:** Mac, CPU only; 135–154 min per seed (mean 146 min, ~7.3 min per epoch); 7.3 h in total.
- **Results files:** `replication/results/2026-12-08_1343_scores.csv`, `_r_r2.csv`, `_history.csv`, `_curves.png`,
  `_vs_zhang.csv`
- **Validation MSE at the best epoch (64 participants):**

  | Seed | Best epoch | H | X | A | C | mean |
  |---|---|---|---|---|---|---|
  | 0 | 20 | 0.158 | 0.189 | 0.173 | 0.187 | 0.176 |
  | 1 | 20 | 0.166 | 0.198 | 0.172 | 0.168 | 0.176 |
  | 2 | 18 | 0.155 | 0.195 | 0.178 | 0.171 | 0.175 |
  | **Mean (SD)** | | **0.159** (0.006) | **0.194** (0.005) | **0.174** (0.003) | **0.175** (0.010) | **0.176** (0.001) |
  | R04, mean of 4 seeds | 7 (3 of 4) | 0.172 | 0.176 | 0.163 | 0.183 | 0.174 |
  | Mean baseline | | 0.196 | 0.282 | 0.222 | 0.190 | 0.223 |

- **Validation r and R² at the best epoch (64 participants):** average (SD) over 3 seeds; optimistic, because the
  best epoch is chosen on the same participants.

  | | H | X | A | C | mean |
  |---|---|---|---|---|---|
  | r | 0.423 (0.068) | 0.565 (0.016) | 0.468 (0.029) | 0.296 (0.063) | 0.438 (0.013) |
  | R² | 0.159 (0.031) | 0.312 (0.017) | 0.204 (0.016) | 0.070 (0.054) | 0.186 (0.007) |
  | Mean baseline R² | −0.036 | −0.000 | −0.013 | −0.010 | −0.015 |

- **Learning curves (3 seeds):**

  ![Learning curves of R06](results/2026-12-08_1343_curves.png)

- **What we learned:**
  - Same score as R04 and R05 (0.176 vs 0.174 ± 0.006), with a fourteenth of the trainable weights and about half
    of R04's time per seed. The seeds agree closely on the mean (SD 0.001); per trait they differ more (SD
    0.003–0.010).
  - Hardly any overfitting: at epoch 20 the training loss is 0.158 per trait and the validation loss 0.176
    (averages over seeds; R04's training loss fell to ~0.025).
  - Not finished: best epochs 20, 20 and 18, and the validation loss still falls at epoch 20 (0.226 per trait at
    epoch 1, 0.176 at epoch 20). More epochs would probably lower it a little further.
  - C beats the mean baseline on all 3 seeds (0.175 vs 0.190). Its validation loss falls slowly over all 20 epochs
    (0.196 to 0.175), while in R04 and R05 it stayed flat at ~0.19.
  - Preview against Zhang et al. (our validation vs their test set, 95 % bootstrap CI): no clear difference on
    the mean (0.176 vs 0.187) and on H; ours lower on X (0.194 vs 0.292) and C (0.175 vs 0.250), higher on A
    (0.174 vs 0.090). Like R05, except that C is now clearly lower too (R05: no clear difference).
- **Status:** done.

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

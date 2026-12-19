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
| R42 | 2026-12-16 | Personality BERT, lower 8 layers + embeddings frozen, extra seed 2 for R37 | `--first-seed 2 --seeds 1 --epochs 10 --frozen-layers 8` | 1 × 10 | 183 min | 0.169 (seed 2) | 0.145 / 0.172 / 0.185 / 0.174 | done (logged on 2026-12-18 from the results files) |
| R41 | 2026-12-15 | Personality BERT, lower 8 layers + embeddings frozen, extra seed 1 for R37 | `--first-seed 1 --seeds 1 --epochs 10 --frozen-layers 8` | 1 × 10 | 181 min | 0.173 (seed 1) | 0.172 / 0.181 / 0.173 / 0.166 | done (logged on 2026-12-18 from the results files) |
| R40 | 2026-12-15 | 95 % bootstrap CIs of the final test scores (R29–R36, R38–R39; the same models refitted, no new test evaluation) | `frozen_encoders/test_ci.py` | – (10,000 bootstrap samples) | 79 s | – (test CIs, see R40) | – | done |
| R39 | 2026-12-13 | **Final test:** Lunaria construct vector (2,560) + ridge, **self-reports** (as R27) | `frozen_encoders/probe.py lunaria_construct --target self --final` | – (no seeds, no epochs) | seconds | **test 0.439** (self; val 0.332; test baseline 0.478) | test 0.404 / 0.630 / 0.437 / 0.286 | done (logged on 2026-12-15 from the results file) |
| R38 | 2026-12-13 | **Final test:** Lunaria construct vector (2,560) + ridge (as R23) | `frozen_encoders/probe.py lunaria_construct --final` | – (no seeds, no epochs) | seconds | **test 0.166** (val 0.150; test baseline 0.232) | test 0.177 / 0.204 / 0.164 / 0.120 | done (logged on 2026-12-15 from the results file) |
| R37 | 2026-12-13 | Personality BERT, lower 8 layers + embeddings frozen, 20 epochs (R05 with the same length as R04 and R06) | `--seeds 1 --epochs 20 --frozen-layers 8`, in `screen` | 1 × 20 | 164 min | **0.166** (1 seed) | 0.152 / 0.168 / 0.157 / 0.188 | done |
| R36 | 2026-12-11 | **Final test:** frozen all-mpnet-base-v2, whole answer + ridge, **self-reports** (as R15) | `frozen_encoders/probe.py mpnet_full --target self --final` | – (no seeds, no epochs) | seconds | **test 0.461** (self; val 0.343; test baseline 0.478) | test 0.413 / 0.640 / 0.475 / 0.315 | done |
| R35 | 2026-12-11 | **Final test:** frozen all-mpnet-base-v2, whole answer + ridge (as R13) | `frozen_encoders/probe.py mpnet_full --final` | – (no seeds, no epochs) | seconds | **test 0.180** (val 0.171; test baseline 0.232) | test 0.186 / 0.203 / 0.178 / 0.151 | done |
| R34 | 2026-12-11 | **Final test:** frozen BERT, mean vector + ridge, **self-reports** (as R10) | `frozen_encoders/probe.py bert_base_mean --target self --final` | – (no seeds, no epochs) | seconds | **test 0.463** (self; val 0.331; test baseline 0.478) | test 0.438 / 0.646 / 0.446 / 0.324 | done |
| R33 | 2026-12-11 | **Final test:** frozen SurveyBot3000, whole answer + ridge, **self-reports** (as R19) | `frozen_encoders/probe.py surveybot_full --target self --final` | – (no seeds, no epochs) | seconds | **test 0.438** (self; val 0.321; test baseline 0.478) | test 0.415 / 0.608 / 0.442 / 0.286 | done |
| R32 | 2026-12-11 | **Final test:** frozen BERT, mean vector + ridge (as R08) | `frozen_encoders/probe.py bert_base_mean --final` | – (no seeds, no epochs) | seconds | **test 0.194** (val 0.171; test baseline 0.232) | test 0.188 / 0.219 / 0.199 / 0.170 | done |
| R31 | 2026-12-11 | **Final test:** frozen SurveyBot3000, whole answer + ridge (as R17) | `frozen_encoders/probe.py surveybot_full --final` | – (no seeds, no epochs) | seconds | **test 0.160** (val 0.152; test baseline 0.232) | test 0.172 / 0.167 / 0.158 / 0.142 | done |
| R30 | 2026-12-11 | **Final test:** Lunaria items + ridge, **self-reports** (as R26) | `frozen_encoders/probe.py lunaria_items --target self --final` | – (no seeds, no epochs) | seconds | **test 0.438** (self; val 0.327; test baseline 0.478) | test 0.410 / 0.639 / 0.425 / 0.278 | done |
| R29 | 2026-12-11 | **Final test:** Lunaria items + ridge (as R22) | `frozen_encoders/probe.py lunaria_items --final` | – (no seeds, no epochs) | seconds | **test 0.162** (val 0.139; test baseline 0.232) | test 0.175 / 0.188 / 0.164 / 0.120 | done |
| R28 | 2026-12-11 | Lunaria named features (1,556) + ridge, **self-reports** | `frozen_encoders/probe.py lunaria_named --target self` | – (no seeds, no epochs) | seconds | 0.336 (self; baseline 0.352) | 0.251 / 0.502 / 0.367 / 0.224 | done |
| R27 | 2026-12-11 | Lunaria construct vector (2,560) + ridge, **self-reports** | `frozen_encoders/probe.py lunaria_construct --target self` | – (no seeds, no epochs) | seconds | 0.332 (self; baseline 0.352) | 0.263 / 0.475 / 0.345 / 0.244 | done |
| R26 | 2026-12-11 | Lunaria item correlations (240) + ridge, **self-reports** | `frozen_encoders/probe.py lunaria_items --target self` | – (no seeds, no epochs) | seconds | **0.327** (self; baseline 0.352) | 0.249 / 0.472 / 0.341 / 0.247 | done |
| R25 | 2026-12-11 | Lunaria facet correlations (24) + ridge, **self-reports** | `frozen_encoders/probe.py lunaria_facets --target self` | – (no seeds, no epochs) | seconds | 0.335 (self; baseline 0.352) | 0.256 / 0.476 / 0.349 / 0.256 | done |
| R24 | 2026-12-11 | Lunaria named features (1,556) + ridge | `frozen_encoders/probe.py lunaria_named` | – (no seeds, no epochs) | seconds | 0.145 | 0.165 / 0.163 / 0.135 / 0.118 | done |
| R23 | 2026-12-11 | Lunaria construct vector (2,560) + ridge | `frozen_encoders/probe.py lunaria_construct` | – (no seeds, no epochs) | seconds | 0.150 | 0.155 / 0.172 / 0.134 / 0.140 | done |
| R22 | 2026-12-11 | Lunaria item correlations (240) + ridge | `frozen_encoders/probe.py lunaria_items` | – (no seeds, no epochs) | seconds | **0.139** | 0.146 / 0.142 / 0.136 / 0.130 | done |
| R21 | 2026-12-11 | Lunaria facet correlations (24) + ridge | `frozen_encoders/extract_lunaria.py` (API, ~8 h, once), then `probe.py lunaria_facets` | – (no seeds, no epochs) | seconds (+ one extraction) | 0.144 | 0.145 / 0.146 / 0.147 / 0.137 | done |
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

## Conclusions so far (after R40, 2026-12-15)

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
13. **Lunaria's predicted item correlations are the best observer features so far (R21–R24).** All four Lunaria
    feature sets beat SurveyBot3000 (0.152) on the observer ratings: items 0.139 (R² 0.35, r 0.63), facets 0.144,
    named 0.145, construct 0.150 (baseline 0.223). 24 facet correlations, each with a name (e.g. "Sincerity"),
    do almost as well as the 240 items and better than any 768-number vector. Lunaria also improves H, which
    SurveyBot did not (r 0.59 vs 0.39), and named features give the best C of all runs (0.118, r 0.61).
    **On the self-reports Lunaria does not help (R25–R28):** 0.327–0.336 vs SurveyBot 0.317; H self-reports stay
    unpredictable (r 0.02–0.09). Caution: four variants compared on the same 64 validation participants, so the
    best one is slightly optimistic; the test run decides.

14. **On the test set, Lunaria and SurveyBot3000 tie (R29–R32, 130 participants, scored once).** Observer test
    MSE: Lunaria items 0.162 (R² 0.27, r 0.55), SurveyBot3000 0.160 (R² 0.27, r 0.54), frozen BERT 0.194 (R² 0.12),
    mean baseline 0.232, Zhang et al.'s Personality BERT 0.187. Lunaria's validation lead (0.139 vs 0.152) does not
    hold: it was partly the noise of 64 participants and the choice of the best of four variants (conclusion 13).
    Both survey-trained models beat frozen BERT and Zhang's score; Lunaria is best on C (0.120, r 0.66),
    SurveyBot on X and A. Like the replication preview (conclusion 3), we beat Zhang clearly on X and C and do
    worse on H and A. **Self-reports (R30, R33, R34):** Lunaria 0.438 (R² 0.09, r 0.30) and SurveyBot3000 0.438
    (R² 0.08, r 0.28) tie again, frozen BERT 0.463 (R² 0.02, r 0.18), baseline 0.478. The transcripts predict
    the observer ratings about three times better (R² 0.27) than the self-reports.
15. **The survey training helps on the test set too (R31 vs R35).** SurveyBot3000 beats its own base model,
    all-mpnet-base-v2, on both targets: observer 0.160 vs 0.180 (R² 0.27 vs 0.19), self-reports 0.438 vs 0.461
    (R² 0.08 vs 0.03), and on all four observer traits. On the self-reports MPNet is no better than frozen BERT
    (0.461 vs 0.463); on the observer ratings it is a little better (0.180 vs 0.194). So conclusion 12 holds on
    data no model was chosen on.
16. **With 95 % CIs, the main findings hold; the fine ones do not (R40, paired bootstrap, 130 test participants).**
    The CI of a single model's mean test MSE is wide (about ±0.03), so the CIs of most models overlap. The paired
    differences are much narrower (same participants in every model), and they show: every observer model beats
    the mean baseline; the survey-trained encoders beat their base model (SurveyBot3000 − MPNet: observer −0.020
    [−0.032, −0.008], self −0.023 [−0.038, −0.008]) and frozen BERT; Lunaria and SurveyBot3000 tie (observer
    +0.002 [−0.011, 0.015], self 0.000 [−0.013, 0.013]). On the self-reports only the survey-trained models beat
    the baseline (MPNet −0.017 [−0.037, 0.003] and frozen BERT −0.015 [−0.035, 0.003] do not). Observer ratings
    are predicted far better than self-reports (mean R² 0.27 [0.18, 0.33] vs 0.08 [0.03, 0.11], SurveyBot3000).
    Not decidable with 130 participants: Lunaria vs SurveyBot3000, most single-trait differences between models,
    and the comparison with Zhang et al.'s mean (no CI reported; 0.187 lies inside Lunaria's CI).

**Next steps**

- R06 was still improving at epoch 20. Optional: more epochs (e.g. `--epochs 40 --frozen-layers 11`) to see where
  it levels off. This changes the replication's 20 epochs, so it is a variant, not the replication.
- Final test evaluation of the replication. The script does not save trained weights, so `--final` trains all
  seeds again before scoring the test set (~4.4 h per seed; `--final --seeds 4` matches R04). Saving the best
  weights per seed locally (git-ignored, never committed) would avoid that; this belongs on a separate branch.
- Twist: the self-report runs are done (frozen R09–R10, top layer R11, full fine-tuning R12). Still open: the
  two-head model (observer + self).
- Final test runs are done (R29–R36): `lunaria_items`, `surveybot_full`, `mpnet_full` and `bert_base_mean`, each
  for the observer ratings and the self-reports. Each has seen the test set once; report all eight, not only the
  best.
- **Decision (2026-12-11): no fine-tuned model gets a final run.** On the validation set fine-tuning adds
  nothing over frozen BERT (conclusion 8: all fine-tuned runs 0.173–0.176, frozen BERT + ridge 0.171), so the
  BERT test score is frozen BERT, mean vector + ridge (R32, test 0.194). A final run of R06
  (`--final --frozen-layers 11 --seeds 3`) was started and stopped by hand before its first seed finished:
  no test score was computed. A full fine-tuning final run (`--final --seeds 4`) that started by mistake right
  after it was stopped within minutes, also before any test score. Full fine-tuning (R04, the spec) and R06 are
  reported with validation scores only.
- Self-report test runs: the same version per encoder as for the observer ratings (`surveybot_full`,
  `mpnet_full`, `bert_base_mean`, `lunaria_items`), so each encoder is one model for both targets. MPNet is
  scored as the control for SurveyBot3000 (same model without the survey training).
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

### R41–R42: two extra seeds for the 8-frozen-layer model, 2026-12-15 and 2026-12-16

- **Why:** R37 (8 of 12 encoder layers frozen) had one seed; the other fine-tuned variants had three or four.
- **Branch / commit:** `extra-seeds-4of12` (merged); new option `--first-seed`, so the extra runs use seeds 1 and
  2 instead of repeating seed 0.
- **Command (from the results files):** `python replication/replication_script.py --first-seed 1 --seeds 1
  --epochs 10 --frozen-layers 8` (R41) and the same with `--first-seed 2` (R42).
- **Changed vs. R37:** 10 instead of 20 epochs (to save time; R37's best epoch was 13, R05's 9).
- **Machine / time:** CPU only; 181 and 183 min.
- **Validation MSE:** R41 0.173 (H / X / A / C 0.172 / 0.181 / 0.173 / 0.166, best epoch 10), R42 0.169
  (0.145 / 0.172 / 0.185 / 0.174, best epoch 9). Mean of R37, R41 and R42: **0.169**. Mean r 0.457 and 0.493,
  mean R² 0.196 and 0.214.
- **Results files:** `replication/results/2026-12-15_2311_*` and `2026-12-16_1111_*`.
- **What we learned:** the three seeds lie within 0.007 of each other, so R37's single seed was representative.
  With 8 layers frozen the model is as good as with 0 or 11 frozen (R04 0.174, R06 0.176) and as frozen BERT
  with a ridge head (R08 0.171): conclusion 8 holds. Both seeds still had their best epoch at or near the last
  one, so 10 epochs were slightly too few for them.
- **Status:** done.

### R40: 95 % bootstrap CIs of the final test scores, 2026-12-15

- **Why:** the test scores are single numbers from 130 participants. The CIs show which differences between the
  models hold beyond the choice of test participants.
- **Command:** `python frozen_encoders/test_ci.py`
- **What it does:** refits the ten final models (R29–R36, R38–R39) exactly as `probe.py --final` did and checks
  that the alpha and the test MSE equal the saved ones (all ten did, otherwise the script stops), so these are
  the same predictions, not a new test evaluation. Then 10,000 bootstrap samples of the 130 test participants,
  the same samples for every model, trait and target (paired); 95 % CI = 2.5th to 97.5th percentile. The CIs
  cover the choice of test participants only; the fitted models are held fixed.
- **Machine / time:** Mac, CPU only; 79 s.
- **Results files:** `frozen_encoders/results/test_ci.csv` (MSE, r and R² with CI per model, trait and mean),
  `test_ci_differences.csv` (MSE difference of every pair of models, per trait and mean, with CI)
- **Test MSE with 95 % CI (130 participants):**

  | Run | Target | Model | H | X | A | C | mean | mean R² |
  |---|---|---|---|---|---|---|---|---|
  | R29 | observer | Lunaria items + ridge | 0.175 [0.139, 0.213] | 0.188 [0.133, 0.251] | 0.164 [0.129, 0.202] | 0.120 [0.083, 0.161] | 0.162 [0.135, 0.191] | 0.268 [0.175, 0.334] |
  | R38 | observer | Lunaria construct + ridge | 0.177 [0.141, 0.215] | 0.204 [0.146, 0.271] | 0.164 [0.129, 0.201] | 0.120 [0.086, 0.160] | 0.166 [0.139, 0.196] | 0.253 [0.163, 0.315] |
  | R31 | observer | SurveyBot3000, whole answer + ridge | 0.172 [0.136, 0.211] | 0.167 [0.125, 0.215] | 0.158 [0.122, 0.199] | 0.143 [0.106, 0.183] | 0.160 [0.136, 0.186] | 0.269 [0.182, 0.328] |
  | R35 | observer | all-mpnet-base-v2, whole answer + ridge | 0.186 [0.149, 0.226] | 0.203 [0.143, 0.276] | 0.178 [0.135, 0.229] | 0.152 [0.114, 0.193] | 0.180 [0.150, 0.213] | 0.185 [0.098, 0.250] |
  | R32 | observer | frozen BERT, mean vector + ridge | 0.188 [0.150, 0.227] | 0.219 [0.157, 0.289] | 0.199 [0.154, 0.248] | 0.170 [0.127, 0.219] | 0.194 [0.163, 0.228] | 0.120 [0.024, 0.187] |
  | | observer | Mean baseline (test) | 0.212 [0.169, 0.258] | 0.297 [0.221, 0.384] | 0.208 [0.167, 0.254] | 0.211 [0.163, 0.266] | 0.232 [0.196, 0.272] | −0.039 |
  | | observer | Zhang et al. (2026), Table 5 (no CI) | 0.117 | 0.292 | 0.090 | 0.250 | 0.187 | |
  | R30 | self | Lunaria items + ridge | 0.411 [0.326, 0.501] | 0.639 [0.509, 0.779] | 0.425 [0.330, 0.528] | 0.278 [0.212, 0.352] | 0.438 [0.373, 0.507] | 0.085 [0.034, 0.117] |
  | R39 | self | Lunaria construct + ridge | 0.404 [0.321, 0.493] | 0.630 [0.500, 0.769] | 0.437 [0.339, 0.544] | 0.286 [0.221, 0.359] | 0.439 [0.374, 0.509] | 0.079 [0.032, 0.107] |
  | R33 | self | SurveyBot3000, whole answer + ridge | 0.415 [0.327, 0.509] | 0.608 [0.481, 0.742] | 0.442 [0.341, 0.552] | 0.286 [0.223, 0.355] | 0.438 [0.372, 0.507] | 0.078 [0.032, 0.105] |
  | R36 | self | all-mpnet-base-v2, whole answer + ridge | 0.414 [0.324, 0.510] | 0.640 [0.502, 0.786] | 0.475 [0.361, 0.602] | 0.315 [0.248, 0.389] | 0.461 [0.391, 0.536] | 0.027 [−0.030, 0.064] |
  | R34 | self | frozen BERT, mean vector + ridge | 0.438 [0.346, 0.538] | 0.646 [0.512, 0.789] | 0.446 [0.347, 0.555] | 0.324 [0.251, 0.406] | 0.463 [0.395, 0.535] | 0.021 [−0.031, 0.056] |
  | | self | Mean baseline (test) | 0.425 [0.337, 0.520] | 0.703 [0.562, 0.849] | 0.449 [0.348, 0.560] | 0.337 [0.260, 0.422] | 0.478 [0.408, 0.553] | −0.004 |

  A few point values differ by 0.001 from the R29–R36 table: that table rounded the 4-decimal results file a
  second time; these come from the unrounded scores.

- **Which models beat the mean baseline (paired MSE difference, CI without 0):**

  | Target | Model | H | X | A | C | mean |
  |---|---|---|---|---|---|---|
  | observer | Lunaria items, Lunaria construct, SurveyBot3000 | yes | yes | yes | yes | yes |
  | observer | all-mpnet-base-v2 | no | yes | yes | yes | yes |
  | observer | frozen BERT | no | yes | no | yes | yes |
  | self | Lunaria items, Lunaria construct, SurveyBot3000 | no | yes | no | yes | yes |
  | self | all-mpnet-base-v2, frozen BERT | no | yes | no | no | no |

- **What we learned:** see conclusion 16. Caution: 30 pairwise comparisons of the mean (15 per target) were
  made, so a "clear" difference whose CI ends right next to 0 is weak evidence: Lunaria items − MPNet (observer
  [−0.035, −0.001], self [−0.043, −0.002]), MPNet − frozen BERT (observer [−0.027, −0.001]), MPNet − Lunaria
  construct (self [+0.001, +0.042]).
- **Status:** done.

### R38–R39: final test runs of the Lunaria construct vector, 2026-12-13

- **What:** the test set scored once with `probe.py lunaria_construct --final` (R38, observer) and
  `--target self --final` (R39), the same models as R23 and R27. Logged on 2026-12-15 from the results files
  `frozen_encoders/results/lunaria_construct_<observer|self>_final_scores.csv`; run after R29–R36, whose test
  scores were already known.
- **Test MSE:** observer 0.166 (H / X / A / C 0.177 / 0.204 / 0.164 / 0.120; r 0.536, R² 0.253), self 0.439
  (0.404 / 0.630 / 0.437 / 0.286; r 0.292, R² 0.079). CIs in R40.
- **Status:** done.

### R37: lower 8 layers frozen, 20 epochs, 2026-12-13 18:10

- **Why:** R05 ran 10 epochs only, R04 and R06 ran 20. With the same length, the four frozen-layer variants (0, 8,
  11 and 12 of 12 layers frozen: R04, R37, R06, R08) can be compared directly. R05's validation loss was still
  falling at epoch 9.
- **Branch / commit:** `r37-frozen8-20epochs`; script unchanged.
- **Command:** inside `screen`, `python replication/replication_script.py --seeds 1 --epochs 20 --frozen-layers 8`
- **Changed vs. R05:** 20 epochs instead of 10. Unchanged: seed 0, embeddings and the lower 8 of 12 encoder layers
  frozen (28.9 M of 109.5 M parameters trainable), heads, [CLS], learning rate 1e-5, batch 1 × 32 accumulation
  steps, best-epoch selection.
- **Machine / time:** Mac, CPU only; 164 min (~8.2 min per epoch).
- **Results files:** `replication/results/2026-12-13_1810_scores.csv`, `_r_r2.csv`, `_history.csv`, `_curves.png`,
  `_vs_zhang.csv`
- **Validation MSE at the best epoch (64 participants):**

  | Seed | Best epoch | H | X | A | C | mean |
  |---|---|---|---|---|---|---|
  | 0 | 13 | 0.152 | 0.168 | 0.157 | 0.188 | **0.166** |
  | R05, 10 epochs, seed 0 | 9 | 0.155 | 0.178 | 0.167 | 0.191 | 0.173 |
  | R04, mean of 4 seeds | 7 (3 of 4) | 0.172 | 0.176 | 0.163 | 0.183 | 0.174 |
  | Mean baseline | | 0.196 | 0.282 | 0.222 | 0.190 | 0.223 |

- **Validation r and R² at the best epoch (64 participants):** one seed, so no SD; optimistic, because the best
  epoch is chosen on the same participants.

  | | H | X | A | C | mean |
  |---|---|---|---|---|---|
  | r | 0.455 | 0.637 | 0.537 | 0.251 | 0.470 |
  | R² | 0.198 | 0.405 | 0.282 | −0.000 | 0.221 |
  | Mean baseline R² | −0.036 | −0.000 | −0.013 | −0.010 | −0.015 |

- **Learning curves (1 seed):**

  ![Learning curves of R37](results/2026-12-13_1810_curves.png)

- **What we learned:**
  - Lowest validation mean of the BERT runs so far (0.166; R05 0.173, R04 0.174 ± 0.006, frozen R08 0.171, R06
    0.176 ± 0.001), but one seed only, and the gap to the others is about one seed SD of R04: not a clear
    improvement.
  - The longer run found a slightly better epoch: the validation loss per trait stays at ~0.173 over epochs 9–12,
    reaches 0.166 at epoch 13, then rises again (0.177 at epoch 20) while the training loss keeps falling (0.124 at
    epoch 13, 0.086 at epoch 20). Overfitting starts after epoch 13, later and weaker than in R04 (training loss
    ~0.025 at epoch 20).
  - C stays at the mean baseline (0.188 vs 0.190, R² 0.00), as in R05 (0.191).
  - Preview against Zhang et al. (our validation vs their test set, 95 % bootstrap CI): no clear difference on the
    mean (0.166 vs 0.187), H and C; ours lower on X (0.168 vs 0.292), higher on A (0.157 vs 0.090). Same pattern
    as R05.
- **Status:** done.

### R29–R36: final test runs of the frozen models, 2026-12-11

- **What:** the test set (130 participants) scored once per model with `probe.py <name> --final`. The ridge heads
  are fitted on the training participants with the alpha chosen by cross-validation, as in R08, R17, R22 and R26;
  the validation scores in the final files equal those runs, so the models are the same.
- **Commands:** `python frozen_encoders/probe.py lunaria_items --final` (R29), `lunaria_items --target self --final`
  (R30), `surveybot_full --final` (R31), `bert_base_mean --final` (R32), `surveybot_full --target self --final`
  (R33), `bert_base_mean --target self --final` (R34), `mpnet_full --final` (R35), `mpnet_full --target self --final`
  (R36).
- **Lunaria:** `lunaria-v0-2438e09`, revision `0abea8af3b3329578633ea39d73f53594245090e`.
- **Results files:** `frozen_encoders/results/<name>_<target>_final_scores.csv`
- **Test MSE (130 participants):**

  | Run | Target | Model | H | X | A | C | mean |
  |---|---|---|---|---|---|---|---|
  | R29 | observer | Lunaria items + ridge | 0.175 | 0.188 | 0.164 | **0.120** | 0.162 |
  | R31 | observer | SurveyBot3000, whole answer + ridge | 0.172 | **0.167** | **0.158** | 0.142 | **0.160** |
  | R35 | observer | all-mpnet-base-v2, whole answer + ridge | 0.186 | 0.203 | 0.178 | 0.151 | 0.180 |
  | R32 | observer | frozen BERT, mean vector + ridge | 0.188 | 0.219 | 0.199 | 0.170 | 0.194 |
  | Zhang et al. (2026), Table 5 | observer | Personality BERT | 0.117 | 0.292 | 0.090 | 0.250 | 0.187 |
  | Mean baseline (test) | observer | | 0.212 | 0.297 | 0.208 | 0.211 | 0.232 |
  | R30 | self | Lunaria items + ridge | 0.410 | 0.639 | **0.425** | **0.278** | **0.438** |
  | R33 | self | SurveyBot3000, whole answer + ridge | 0.415 | **0.608** | 0.442 | 0.286 | **0.438** |
  | R36 | self | all-mpnet-base-v2, whole answer + ridge | 0.413 | 0.640 | 0.475 | 0.315 | 0.461 |
  | R34 | self | frozen BERT, mean vector + ridge | 0.438 | 0.646 | 0.446 | 0.324 | 0.463 |
  | Mean baseline (test) | self | | 0.425 | 0.703 | 0.449 | 0.337 | 0.478 |

- **Test r and R² (130 participants):**

  | | H | X | A | C | mean |
  |---|---|---|---|---|---|
  | R29 r | 0.449 | 0.602 | 0.479 | 0.662 | 0.548 |
  | R29 R² | 0.113 | 0.348 | 0.190 | 0.421 | 0.268 |
  | R31 r | 0.408 | 0.683 | 0.496 | 0.573 | 0.540 |
  | R31 R² | 0.126 | 0.420 | 0.221 | 0.309 | 0.269 |
  | R35 r | 0.336 | 0.558 | 0.387 | 0.525 | 0.451 |
  | R35 R² | 0.056 | 0.295 | 0.124 | 0.266 | 0.185 |
  | R32 r | 0.316 | 0.506 | 0.282 | 0.445 | 0.387 |
  | R32 R² | 0.046 | 0.240 | 0.021 | 0.174 | 0.120 |
  | R30 r (self) | 0.202 | 0.324 | 0.230 | 0.427 | 0.296 |
  | R30 R² (self) | 0.029 | 0.091 | 0.051 | 0.170 | 0.085 |
  | R33 r (self) | 0.159 | 0.450 | 0.125 | 0.403 | 0.284 |
  | R33 R² (self) | 0.020 | 0.134 | 0.012 | 0.145 | 0.078 |
  | R34 r (self) | 0.066 | 0.338 | 0.097 | 0.214 | 0.179 |
  | R34 R² (self) | −0.035 | 0.081 | 0.004 | 0.032 | 0.021 |
  | R36 r (self) | 0.160 | 0.317 | −0.027 | 0.276 | 0.181 |
  | R36 R² (self) | 0.022 | 0.089 | −0.062 | 0.057 | 0.027 |

- **Notes / what we learned:** see conclusion 14. All test scores are worse than the validation scores (e.g.
  Lunaria 0.162 vs 0.139), as expected after model selection on the validation set; the test baseline is also a
  bit higher (0.232 vs 0.223). The test self-reports vary more than the validation ones (baseline 0.478 vs 0.352),
  so compare them on R², not MSE.

### R21–R28: Lunaria features + ridge head, 2026-12-11

- **Why:** Lunaria (Magnolia Psychometrics, pilot `lunaria/v0`) is the successor of SurveyBot3000. It predicts how
  strongly answers to two survey items correlate. Here each transcript sentence is turned into features that say
  how it relates to the IPIP-HEXACO items, so the ridge head reads trait-shaped features instead of a general
  sentence vector.
- **Model:** Lunaria `lunaria-v0-2438e09`, revision `0abea8af3b3329578633ea39d73f53594245090e` (Magnolia asks to
  report both). Hosted API, no weights.
- **Branch / commit:** `lunaria`; `frozen_encoders/extract_lunaria.py`, `lunaria_setup.py`, `magnolia_api.py` (Magnolia's client, git-ignored),
  `hexaco_ipip_items.csv` (not yet committed when this entry was written).
- **Commands:** `python frozen_encoders/extract_lunaria.py` (once; sends each distinct sentence to `/embeddings`,
  writes `data/embeddings/lunaria_items.npz`, `_facets`, `_construct`, `_named`, git-ignored), then
  `python frozen_encoders/probe.py` with `lunaria_facets` (R21), `lunaria_items` (R22), `lunaria_construct` (R23),
  `lunaria_named` (R24), and the same four with `--target self` (R25–R28).
- **Extraction:** 646 participants, 2,584 answers, 22,036 sentences (21,410 distinct; 356 over 499 characters cut
  into pieces of whole words). The first try stopped at 10 % on a dropped connection; the second run continued
  from the cache (~8 h, 1.5–2.3 s per sentence). 467 API calls in total, including the earlier checks.
- **Features per answer** (average over its sentences): `items` = 240 predicted correlations with the IPIP-HEXACO
  items; `facets` = 24 predicted correlations with the facet sum scores; `construct` = 2,560-number construct
  vector; `named` = Lunaria's 1,556 named features. All values finite.
- **Machine / time:** Mac, CPU only; seconds per probe.
- **Results files:** `frozen_encoders/results/lunaria_<facets|items|construct|named>_<observer|self>_scores.csv`
- **Validation MSE (64 participants):**

  | Run | Target | Features | H | X | A | C | mean |
  |---|---|---|---|---|---|---|---|
  | R21 | observer | Lunaria facets (24) | 0.145 | 0.146 | 0.147 | 0.137 | 0.144 |
  | R22 | observer | Lunaria items (240) | 0.146 | 0.142 | 0.136 | 0.130 | **0.139** |
  | R23 | observer | Lunaria construct (2,560) | 0.155 | 0.172 | 0.134 | 0.140 | 0.150 |
  | R24 | observer | Lunaria named (1,556) | 0.165 | 0.163 | 0.135 | 0.118 | 0.145 |
  | R17 | observer | SurveyBot, whole answer | 0.170 | 0.153 | 0.143 | 0.140 | 0.152 |
  | Mean baseline | observer | | 0.196 | 0.282 | 0.222 | 0.190 | 0.223 |
  | R25 | self | Lunaria facets (24) | 0.256 | 0.476 | 0.349 | 0.256 | 0.335 |
  | R26 | self | Lunaria items (240) | 0.249 | 0.472 | 0.341 | 0.247 | **0.327** |
  | R27 | self | Lunaria construct (2,560) | 0.263 | 0.475 | 0.345 | 0.244 | 0.332 |
  | R28 | self | Lunaria named (1,556) | 0.251 | 0.502 | 0.367 | 0.224 | 0.336 |
  | R20 | self | SurveyBot, sentence average | 0.228 | 0.456 | 0.363 | 0.219 | 0.317 |
  | Mean baseline | self | | 0.240 | 0.547 | 0.371 | 0.248 | 0.352 |

  Chosen alpha (H / X / A / C): R21 31.6 / 10 / 3.16 / 100, R22 316 / 100 / 316 / 316, R23 10000 / 3162 / 3162 /
  10000, R24 3162 for all, R25 100 / 1000 / 31.6 / 31.6, R26 3162 / 10000 / 1000 / 100, R27 31623 for all,
  R28 10000 / 3162 / 10000 / 3162. None at the edge of the grid.

- **Validation r and R² (64 participants):** not optimistic per run, because alpha is chosen without the
  validation set (but the best of four variants is).

  | | H | X | A | C | mean |
  |---|---|---|---|---|---|
  | R21 r | 0.595 | 0.711 | 0.590 | 0.545 | 0.610 |
  | R21 R² | 0.234 | 0.480 | 0.326 | 0.272 | 0.328 |
  | R22 r | 0.594 | 0.726 | 0.638 | 0.581 | 0.635 |
  | R22 R² | 0.228 | 0.495 | 0.379 | 0.312 | 0.353 |
  | R23 r | 0.550 | 0.636 | 0.635 | 0.539 | 0.590 |
  | R23 R² | 0.181 | 0.390 | 0.390 | 0.259 | 0.305 |
  | R24 r | 0.456 | 0.669 | 0.644 | 0.614 | 0.596 |
  | R24 R² | 0.130 | 0.423 | 0.382 | 0.371 | 0.327 |
  | R17 R² (SurveyBot, observer) | 0.102 | 0.458 | 0.348 | 0.255 | 0.291 |
  | R25 r | 0.056 | 0.384 | 0.255 | 0.179 | 0.219 |
  | R25 R² | −0.080 | 0.122 | 0.054 | −0.036 | 0.015 |
  | R26 r | 0.058 | 0.400 | 0.299 | 0.253 | 0.252 |
  | R26 R² | −0.051 | 0.131 | 0.076 | 0.002 | 0.039 |
  | R27 r | 0.018 | 0.376 | 0.280 | 0.218 | 0.223 |
  | R27 R² | −0.110 | 0.124 | 0.066 | 0.015 | 0.024 |
  | R28 r | 0.090 | 0.300 | 0.157 | 0.348 | 0.224 |
  | R28 R² | −0.060 | 0.074 | 0.005 | 0.095 | 0.029 |

- **Notes / what we learned:** see conclusion 13. The small features win: the 24 facet and 240 item correlations
  need little penalty (alpha 3–316) and beat the 2,560- and 1,556-number vectors, which need alpha in the
  thousands. On the self-reports every Lunaria variant is worse than SurveyBot3000 (R20).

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

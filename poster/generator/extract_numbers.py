"""Collect the aggregate numbers the poster needs into poster_numbers.json (no participant data).

Reads only aggregate results files of the repository:
- replication/results/<run>_history.csv and <run>_scores.csv for the learning curve (step 1) and the validation MSE of
  the fine-tuning runs (step 2): R04 (all 12 encoder layers trained), R37 (lower 8 frozen, 20 epochs; plus two
  seeds of 10 epochs, EXTRA_SEED_RUNS), R06 (only the
  top layer trained); run names and dates as in replication/training_documentation.md
- frozen_encoders/results/<model>_<target>_final_scores.csv for the test results (frozen BERT-base with mean pooling,
  all-mpnet-base-v2, SurveyBot3000; observer ratings and self-reports)
- frozen_encoders/results/bert_base_mean_observer_scores.csv for the validation MSE of frozen BERT-base (step 2)
- frozen_encoders/results/test_ci.csv for the 95 % bootstrap CIs of the test r (written by frozen_encoders/test_ci.py,
  R40): the poster needs them for the mean of the four traits, which has no formula-based CI (see test_r_ci below)

usage (from the repository root): python poster/generator/extract_numbers.py
"""
import json
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
RESULTS_REPLICATION = REPO / "replication" / "results"
RESULTS_FROZEN = REPO / "frozen_encoders" / "results"
TEST_CI = RESULTS_FROZEN / "test_ci.csv"
OUT = Path(__file__).resolve().parent / "poster_numbers.json"

# Fine-tuning runs: label in training_documentation.md -> start time of the run (prefix of its results files)
RUNS = {"R04": "2026-12-03_1256", "R37": "2026-12-13_1810", "R06": "2026-12-08_1343"}
# Seeds added later with --first-seed. They count for the validation MSE (step 2), not for the learning curve, because
# they ran for 10 epochs instead of 20.
EXTRA_SEED_RUNS = {"R37": ["2026-12-15_2311", "2026-12-16_1111"]}
# Frozen encoders shown on the poster (file name prefixes in frozen_encoders/results)
MODELS = ["bert_base_mean", "mpnet_full", "surveybot_full"]


def run_numbers(run, extra_runs):
    """Mean training and validation MSE per epoch (over seeds and the 4 traits) and the best validation MSE per seed.

    extra_runs: later runs of the same model with other seeds; only their best validation MSE is added.
    """
    history = pd.read_csv(RESULTS_REPLICATION / f"{run}_history.csv")
    scores = pd.read_csv(RESULTS_REPLICATION / f"{run}_scores.csv")
    history = history[history["seed"].isin(scores["seed"])]  # only seeds that finished
    # The loss columns are summed over the 4 trait heads, so divide by 4 to get the mean MSE per trait.
    by_epoch = history.groupby("epoch")[["loss", "val_loss"]].mean() / 4
    extra_scores = [pd.read_csv(RESULTS_REPLICATION / f"{extra}_scores.csv") for extra in extra_runs]
    all_scores = pd.concat([scores] + extra_scores)
    return {
        "train": by_epoch["loss"].round(4).tolist(),
        "val": by_epoch["val_loss"].round(4).tolist(),
        "seeds": int(all_scores["seed"].nunique()),
        "val_best_mean": round(float(all_scores["val_mean"].mean()), 4),
        "val_best_seeds": all_scores["val_mean"].round(4).tolist(),
    }


def test_numbers(model, target):
    """All test and validation columns (MSE, r, R², baselines) of one final frozen-encoder run."""
    row = pd.read_csv(RESULTS_FROZEN / f"{model}_{target}_final_scores.csv").iloc[0]
    return {column: float(row[column]) for column in row.index if column.startswith(("test_", "val_"))}


def test_r_ci(model, target):
    """95 % bootstrap CI of the test r per trait and for the mean: {"H": [low, high], ..., "mean": [low, high]}.

    Why the bootstrap: a single r has a formula-based CI (Fisher z, from r and n), but the mean of the four traits does
    not, because its four r come from the same 130 test participants and are not independent. test_ci.py resamples the
    130 participants once for all four traits and averages the four r within each resample, so the CI of the mean
    includes that dependence.
    """
    ci = pd.read_csv(TEST_CI)
    rows = ci[(ci["model"] == model) & (ci["target"] == target)].set_index("trait")
    traits = ["H", "X", "A", "C", "mean"]
    return {trait: [float(rows.loc[trait, "r_low"]), float(rows.loc[trait, "r_high"])] for trait in traits}


def main():
    curves = {label: run_numbers(run, EXTRA_SEED_RUNS.get(label, [])) for label, run in RUNS.items()}
    results = {f"{model}_{target}": test_numbers(model, target) for model in MODELS for target in ["observer", "self"]}
    for model in MODELS:
        for target in ["observer", "self"]:
            results[f"{model}_{target}"]["test_r_ci"] = test_r_ci(model, target)
    frozen_bert = pd.read_csv(RESULTS_FROZEN / "bert_base_mean_observer_scores.csv").iloc[0]
    numbers = {"curves": curves, "results": results, "val_frozen_bert_mean": float(frozen_bert["val_mean"])}
    OUT.write_text(json.dumps(numbers, indent=1))
    print("wrote", OUT)


if __name__ == "__main__":
    main()

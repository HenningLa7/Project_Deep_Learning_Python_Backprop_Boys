"""95 % confidence intervals for the final test scores of the frozen-encoder models (R29-R36 and later).

Why: the final test scores (probe.py --final) are single numbers from 130 participants. With another 130 people
they would come out a little different. A confidence interval shows how much, so we can say whether two models
really differ or only by chance.

How (the bootstrap):
1. Rebuild the test predictions. Every model that has a final scores file
   (frozen_encoders/results/<name>_<target>_final_scores.csv) is fitted again exactly as probe.py --final did:
   the same training participants, the same cross-validation folds, so the same alpha and the same ridge
   weights (ridge regression has no randomness). The script then checks that the alpha and the test MSE equal
   the saved ones and stops if they do not. So the test set is not used to choose anything new: these are the
   same predictions that gave the reported scores. Models without a final run are never scored on the test set.
2. Draw 10,000 bootstrap samples: 130 test participants drawn with replacement (some twice, some not at all).
   The same samples are used for every model, trait and target ("paired"), so differences between models can be
   tested as well.
3. Compute MSE, r and R² on every sample. The 95 % CI is the range between the 2.5th and the 97.5th percentile of
   these 10,000 values (percentile bootstrap). The "mean" column averages the four traits within each sample.
4. Differences: for every pair of models, the MSE difference per sample. If its 95 % CI does not contain 0, the
   two models clearly differ on this test set. Overlapping CIs of two models do not mean "no difference"; use the
   difference instead.

What the CIs cover: the choice of test participants only. The models are held fixed (fitted once on the
452 training participants).

Run by a team member (fitting the ridge heads again counts as training, see CLAUDE.md; about a minute or two):
    python frozen_encoders/test_ci.py

Results (aggregate numbers only, safe to commit):
    frozen_encoders/results/test_ci.csv              one row per target, model and trait: MSE, r and R² with 95 % CI
    frozen_encoders/results/test_ci_differences.csv  MSE difference of every pair of models, with 95 % CI
"""
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

# probe.py lies in the same folder; reuse its settings and functions, so the models are fitted the same way.
from probe import (ALPHAS, DATA_FILE, EMBEDDINGS_DIR, FOLD_SEED, N_FOLDS, QUESTIONS, REPO_DIR, RESULTS_DIR,
                   cross_validated_mse, fit_ridge, predict_ridge, score, target_column)


# =====================================================================================================
# Settings
# =====================================================================================================
# The models with a final test run, in the order of the tables. Only those whose final scores file exists
# for a target are scored.
MODELS = {
    "lunaria_items": "Lunaria items + ridge",
    "surveybot_full": "SurveyBot3000, whole answer + ridge",
    "mpnet_full": "all-mpnet-base-v2, whole answer + ridge",
    "bert_base_mean": "frozen BERT, mean vector + ridge",
    "lunaria_construct": "Lunaria construct vector + ridge",
}
BASELINE = "mean_baseline"   # always predicts the training mean of the trait
BASELINE_LABEL = "Mean baseline"
TARGETS = ["observer", "self"]
TRAITS = list(QUESTIONS)     # H, X, A, C

# Test MSE of Personality BERT reported by Zhang et al. (2026), Table 5 (the same numbers as in
# replication/report.py). Observer ratings only; they report no CI, so it is shown as a single number.
ZHANG_MSE = {"H": 0.117, "X": 0.292, "A": 0.090, "C": 0.250, "mean": 0.187}

N_BOOTSTRAP = 10_000   # bootstrap samples; with 10,000 the CI limits change by about 0.001 between seeds
BOOTSTRAP_SEED = 0     # fixed, so the CIs are the same in every run

OUT_FILE = RESULTS_DIR / "test_ci.csv"
DIFFERENCES_FILE = RESULTS_DIR / "test_ci_differences.csv"


# =====================================================================================================
# Step 1: the test predictions of each final model (as in probe.py --final)
# =====================================================================================================
def final_scores_file(name, target):
    return RESULTS_DIR / f"{name}_{target}_final_scores.csv"


def choose_alpha(x_train, y_train, folds):
    """The alpha with the lowest cross-validated MSE on the training participants (step 1 of probe.py)."""
    cv_mse = [cross_validated_mse(x_train, y_train, alpha, folds) for alpha in ALPHAS]
    return float(ALPHAS[int(np.argmin(cv_mse))])


def check_same_as_final_run(name, target, trait, alpha, test_mse):
    """Stop if the refitted model is not the one that gave the saved final test score."""
    saved = pd.read_csv(final_scores_file(name, target)).iloc[0]
    same_alpha = np.isclose(alpha, saved[f"alpha_{trait}"], rtol=1e-6)
    same_mse = abs(test_mse - saved[f"test_{trait}"]) < 1e-4   # the saved scores are rounded to 4 decimals
    if not (same_alpha and same_mse):
        raise ValueError(
            f"{name}, {target}, {trait}: the refitted model does not reproduce the final run "
            f"(alpha {alpha:g} vs {saved[f'alpha_{trait}']:g}, test MSE {test_mse:.4f} vs "
            f"{saved[f'test_{trait}']:.4f}). Were the embeddings or the data changed?")


def test_predictions(name, target, data, is_train, is_test, folds):
    """Refit the ridge head of every trait and return its predictions for the test participants."""
    embeddings = np.load(EMBEDDINGS_DIR / f"{name}.npz")
    if not np.array_equal(embeddings["id"], data["id"].to_numpy(dtype=str)):
        raise ValueError(f"The participants in {name}.npz do not match {DATA_FILE.name}.")

    predictions = {}
    for trait, question in QUESTIONS.items():
        x = embeddings[question].astype("float64")
        y = data[target_column(trait, target)].to_numpy("float64")
        alpha = choose_alpha(x[is_train], y[is_train], folds)
        model = fit_ridge(x[is_train], y[is_train], alpha)
        predictions[trait] = predict_ridge(model, x[is_test])
        test_mse = score(y[is_test], predictions[trait])[0]
        check_same_as_final_run(name, target, trait, alpha, test_mse)
    return predictions


# =====================================================================================================
# Steps 2-3: the bootstrap
# =====================================================================================================
def mse_per_sample(y, predictions, samples):
    """MSE in every bootstrap sample. samples has one row per sample, holding test-participant positions."""
    squared_errors = (predictions - y) ** 2
    return squared_errors[samples].mean(axis=1)


def r_per_sample(y, predictions, samples):
    """Pearson correlation of ratings and predictions in every bootstrap sample."""
    y_centred = y[samples] - y[samples].mean(axis=1, keepdims=True)
    p_centred = predictions[samples] - predictions[samples].mean(axis=1, keepdims=True)
    covariance = (y_centred * p_centred).sum(axis=1)
    return covariance / np.sqrt((y_centred ** 2).sum(axis=1) * (p_centred ** 2).sum(axis=1))


def r2_per_sample(y, predictions, samples):
    """R² = 1 - (squared error) / (squared deviation from the mean), as in probe.py, in every bootstrap sample."""
    squared_errors = ((predictions - y) ** 2)[samples].sum(axis=1)
    y_centred = y[samples] - y[samples].mean(axis=1, keepdims=True)
    return 1 - squared_errors / (y_centred ** 2).sum(axis=1)


def scores_and_samples(y, predictions, samples, is_baseline):
    """MSE, r and R² on all test participants, and the same measures in every bootstrap sample."""
    estimates = {
        "mse": float(np.mean((predictions - y) ** 2)),
        "r2": float(1 - np.sum((y - predictions) ** 2) / np.sum((y - y.mean()) ** 2)),
    }
    values = {
        "mse": mse_per_sample(y, predictions, samples),
        "r2": r2_per_sample(y, predictions, samples),
    }
    if is_baseline:
        # The baseline predicts the same number for everyone, so it has no correlation with the ratings.
        estimates["r"] = np.nan
        values["r"] = np.full(len(samples), np.nan)
    else:
        estimates["r"] = float(np.corrcoef(y, predictions)[0, 1])
        values["r"] = r_per_sample(y, predictions, samples)
    return estimates, values


def ci(values):
    """95 % percentile interval of the bootstrap values (no interval if the measure does not exist)."""
    if np.isnan(values).any():
        return np.nan, np.nan
    low, high = np.percentile(values, [2.5, 97.5])
    return float(low), float(high)


# =====================================================================================================
# Output
# =====================================================================================================
def with_ci(row, measure):
    """Table cell such as "0.160 [0.135, 0.187]"."""
    if pd.isna(row[measure]):
        return "–"
    return f"{row[measure]:.3f} [{row[f'{measure}_low']:.3f}, {row[f'{measure}_high']:.3f}]"


def print_tables(results):
    measures = {"mse": "MSE (lower is better)", "r": "r", "r2": "R²"}
    for target in TARGETS:
        rows = results[results["target"] == target]
        for measure, measure_name in measures.items():
            table = {}
            for label, model_rows in rows.groupby("label", sort=False):
                cells = model_rows.set_index("trait").apply(with_ci, axis=1, measure=measure)
                table[label] = cells
            table = pd.DataFrame(table).T[[*TRAITS, "mean"]]
            if target == "observer" and measure == "mse":
                table.loc["Zhang et al. (2026), Table 5 (no CI)"] = [f"{ZHANG_MSE[t]:.3f}" for t in table.columns]
            print(f"\nTest {measure_name}, {target} ratings, 130 participants, 95 % bootstrap CI\n{table.to_string()}")


def print_differences(differences):
    for target in TARGETS:
        rows = differences[(differences["target"] == target) & (differences["trait"] == "mean")]
        print(f"\nDifference in mean test MSE, {target} ratings (first minus second; CI without 0 = clear difference)")
        for _, row in rows.iterrows():
            clear = "clear" if row["ci_low"] > 0 or row["ci_high"] < 0 else "not clear"
            print(f"  {row['label_a']:<42} - {row['label_b']:<42} {row['difference']:+.3f} "
                  f"[{row['ci_low']:+.3f}, {row['ci_high']:+.3f}]  {clear}")


# =====================================================================================================
# Main
# =====================================================================================================
def main():
    data = pd.read_csv(DATA_FILE, encoding="utf-8-sig")
    is_train = (data["split"] == "training").to_numpy()
    is_test = (data["split"] == "testing").to_numpy()
    n_test = int(is_test.sum())

    # The same cross-validation folds as probe.py, so the same alpha is chosen.
    folds = np.random.default_rng(FOLD_SEED).permutation(np.arange(is_train.sum()) % N_FOLDS)
    # The same bootstrap samples for every model, trait and target (paired).
    samples = np.random.default_rng(BOOTSTRAP_SEED).integers(0, n_test, size=(N_BOOTSTRAP, n_test))

    jobs = [(target, name) for target in TARGETS for name in MODELS if final_scores_file(name, target).exists()]
    predictions = {}   # (target, model) -> {trait: test predictions}
    for target, name in tqdm(jobs, desc="Refitting the final ridge heads"):
        predictions[(target, name)] = test_predictions(name, target, data, is_train, is_test, folds)
    for target in TARGETS:
        predictions[(target, BASELINE)] = {
            trait: np.full(n_test, data.loc[is_train, target_column(trait, target)].mean()) for trait in TRAITS}

    # Bootstrap values of every measure, per target, model and trait.
    labels = {**MODELS, BASELINE: BASELINE_LABEL}
    result_rows = []
    sample_values = {}   # (target, model, trait) -> bootstrap MSE values, for the differences
    for (target, name), model_predictions in predictions.items():
        trait_estimates = {"mse": [], "r": [], "r2": []}   # one number per trait
        trait_values = {"mse": [], "r": [], "r2": []}      # one array of bootstrap values per trait
        for trait in TRAITS:
            y = data.loc[is_test, target_column(trait, target)].to_numpy("float64")
            estimates, values = scores_and_samples(y, model_predictions[trait], samples, name == BASELINE)
            row = {"target": target, "model": name, "label": labels[name], "trait": trait}
            for measure in trait_estimates:
                trait_estimates[measure].append(estimates[measure])
                trait_values[measure].append(values[measure])
                row[measure] = estimates[measure]
                row[f"{measure}_low"], row[f"{measure}_high"] = ci(values[measure])
            result_rows.append(row)
            sample_values[(target, name, trait)] = values["mse"]

        # The "mean" row: average of the four traits, within each bootstrap sample.
        row = {"target": target, "model": name, "label": labels[name], "trait": "mean"}
        for measure in trait_estimates:
            row[measure] = float(np.mean(trait_estimates[measure]))
            mean_values = np.mean(trait_values[measure], axis=0)
            row[f"{measure}_low"], row[f"{measure}_high"] = ci(mean_values)
            if measure == "mse":
                sample_values[(target, name, "mean")] = mean_values
        result_rows.append(row)

    results = pd.DataFrame(result_rows)

    # Step 4: paired MSE differences between every two models of the same target.
    difference_rows = []
    for target in TARGETS:
        names = [name for (t, name) in predictions if t == target]
        for i, name_a in enumerate(names):
            for name_b in names[i + 1:]:
                for trait in [*TRAITS, "mean"]:
                    a = results[(results["target"] == target) & (results["model"] == name_a)
                                & (results["trait"] == trait)].iloc[0]
                    b = results[(results["target"] == target) & (results["model"] == name_b)
                                & (results["trait"] == trait)].iloc[0]
                    values = sample_values[(target, name_a, trait)] - sample_values[(target, name_b, trait)]
                    low, high = ci(values)
                    difference_rows.append({
                        "target": target, "trait": trait, "model_a": name_a, "label_a": labels[name_a],
                        "model_b": name_b, "label_b": labels[name_b], "mse_a": a["mse"], "mse_b": b["mse"],
                        "difference": a["mse"] - b["mse"], "ci_low": low, "ci_high": high})
    differences = pd.DataFrame(difference_rows)

    print_tables(results)
    print_differences(differences)

    RESULTS_DIR.mkdir(exist_ok=True)
    results.round(4).to_csv(OUT_FILE, index=False)
    differences.round(4).to_csv(DIFFERENCES_FILE, index=False)
    print(f"\nSaved {OUT_FILE.relative_to(REPO_DIR)} and {DIFFERENCES_FILE.relative_to(REPO_DIR)}")


if __name__ == "__main__":
    main()

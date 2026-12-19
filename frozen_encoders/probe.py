"""Linear head on frozen embeddings: how much of each trait can a linear model read from fixed answer vectors?

Step 2 of the frozen-encoder baseline. Step 1 makes the vectors (extract_bert.py, or the same for another encoder
such as SurveyBot3000). The encoder is never changed; only one linear head per trait is fitted.

What it does, per trait (fixed routing as in the replication: q3 -> H, q4 -> X, q5 -> A, q6 -> C):
- Input: the vectors of that trait's question from data/embeddings/<name>.npz (one row per participant).
- Model: ridge regression, i.e. linear regression with a penalty on large weights. A plain linear head has 768
  weights for 452 training participants (more weights than people), so it could fit the training ratings almost
  perfectly and then fail on new people. The penalty strength (alpha) is chosen by 5-fold cross-validation on the
  training participants only; the validation participants are used for nothing but the final score.
- Same model family as the replication's head (Dense(1, linear) on a 768-number vector). The differences: BERT is
  not fine-tuned, and the head is solved exactly instead of by gradient descent. So there are no epochs and no
  seeds: the result is the same every time.

Run by a team member (seconds; fitting the heads counts as training, see CLAUDE.md):
    python frozen_encoders/probe.py bert_base_mean                  # validation MSE, r and R²
    python frozen_encoders/probe.py bert_base_cls
    python frozen_encoders/probe.py bert_base_mean --target self    # predict the self-reports instead
    python frozen_encoders/probe.py bert_base_mean --final          # also the test set: only once, at the end

Results (aggregate numbers only, safe to commit): frozen_encoders/results/<name>_<target>_scores.csv
(with --final: <name>_<target>_final_scores.csv). One row: MSE, r and R² per trait and mean, the mean baseline,
and the alpha chosen per trait.

Compared with the BERT runs of the replication, these validation scores are slightly stricter: there the best
epoch is chosen on the validation set itself; here alpha is chosen without looking at the validation set.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


# =====================================================================================================
# Settings
# =====================================================================================================
REPO_DIR = Path(__file__).resolve().parent.parent
DATA_FILE = REPO_DIR / "data" / "AVI_Personality_transcripts.csv"
EMBEDDINGS_DIR = REPO_DIR / "data" / "embeddings"           # git-ignored, written by extract_bert.py
RESULTS_DIR = Path(__file__).resolve().parent / "results"   # aggregate scores only, safe to commit

# Fixed routing: which question's answer predicts which trait (as in the replication).
QUESTIONS = {"H": "q3", "X": "q4", "A": "q5", "C": "q6"}

# Penalty strengths to try: 0.1, 0.3, 1, 3, ..., 1,000,000 (half steps on a log scale).
# Small alpha = almost plain linear regression; large alpha = weights close to 0, i.e. close to the mean baseline.
ALPHAS = 10.0 ** np.arange(-1, 6.5, 0.5)
N_FOLDS = 5          # cross-validation folds within the training participants
FOLD_SEED = 0        # fixed, so the folds (and the chosen alphas) are the same in every run


# =====================================================================================================
# Ridge regression (NumPy only)
# =====================================================================================================
def fit_ridge(x, y, alpha):
    """Fit a ridge regression of y on x and return what is needed to predict.

    The columns of x are standardised first (mean 0, SD 1, computed on these
    rows only), so the penalty treats every dimension the same; some BERT
    dimensions have much larger values than others. The intercept is the mean
    of y and is not penalised, so a very large alpha predicts the mean of y.
    """
    x_mean = x.mean(axis=0)
    x_sd = x.std(axis=0)
    x_sd[x_sd == 0] = 1.0  # a constant column stays 0, no division by 0
    z = (x - x_mean) / x_sd
    y_mean = y.mean()

    # Ridge solution: weights = (ZᵀZ + alpha·I)⁻¹ · Zᵀ(y - mean of y).
    # In words: the least-squares weights, pulled towards 0 the more,
    # the larger alpha is.
    n_features = z.shape[1]
    penalised_zz = z.T @ z + alpha * np.eye(n_features)
    weights = np.linalg.solve(penalised_zz, z.T @ (y - y_mean))
    return {"x_mean": x_mean, "x_sd": x_sd, "weights": weights,
            "intercept": y_mean}


def predict_ridge(model, x):
    """Predictions of a model returned by fit_ridge()."""
    z = (x - model["x_mean"]) / model["x_sd"]
    return z @ model["weights"] + model["intercept"]


def cross_validated_mse(x, y, alpha, folds):
    """Average MSE over the folds: fit on all folds but one, score the held-out fold, repeat for every fold."""
    fold_mse = []
    for fold in range(N_FOLDS):
        held_out = folds == fold
        model = fit_ridge(x[~held_out], y[~held_out], alpha)
        predictions = predict_ridge(model, x[held_out])
        fold_mse.append(np.mean((predictions - y[held_out]) ** 2))
    return float(np.mean(fold_mse))


# =====================================================================================================
# Scores (the same measures as replication_script.py)
# =====================================================================================================
def score(y_true, y_pred):
    """MSE, correlation r and explained variance R² of one set of predictions."""
    mse = float(np.mean((y_pred - y_true) ** 2))
    r = float(np.corrcoef(y_true, y_pred)[0, 1])
    r2 = float(1 - np.sum((y_true - y_pred) ** 2) / np.sum((y_true - y_true.mean()) ** 2))
    return mse, r, r2


def target_column(trait, target):
    """Column name of the rating to predict: the observer rating or the self-report."""
    if target == "observer":
        return f"p_{trait}_observer"
    return f"{trait}_self"


# =====================================================================================================
# Main
# =====================================================================================================
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("name", help='embedding file in data/embeddings/ without ".npz", e.g. "bert_base_mean"')
    parser.add_argument("--target", choices=["observer", "self"], default="observer",
                        help="which rating to predict (default: observer, as in the replication)")
    parser.add_argument("--final", action="store_true",
                        help="also score the test set; this is the final evaluation, run it only once")
    args = parser.parse_args()

    embeddings_file = EMBEDDINGS_DIR / f"{args.name}.npz"
    if not embeddings_file.exists():
        parser.error(f"{embeddings_file.relative_to(REPO_DIR)} does not exist. Run extract_bert.py first.")
    embeddings = np.load(embeddings_file)
    data = pd.read_csv(DATA_FILE, encoding="utf-8-sig")

    # The rows of the embedding file must be the same participants, in the same order, as the data file.
    if not np.array_equal(embeddings["id"], data["id"].to_numpy(dtype=str)):
        raise ValueError(f"The participants in {embeddings_file.name} do not match {DATA_FILE.name} "
                         "(different ids or order). Make the embeddings again.")

    is_train = (data["split"] == "training").to_numpy()
    is_val = (data["split"] == "validation").to_numpy()
    is_test = (data["split"] == "testing").to_numpy()
    print(f"Embeddings: {args.name}, target: {args.target} ratings")
    print(f"Participants: {is_train.sum()} train, {is_val.sum()} validation, {is_test.sum()} test")

    # Every training participant gets a fold number 0-4, in a random but fixed order.
    rng = np.random.default_rng(FOLD_SEED)
    folds = rng.permutation(np.arange(is_train.sum()) % N_FOLDS)

    row = {"name": args.name, "target": args.target}
    splits = {"val": is_val}
    if args.final:
        splits["test"] = is_test  # the test set is only scored in the final run
    for trait, question in QUESTIONS.items():
        x = embeddings[question].astype("float64")
        y = data[target_column(trait, args.target)].to_numpy("float64")
        x_train, y_train = x[is_train], y[is_train]

        # 1. Choose alpha by cross-validation on the training participants.
        cv_mse = [cross_validated_mse(x_train, y_train, alpha, folds) for alpha in ALPHAS]
        best_alpha = float(ALPHAS[int(np.argmin(cv_mse))])
        if best_alpha in (ALPHAS[0], ALPHAS[-1]):
            print(f"Note for {trait}: the best alpha ({best_alpha:g}) is at the edge of ALPHAS; "
                  "consider widening the range.")
        row[f"alpha_{trait}"] = best_alpha

        # 2. Fit on all training participants with that alpha, then score the held-out participants.
        model = fit_ridge(x_train, y_train, best_alpha)
        for split, is_split in splits.items():
            mse, r, r2 = score(y[is_split], predict_ridge(model, x[is_split]))
            baseline_mse = float(np.mean((y[is_split] - y_train.mean()) ** 2))  # always predict the training mean
            row[f"{split}_{trait}"] = mse
            row[f"{split}_r_{trait}"] = r
            row[f"{split}_r2_{trait}"] = r2
            row[f"{split}_baseline_{trait}"] = baseline_mse

    # The "mean" columns: average over the four traits, as in the replication.
    for split in splits:
        for measure in ("", "r_", "r2_", "baseline_"):
            row[f"{split}_{measure}mean"] = float(np.mean([row[f"{split}_{measure}{trait}"] for trait in QUESTIONS]))

    # Print the summary tables.
    columns = [*QUESTIONS, "mean"]
    for split in splits:
        table = pd.DataFrame({
            "MSE": [row[f"{split}_{column}"] for column in columns],
            "MSE mean baseline": [row[f"{split}_baseline_{column}"] for column in columns],
            "r": [row[f"{split}_r_{column}"] for column in columns],
            "R²": [row[f"{split}_r2_{column}"] for column in columns],
        }, index=columns).T
        split_name = "Validation" if split == "val" else "Test"
        print(f"\n{split_name} ({int(splits[split].sum())} participants)\n{table.round(3).to_string()}")
    print("\nChosen alpha per trait:", {trait: f"{row[f'alpha_{trait}']:g}" for trait in QUESTIONS})

    # Save the aggregate scores (one row, no participant data).
    RESULTS_DIR.mkdir(exist_ok=True)
    suffix = "_final" if args.final else ""
    out_file = RESULTS_DIR / f"{args.name}_{args.target}{suffix}_scores.csv"
    pd.DataFrame([row]).round(4).to_csv(out_file, index=False)
    print(f"Saved {out_file.relative_to(REPO_DIR)}")


if __name__ == "__main__":
    main()

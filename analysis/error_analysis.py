"""Where do the final frozen-encoder models go wrong? Aggregate error analysis for the project notebook.

Refits the final ridge heads (observer ratings) of the three encoders exactly as `probe.py --final` does, stops
unless they reproduce the saved final test scores (as test_ci.py does), and breaks their errors down. Nothing
is tuned here: the models stay the final ones, so the test set is not used for any choice.

Writes aggregate tables to analysis/results/ (no participant-level values):
    alpha_curve.csv         training and cross-validated MSE for every alpha (under- and overfitting of the head)
    calibration.csv         mean rating and mean prediction in each fifth of the test participants, sorted by rating
    prediction_spread.csv   SD of the ratings and of the predictions on the test set
    error_by_length.csv     test MSE for short, medium and long answers (thirds of the test set per question)
    error_by_group.csv      test MSE by gender and by native vs non-native English (groups of 10 or more)
    probe_predictions.csv   predictions for made-up answers (analysis/probe_answers.csv): what fools the model?

Fitting the ridge heads counts as training, so a team member runs it (about two minutes; it loads the three
encoders for the made-up answers, SurveyBot3000 needs the Hugging Face access described in
frozen_encoders/extract_sentence_encoder.py):
    python analysis/error_analysis.py
    python analysis/error_analysis.py --check   # loads everything and embeds the made-up answers, fits nothing
"""
import argparse
import sys
from pathlib import Path

import keras_hub
import numpy as np
import pandas as pd

REPO_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_DIR / "frozen_encoders"))  # reuse the code of the frozen-encoder runs

from extract_bert import MAX_TOKENS, PRESET as BERT_PRESET, embed_answers  # noqa: E402
from extract_sentence_encoder import MODELS as SENTENCE_MODELS, embed_texts, tidy  # noqa: E402
from probe import (ALPHAS, DATA_FILE, EMBEDDINGS_DIR, FOLD_SEED, N_FOLDS, QUESTIONS,  # noqa: E402
                   cross_validated_mse, fit_ridge, predict_ridge, target_column)
from test_ci import check_same_as_final_run  # noqa: E402

RESULTS_DIR = Path(__file__).resolve().parent / "results"
PROBE_FILE = Path(__file__).resolve().parent / "probe_answers.csv"
TARGET = "observer"
ENCODERS = ["bert_base_mean", "mpnet_full", "surveybot_full"]
N_CALIBRATION_BINS = 5    # fifths of the 130 test participants: 26 per bin
MIN_GROUP_SIZE = 10       # smaller groups are left out of error_by_group.csv


# =====================================================================================================
# Fitting (as probe.py --final)
# =====================================================================================================
def alpha_curve(x_train, y_train, folds):
    """Training MSE and cross-validated MSE for every alpha in ALPHAS."""
    rows = []
    for alpha in ALPHAS:
        model = fit_ridge(x_train, y_train, alpha)
        train_mse = float(np.mean((predict_ridge(model, x_train) - y_train) ** 2))
        rows.append({"alpha": alpha, "train_mse": train_mse,
                     "cv_mse": cross_validated_mse(x_train, y_train, alpha, folds)})
    return pd.DataFrame(rows)


def fit_final_models(name, data, is_train, is_test, folds):
    """Refit the final head of every trait. Returns the alpha curves, the fitted heads and the test predictions."""
    embeddings = np.load(EMBEDDINGS_DIR / f"{name}.npz")
    if not np.array_equal(embeddings["id"], data["id"].to_numpy(dtype=str)):
        raise ValueError(f"The participants in {name}.npz do not match {DATA_FILE.name}.")

    curves, heads, predictions = [], {}, {}
    for trait, question in QUESTIONS.items():
        x = embeddings[question].astype("float64")
        y = data[target_column(trait, TARGET)].to_numpy("float64")
        curve = alpha_curve(x[is_train], y[is_train], folds)
        alpha = float(curve.loc[curve["cv_mse"].idxmin(), "alpha"])  # the same choice as probe.py
        heads[trait] = fit_ridge(x[is_train], y[is_train], alpha)
        predictions[trait] = predict_ridge(heads[trait], x[is_test])
        check_same_as_final_run(name, TARGET, trait, alpha, float(np.mean((predictions[trait] - y[is_test]) ** 2)))
        curves.append(curve.assign(encoder=name, trait=trait))
    return pd.concat(curves), heads, predictions


# =====================================================================================================
# Breakdowns of the test errors
# =====================================================================================================
def calibration(name, ratings, predictions):
    """Mean rating and mean prediction per fifth of the test participants, sorted by their rating."""
    rows = []
    for trait in QUESTIONS:
        order = np.argsort(ratings[trait], kind="stable")
        for bin_number, members in enumerate(np.array_split(order, N_CALIBRATION_BINS), start=1):
            rows.append({"encoder": name, "trait": trait, "bin": bin_number, "n": len(members),
                         "mean_rating": ratings[trait][members].mean(),
                         "mean_prediction": predictions[trait][members].mean()})
    return rows


def spread(name, ratings, predictions):
    """SD of the ratings and of the predictions: ridge predictions are pulled towards the mean."""
    return [{"encoder": name, "trait": trait, "sd_rating": ratings[trait].std(ddof=1),
             "sd_prediction": predictions[trait].std(ddof=1)} for trait in QUESTIONS]


def errors_in_groups(group_labels, ratings, predictions, train_means, traits):
    """Test MSE (and the mean baseline's MSE) of the given traits within each group of test participants."""
    rows = []
    for group in pd.unique(group_labels):
        members = group_labels == group
        if members.sum() < MIN_GROUP_SIZE:
            continue
        for trait in traits:
            errors = predictions[trait][members] - ratings[trait][members]
            baseline_errors = train_means[trait] - ratings[trait][members]
            rows.append({"group": group, "trait": trait, "n": int(members.sum()),
                         "mse": float(np.mean(errors ** 2)), "baseline_mse": float(np.mean(baseline_errors ** 2))})
    return rows


def error_by_length(name, test, ratings, predictions, train_means):
    """Test MSE for the shortest, middle and longest third of the answers to each question."""
    rows = []
    for trait, question in QUESTIONS.items():
        words = test[f"{question}_words"].to_numpy()
        thirds = pd.qcut(words, 3, labels=["short", "medium", "long"]).to_numpy()
        for row in errors_in_groups(thirds, ratings, predictions, train_means, [trait]):
            row["mean_words"] = float(words[thirds == row["group"]].mean())
            rows.append({"encoder": name, "length": row.pop("group"), **row})
    return rows


def error_by_group(name, test, ratings, predictions, train_means):
    """Test MSE by gender and by native vs non-native English speakers."""
    groupings = {
        "gender": test["gender"].map({1: "male", 2: "female"}).fillna("other").to_numpy(),
        "english": np.where(test["english_proficiency"] == 6, "native", "non-native"),
    }
    rows = []
    for grouping, labels in groupings.items():
        for row in errors_in_groups(labels, ratings, predictions, train_means, list(QUESTIONS)):
            rows.append({"encoder": name, "grouping": grouping, **row})
    return rows


# =====================================================================================================
# Made-up answers
# =====================================================================================================
def probe_vectors(name, texts):
    """Vectors of the made-up answers, made exactly like the answer vectors of that encoder."""
    if name == "bert_base_mean":
        preprocessor = keras_hub.models.BertTextClassifierPreprocessor.from_preset(BERT_PRESET,
                                                                                    sequence_length=MAX_TOKENS)
        backbone = keras_hub.models.BertBackbone.from_preset(BERT_PRESET)
        return embed_answers(texts, preprocessor, backbone, name)[1]  # [1] = the mean vectors
    preset = SENTENCE_MODELS[name.removesuffix("_full")]
    preprocessor = keras_hub.models.MPNetTextEmbedderPreprocessor.from_preset(preset)
    embedder = keras_hub.models.MPNetTextEmbedder.from_preset(preset, preprocessor=None)
    return embed_texts(tidy(texts).to_list(), preprocessor, embedder, name)[0]


# =====================================================================================================
# Main
# =====================================================================================================
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true", help="load everything and embed the made-up answers; fit nothing")
    args = parser.parse_args()

    data = pd.read_csv(DATA_FILE, encoding="utf-8-sig")
    probes = pd.read_csv(PROBE_FILE)
    is_train = (data["split"] == "training").to_numpy()
    is_test = (data["split"] == "testing").to_numpy()
    test = data[is_test]
    rng = np.random.default_rng(FOLD_SEED)
    folds = rng.permutation(np.arange(is_train.sum()) % N_FOLDS)  # the same folds as probe.py
    ratings = {trait: test[target_column(trait, TARGET)].to_numpy("float64") for trait in QUESTIONS}
    train_means = {trait: data.loc[is_train, target_column(trait, TARGET)].mean() for trait in QUESTIONS}

    if args.check:
        for name in ENCODERS:
            embeddings = np.load(EMBEDDINGS_DIR / f"{name}.npz")
            same_ids = np.array_equal(embeddings["id"], data["id"].to_numpy(dtype=str))
            vectors = probe_vectors(name, probes["text"])
            print(f"{name}: ids match data: {same_ids}, made-up answers: {vectors.shape}, "
                  f"finite: {np.isfinite(vectors).all()}")
        print("Check finished: nothing fitted, nothing saved.")
        return

    tables = {name: [] for name in ["alpha_curve", "calibration", "prediction_spread", "error_by_length",
                                    "error_by_group", "probe_predictions"]}
    for name in ENCODERS:
        curves, heads, predictions = fit_final_models(name, data, is_train, is_test, folds)
        tables["alpha_curve"].append(curves)
        tables["calibration"].append(pd.DataFrame(calibration(name, ratings, predictions)))
        tables["prediction_spread"].append(pd.DataFrame(spread(name, ratings, predictions)))
        tables["error_by_length"].append(pd.DataFrame(error_by_length(name, test, ratings, predictions, train_means)))
        tables["error_by_group"].append(pd.DataFrame(error_by_group(name, test, ratings, predictions, train_means)))

        vectors = probe_vectors(name, probes["text"])
        probe_rows = probes[["trait", "variant"]].assign(encoder=name, train_mean=probes["trait"].map(train_means))
        probe_rows["prediction"] = [float(predict_ridge(heads[trait], vectors[[row]])[0])
                                    for row, trait in enumerate(probes["trait"])]
        tables["probe_predictions"].append(probe_rows)
        print(f"{name}: done")

    RESULTS_DIR.mkdir(exist_ok=True)
    for table_name, parts in tables.items():
        pd.concat(parts).round(4).to_csv(RESULTS_DIR / f"{table_name}.csv", index=False)
        print(f"Saved analysis/results/{table_name}.csv")


if __name__ == "__main__":
    main()

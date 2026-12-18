"""Replication of Personality BERT (Jain et al., 2022), adapted to regression.

Spec: replication/instructions_replication.html.

What the model does:
- One shared BERT encoder reads the answers to the four personality questions (q3-q6), each answer separately.
- From each answer we take the [CLS] vector (the first position of BERT's output).
- Each [CLS] vector goes into its own linear head. The routing is fixed: q3 -> H, q4 -> X, q5 -> A, q6 -> C.
- The loss is the MSE of each head, summed over the four heads.

Training is started by a team member in their own terminal, never by an AI agent (see CLAUDE.md):
    python replication/replication_script.py --smoke     # end-to-end check: 32 participants, 1 epoch, 1 seed
    python replication/replication_script.py --seeds 1   # tryout with one seed (validation MSE only)
    python replication/replication_script.py             # all seeds (validation MSE, r and R² only)
    python replication/replication_script.py --final     # all seeds + test MSE, r and R²: only once, at the end
Each run (except --smoke and --check) writes aggregate results to replication/results/, named by its start time:
    <run>_scores.csv     MSE, r and R² per seed (validation; test only in the final run)
    <run>_r_r2.csv       validation r and R²: average and SD over seeds, per trait and mean
    <run>_history.csv    training and validation loss per epoch and seed
    <run>_curves.png     learning curves: training and validation MSE per epoch (made by report.py)
    <run>_vs_zhang.csv   our MSE with a 95 % confidence interval next to Zhang et al.'s (made by report.py;
                         observer runs only, because Zhang et al. predict observer ratings)
Log every run in training_documentation.md.

Variants (the defaults reproduce the replication: observer ratings, nothing frozen, 20 epochs):
    --target self       predict the self-reports (H_self, ...) instead of the observer ratings (p_H_observer, ...);
                        the run's files get "_self" in their name, e.g. 2026-12-09_1030_self_scores.csv
    --first-seed N      start at the Nth seed of the list instead of the first (default 0), so extra seeds
                        do not repeat earlier ones: --first-seed 1 --seeds 2 trains seeds 1 and 2
    --epochs N          train N epochs instead of 20
    --frozen-layers N   freeze the embeddings and the lower N of BERT's encoder layers (0 = nothing frozen)
    --check             no training: build the model, print trainable vs. frozen parameters, one forward pass
"""
import argparse
import os
import platform
import time
import warnings
from datetime import datetime
from pathlib import Path

# The Keras backend must be chosen before Keras is imported.
os.environ["KERAS_BACKEND"] = "tensorflow"

# The heads read the [CLS] hidden state, not BERT's pooled output, so the pooler layer never gets a gradient.
# Keras warns about that; the warning is expected, so we hide exactly this one (other missing gradients still warn).
warnings.filterwarnings("ignore", message=r"Gradients do not exist for variables \['pooled_dense/kernel', "
                                          r"'pooled_dense/bias'\]")

import keras
import keras_hub
import numpy as np
import pandas as pd
import tensorflow as tf
from tqdm.keras import TqdmCallback  # progress bar for epochs and batches

# report.py sits next to this script: learning curves and the comparison with Zhang et al.
# Imported here at the top, so a missing package (matplotlib) stops the script before training, not after it.
from report import TARGETS, ZHANG_MSE, compare_with_zhang, plot_learning_curves, target_column


# =====================================================================================================
# 1. Settings
# All hyperparameters live here, so they are easy to find and to change.
# =====================================================================================================
DATA_FILE = Path(__file__).resolve().parent.parent / "data" / "AVI_Personality_transcripts.csv"
RESULTS_DIR = Path(__file__).resolve().parent / "results"  # aggregate scores only, safe to commit
PRESET = "bert_base_en_uncased"   # pretrained BERT base from KerasHub (lower-cases the text)
MAX_TOKENS = 512                  # BERT cannot read more than 512 tokens per text
LEARNING_RATE = 1e-5              # as in Jain et al.
EPOCHS = 20                       # as in Jain et al. (default of --epochs)
FROZEN_LAYERS = 0                 # default of --frozen-layers: nothing frozen, full fine-tuning as in Jain et al.
TARGET = "observer"               # default of --target: the observer ratings, as in the replication
# Participants per step (= 4 texts through BERT). 1 x 32 accumulation steps = Jain's batch size of 32: Keras
# averages the accumulated gradients, so this is the same update as one batch of 32. 8 participants per step
# ran out of memory on a Mac (training_documentation.md, R01).
BATCH_SIZE = 1
ACCUMULATION_STEPS = 32
SEEDS = [0, 1, 2, 3, 4]           # we train once per seed and report the average
SMOKE_TRAIN, SMOKE_VAL = 32, 8    # --smoke: 32 participants = exactly one accumulated weight update

# Fixed routing: which question's answer predicts which trait.
QUESTIONS = {"H": "q3", "X": "q4", "A": "q5", "C": "q6"}

# The score to compare with, Zhang et al.'s test MSE (ZHANG_MSE), is set in report.py, next to the comparison code.

# Speed-ups that do not change the model: mixed precision (16-bit floats) and XLA compilation.
# We only use them on an NVIDIA GPU, because the Apple GPU does not support them reliably.
FAST_GPU = bool(tf.config.list_physical_devices("GPU")) and platform.system() != "Darwin"
if FAST_GPU:
    keras.mixed_precision.set_global_policy("mixed_float16")

# --- Command-line options (see the docstring at the top) ---
parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--smoke", action="store_true",
                    help=f"quick end-to-end check: {SMOKE_TRAIN} training participants, 1 epoch, 1 seed")
parser.add_argument("--seeds", type=int, default=len(SEEDS),
                    help=f"how many of the seeds {SEEDS} to run (default: all)")
parser.add_argument("--first-seed", type=int, default=0,
                    help=f"index in {SEEDS} of the first seed to run (default: 0); use it to add seeds "
                         f"to an earlier run, e.g. --first-seed 1 --seeds 2 runs seeds 1 and 2")
parser.add_argument("--final", action="store_true",
                    help="also score the test set; this is the final evaluation, run it only once")
parser.add_argument("--epochs", type=int, default=EPOCHS,
                    help=f"number of training epochs (default: {EPOCHS}, as in Jain et al.)")
parser.add_argument("--frozen-layers", type=int, default=FROZEN_LAYERS,
                    help="freeze the embeddings and the lower N encoder layers of BERT; "
                         f"only the layers above and the heads are trained (default: {FROZEN_LAYERS} = nothing frozen)")
parser.add_argument("--check", action="store_true",
                    help="no training: build the model, print trainable vs. frozen parameters, run one forward pass")
parser.add_argument("--target", choices=TARGETS, default=TARGET,
                    help=f"which rating to predict: observer ratings or self-reports (default: {TARGET})")
args = parser.parse_args()
if args.smoke and args.final:
    parser.error("--smoke and --final cannot be combined")
if args.check and args.final:
    parser.error("--check and --final cannot be combined")
if args.first_seed < 0:
    parser.error("--first-seed must be 0 or more")
if not 1 <= args.seeds <= len(SEEDS) - args.first_seed:
    parser.error(f"--seeds must be between 1 and {len(SEEDS) - args.first_seed} when --first-seed is {args.first_seed}")
if args.epochs < 1:
    parser.error("--epochs must be at least 1")
if args.frozen_layers < 0:
    parser.error("--frozen-layers must be 0 or more")  # the upper limit is checked once BERT is loaded

# What this run actually uses. A smoke test trains one epoch with the first seed only;
# a check builds the model once and does not train at all.
if args.smoke or args.check:
    epochs = 1
    seeds = SEEDS[:1]
else:
    epochs = args.epochs
    seeds = SEEDS[args.first_seed:args.first_seed + args.seeds]
# The run name is the start time, e.g. "2026-12-04_1430"; it names the files in RESULTS_DIR.
run_name = datetime.now().strftime("%Y-%m-%d_%H%M")
if args.target == "self":
    run_name += "_self"  # so self-report runs are easy to tell apart from the observer runs
if args.final:
    run_name += "_final"


# =====================================================================================================
# 2. Helper functions (each one is used more than once below)
# =====================================================================================================
def clean(texts):
    """Clean texts as in Jain et al.: replace links and punctuation with a space.

    Uses pandas (Python regular expressions), not tf.strings: TensorFlow's RE2 treats \\w as ASCII only,
    so letters like "é" or "ü" would be removed.
    """
    # Links (http://..., https://..., www....) become a space.
    texts = texts.str.replace(r"https?://\S+|www\.\S+", " ", regex=True)
    # Punctuation and underscores become a space, e.g. "I'm" -> "I m".
    texts = texts.str.replace(r"[^\w\s]|_", " ", regex=True)
    # Several spaces in a row become one space; spaces at the start and end are removed.
    return texts.str.replace(r"\s+", " ", regex=True).str.strip()


def encode(data, preprocessor):
    """Turn the four answers of every participant in `data` into BERT inputs.

    The preprocessor returns three arrays per answer:
    - token_ids: the word pieces as ID numbers, with [CLS] at the start and [SEP] at the end
    - segment_ids: all zeros here, because each text is a single sentence segment
    - padding_mask: 1 for real tokens, 0 for padding up to MAX_TOKENS
    The keys of the returned dictionary match the names of the model's Input layers, e.g. "q3_token_ids".
    """
    inputs = {}
    for question in QUESTIONS.values():
        tokens = preprocessor(clean(data[f"{question}_text"]).to_numpy())
        for name, values in tokens.items():
            inputs[f"{question}_{name}"] = keras.ops.convert_to_numpy(values).astype("int32")
    return inputs


def trim_padding(participant):
    """Cut one participant's four padded answers back to their real length (the tokens with padding_mask 1)."""
    trimmed = {}
    for question in QUESTIONS.values():
        length = tf.reduce_sum(participant[f"{question}_padding_mask"])
        for name in ("token_ids", "segment_ids", "padding_mask"):
            key = f"{question}_{name}"
            trimmed[key] = participant[key][:length]
    return trimmed


def make_dataset(inputs, labels=None, shuffle_seed=None):
    """Batches for fit/predict, padded only to the longest answer in each batch instead of always to 512 tokens.

    BERT ignores padded positions (padding_mask), so the predictions are the same as with 512-token padding.
    Shorter inputs only save memory and time: the median answer has ~175 tokens.
    """
    if labels is None:
        dataset = tf.data.Dataset.from_tensor_slices(inputs)
    else:
        dataset = tf.data.Dataset.from_tensor_slices((inputs, labels))

    # Training data: a new random order in every epoch, reproducible per seed.
    if shuffle_seed is not None:
        n_participants = len(inputs["q3_token_ids"])
        dataset = dataset.shuffle(n_participants, seed=shuffle_seed, reshuffle_each_iteration=True)

    if labels is None:
        dataset = dataset.map(trim_padding)
    else:
        dataset = dataset.map(lambda participant, label: (trim_padding(participant), label))
    # padded_batch pads with 0, which is the [PAD] token, segment 0 and mask 0.
    return dataset.padded_batch(BATCH_SIZE)


def targets(data):
    """The four ratings to predict (--target) as model targets. The keys match the names of the model's outputs."""
    return {trait: data[target_column(trait, args.target)].to_numpy("float32") for trait in QUESTIONS}


def mse(data, predictions):
    """Mean squared error per trait and the mean over the four traits."""
    scores = {}
    for trait in QUESTIONS:
        y_true = data[target_column(trait, args.target)].to_numpy("float32")
        y_pred = np.ravel(np.asarray(predictions[trait], dtype="float32"))  # shape (n, 1) -> (n,)
        scores[trait] = float(np.mean((y_pred - y_true) ** 2))
    scores["mean"] = float(np.mean(list(scores.values())))
    return scores


def correlation_and_r_squared(data, predictions):
    """Correlation (r) and explained variance (R²) between predictions and actual ratings, per trait and mean.

    These are easier to interpret than MSE: r = 0 means no relation, R² = 0 means no better than predicting the
    mean of this split, and R² < 0 means worse than that. If a model predicts the same value for everyone,
    r is undefined and becomes NaN.
    """
    correlations = {}
    r_squared = {}
    for trait in QUESTIONS:
        y_true = data[target_column(trait, args.target)].to_numpy("float32")
        y_pred = np.ravel(np.asarray(predictions[trait], dtype="float32"))  # shape (n, 1) -> (n,)
        correlations[trait] = float(np.corrcoef(y_true, y_pred)[0, 1])
        squared_errors = np.sum((y_true - y_pred) ** 2)
        squared_deviations = np.sum((y_true - np.mean(y_true)) ** 2)
        r_squared[trait] = float(1 - squared_errors / squared_deviations)
    correlations["mean"] = float(np.mean(list(correlations.values())))
    r_squared["mean"] = float(np.mean(list(r_squared.values())))
    return correlations, r_squared


def summarise_fit(scores, prefix):
    """Average and SD over seeds of r and R² for one split ("val_" or "test_")."""
    columns = [*QUESTIONS, "mean"]
    rows = {}
    for measure, label in (("r", "r"), ("r2", "R²")):
        values = scores[[f"{prefix}{measure}_{column}" for column in columns]]
        values.columns = columns  # "val_r_H" -> "H"
        rows[f"{label} (average over seeds)"] = values.mean()
        rows[f"{label} (SD over seeds)"] = values.std()
    return pd.DataFrame(rows).T[columns]


def summarise(scores, prefix, baseline, zhang=None):
    """Average and SD over seeds for one split ("val_" or "test_"), next to the mean baseline and Zhang et al."""
    columns = [*QUESTIONS, "mean"]
    ours = scores[[prefix + column for column in columns]]
    ours.columns = columns  # "val_H" -> "H", so the rows line up with the baseline and Zhang
    rows = {"ours (average over seeds)": ours.mean(), "ours (SD over seeds)": ours.std()}
    if zhang is not None:
        rows["Zhang Personality BERT"] = pd.Series(zhang)
    rows["mean baseline"] = pd.Series(baseline)
    return pd.DataFrame(rows).T[columns]


# =====================================================================================================
# 3. Load the data and split it
# =====================================================================================================
data = pd.read_csv(DATA_FILE, encoding="utf-8-sig")

# Stop with a clear message if a transcript or target is missing. Otherwise a missing text could silently
# become the string "nan" and a missing target would break the loss.
text_columns = [column for column in data.columns if column.startswith("q") and column.endswith("_text")]
target_columns = [target_column(trait, args.target) for trait in QUESTIONS]
missing = data[text_columns + target_columns].isna().groupby(data["split"]).sum()
if missing.to_numpy().sum() > 0:
    missing = missing.loc[:, missing.sum() > 0]  # only show the columns that have missing values
    raise ValueError(f"Missing values in the data (count per split):\n{missing.to_string()}")

train = data[data["split"] == "training"]
val = data[data["split"] == "validation"]
test = data[data["split"] == "testing"]
if args.smoke or args.check:  # a smoke test or a check only needs a few participants
    train = train.head(SMOKE_TRAIN)
    val = val.head(SMOKE_VAL)
print(f"Participants: {len(train)} train, {len(val)} validation, {len(test)} test")

if args.smoke:
    run_note = " (smoke test)"
elif args.check:
    run_note = " (check, no training)"
else:
    run_note = ""
print(f"Run {run_name}{run_note}: {args.target} ratings, {PRESET}, {MAX_TOKENS} tokens, lr {LEARNING_RATE}, "
      f"batch {BATCH_SIZE} x {ACCUMULATION_STEPS}, {epochs} epochs, {args.frozen_layers} frozen layers, "
      f"seeds {seeds}")


# =====================================================================================================
# 4. Tokenise the answers
# =====================================================================================================
# How many answers are longer than BERT can read? Those are cut at the end.
# The tokenizer returns one list of token IDs per answer; the lists have different lengths.
tokenizer = keras_hub.models.BertTokenizer.from_preset(PRESET)
all_answers = pd.concat([clean(data[f"{question}_text"]) for question in QUESTIONS.values()]).to_numpy()
answer_lengths = np.array([len(token_ids) for token_ids in tokenizer(all_answers.tolist())])
# MAX_TOKENS - 2, because [CLS] and [SEP] also take a place.
n_cut = int(np.sum(answer_lengths > MAX_TOKENS - 2))
print(f"Answers cut at {MAX_TOKENS} tokens: {n_cut} of {len(all_answers)}")

# The preprocessor tokenises, adds [CLS] and [SEP], and pads or cuts every text to MAX_TOKENS.
# We tokenise everything once here, so this work is not repeated in every epoch.
preprocessor = keras_hub.models.BertTextClassifierPreprocessor.from_preset(PRESET, sequence_length=MAX_TOKENS)
x_train = encode(train, preprocessor)
x_val = encode(val, preprocessor)
if args.final:
    x_test = encode(test, preprocessor)  # the test set is only tokenised and scored in the final run
y_train = targets(train)
y_val = targets(val)


# =====================================================================================================
# 5. Mean baseline: always predict the training mean
# Every model has to beat this simple reference to be useful.
# =====================================================================================================
# The heads start at these means too (section 6), so they always belong to the rating that is predicted.
train_mean = {trait: train[target_column(trait, args.target)].mean() for trait in QUESTIONS}
baseline_val = mse(val, {trait: keras.ops.full((len(val),), train_mean[trait]) for trait in QUESTIONS})
print("Mean baseline, validation MSE:", {key: round(value, 3) for key, value in baseline_val.items()})


# =====================================================================================================
# 6. Train one model per seed
# =====================================================================================================
# One row per seed: best epoch, minutes, validation MSE, r and R² (and the same for the test set in the final run).
score_rows = []
history_tables = []  # losses per epoch and seed, for learning curves
# Predictions per seed, kept in memory for the comparison with Zhang et al. (section 9). Never saved to a file.
val_predictions_per_seed = []
test_predictions_per_seed = []  # final run only
for seed in seeds:
    print(f"\n=== Seed {seed} ===")

    # Start every seed from a clean state, so the runs do not influence each other.
    keras.backend.clear_session()
    keras.utils.set_random_seed(seed)  # sets the Python, NumPy and TensorFlow seeds at once

    # --- Build the model (Keras functional API: 4 inputs, 4 outputs) ---
    # One BERT encoder, shared by all four answers. By default nothing is frozen: all weights are fine-tuned.
    backbone = keras_hub.models.BertBackbone.from_preset(PRESET)

    # --- Optionally freeze the lower part of BERT (--frozen-layers N) ---
    # Frozen weights keep their pretrained values; only the upper encoder layers and the heads are trained.
    # This gives the model fewer weights to fit, against the overfitting seen in training_documentation.md (R04).
    # The embeddings sit below layer 0, so they are frozen whenever any layer is frozen.
    if args.frozen_layers > backbone.num_layers:
        raise ValueError(f"--frozen-layers is {args.frozen_layers}, but {PRESET} has only {backbone.num_layers} layers")
    if args.frozen_layers > 0:
        frozen_names = ["token_embedding", "position_embedding", "segment_embedding", "embeddings_layer_norm"]
        for layer_number in range(args.frozen_layers):
            frozen_names.append(f"transformer_layer_{layer_number}")
        for layer_name in frozen_names:
            backbone.get_layer(layer_name).trainable = False
        if seed == seeds[0]:
            print(f"Frozen: embeddings and encoder layers 0-{args.frozen_layers - 1}; "
                  f"trained: encoder layers {args.frozen_layers}-{backbone.num_layers - 1} and the heads")

    model_inputs = {}
    model_outputs = {}
    for trait, question in QUESTIONS.items():
        # Three input layers per question: token_ids, segment_ids and padding_mask.
        question_inputs = {}
        for name in ("token_ids", "segment_ids", "padding_mask"):
            input_name = f"{question}_{name}"
            # shape None = any length up to MAX_TOKENS, because make_dataset() trims the padding.
            question_inputs[name] = keras.Input(shape=(None,), dtype="int32", name=input_name)
            model_inputs[input_name] = question_inputs[name]

        # The same backbone reads every answer. "sequence_output" has one 768-number vector per token.
        bert_output = backbone(question_inputs)["sequence_output"]

        # The [CLS] vector is at position 0. We use it, not BERT's pooled output (as in Jain et al.).
        cls_vector = bert_output[:, 0, :]

        # One linear head per trait. dtype float32 keeps the output precise under mixed precision.
        # Head initialisation (our choice; Jain et al. and Zhang et al. do not report it): the bias starts at the
        # trait's training mean and the weights start small (BERT's own N(0, 0.02)). The model then starts at the
        # mean baseline instead of predicting ~0 on a 1-5 scale, so training learns differences between people
        # instead of first spending many of its few weight updates (lr 1e-5) on the offset.
        head = keras.layers.Dense(
            1,
            activation="linear",
            dtype="float32",
            name=f"head_{trait}",
            kernel_initializer=keras.initializers.TruncatedNormal(stddev=0.02),
            bias_initializer=keras.initializers.Constant(float(train_mean[trait])),
        )
        model_outputs[trait] = head(cls_vector)

    model = keras.Model(inputs=model_inputs, outputs=model_outputs, name="personality_bert")

    # --- Compile ---
    # One MSE loss per output. Keras adds the four losses with equal weights.
    # Gradient accumulation averages the gradients of ACCUMULATION_STEPS batches before each weight update.
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE, gradient_accumulation_steps=ACCUMULATION_STEPS),
        loss={trait: keras.losses.MeanSquaredError() for trait in QUESTIONS},
        jit_compile=FAST_GPU,
    )
    if seed == seeds[0]:
        model.summary()

    # --- Check only (--check): count parameters, one forward pass, no training ---
    if args.check:
        n_trainable = sum(int(np.prod(weight.shape)) for weight in model.trainable_weights)
        n_frozen = sum(int(np.prod(weight.shape)) for weight in model.non_trainable_weights)
        print(f"\nTrainable parameters: {n_trainable:,}")
        print(f"Frozen parameters:    {n_frozen:,}")
        # BERT's pooler counts as trainable but never gets a gradient, because the heads read [CLS] directly.
        print(f"(of the trainable ones, {backbone.get_layer('pooled_dense').count_params():,} belong to BERT's "
              "unused pooler)")
        check_predictions = model.predict(make_dataset(x_val), verbose=0)
        for trait in QUESTIONS:
            values = np.ravel(check_predictions[trait])
            print(f"Forward pass, head_{trait}: {len(values)} predictions, "
                  f"min {values.min():.3f}, max {values.max():.3f} (training mean {train_mean[trait]:.3f})")
        break

    # --- Train ---
    # patience=epochs means: never stop early, always train all epochs. At the end Keras restores the
    # weights of the epoch with the lowest validation loss (the summed MSE, so also the lowest mean MSE).
    keep_best_epoch = keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=epochs, restore_best_weights=True
    )
    # One progress bar for the epochs, one for the batches of the current epoch.
    progress_bar = TqdmCallback(verbose=1)
    start_time = time.time()
    history = model.fit(
        make_dataset(x_train, y_train, shuffle_seed=seed),
        validation_data=make_dataset(x_val, y_val),
        epochs=epochs,
        callbacks=[keep_best_epoch, progress_bar],
        verbose=0,      # Keras's own bar is replaced by the tqdm bar
        shuffle=False,  # make_dataset() already reshuffles the training data every epoch
    )
    minutes = (time.time() - start_time) / 60

    # Losses per epoch, for learning curves.
    epoch_table = pd.DataFrame(history.history)
    epoch_table.insert(0, "epoch", range(1, len(epoch_table) + 1))
    epoch_table.insert(0, "seed", seed)
    history_tables.append(epoch_table)

    # --- Evaluate the best epoch on the validation set ---
    # keep_best_epoch has restored the weights of the best epoch.
    best_epoch = int(np.argmin(history.history["val_loss"])) + 1
    # target, epochs and frozen_layers are stored too, so the results files of different variants can be told apart.
    row = {
        "seed": seed,
        "target": args.target,
        "epochs": epochs,
        "frozen_layers": args.frozen_layers,
        "best_epoch": best_epoch,
        "minutes": round(minutes, 1),
    }
    print("Scoring the validation set ...")
    val_predictions = model.predict(make_dataset(x_val), verbose=0)
    val_predictions_per_seed.append(val_predictions)
    val_scores = mse(val, val_predictions)
    for key, value in val_scores.items():
        row[f"val_{key}"] = value
    print(f"Best epoch {best_epoch}, validation MSE:", {key: round(value, 3) for key, value in val_scores.items()})
    val_correlations, val_r_squared = correlation_and_r_squared(val, val_predictions)
    for key, value in val_correlations.items():
        row[f"val_r_{key}"] = value
    for key, value in val_r_squared.items():
        row[f"val_r2_{key}"] = value
    print("Validation r:", {key: round(value, 3) for key, value in val_correlations.items()})
    print("Validation R²:", {key: round(value, 3) for key, value in val_r_squared.items()})

    if args.final:
        # --- Evaluate on the test set (final run only) ---
        # The test set is only used here, after training and epoch selection are finished.
        test_predictions = model.predict(make_dataset(x_test), verbose=0)
        test_predictions_per_seed.append(test_predictions)
        test_scores = mse(test, test_predictions)
        for key, value in test_scores.items():
            row[f"test_{key}"] = value
        print("Test MSE:", {key: round(value, 3) for key, value in test_scores.items()})
        test_correlations, test_r_squared = correlation_and_r_squared(test, test_predictions)
        for key, value in test_correlations.items():
            row[f"test_r_{key}"] = value
        for key, value in test_r_squared.items():
            row[f"test_r2_{key}"] = value
        print("Test r:", {key: round(value, 3) for key, value in test_correlations.items()})
        print("Test R²:", {key: round(value, 3) for key, value in test_r_squared.items()})

    score_rows.append(row)

    # --- Save after every seed ---
    # So a crash late in a long run does not lose the earlier seeds. Aggregate numbers only, safe to commit.
    if not args.smoke:
        RESULTS_DIR.mkdir(exist_ok=True)
        pd.DataFrame(score_rows).round(4).to_csv(RESULTS_DIR / f"{run_name}_scores.csv", index=False)
        pd.concat(history_tables).round(4).to_csv(RESULTS_DIR / f"{run_name}_history.csv", index=False)
        print(f"Saved seed {seed} to {RESULTS_DIR.name}/{run_name}_scores.csv and _history.csv")


# =====================================================================================================
# 7. Summary table on the validation set: our model vs. the mean baseline
# =====================================================================================================
if args.check:
    print("\nCheck finished: no training, nothing saved.")
    raise SystemExit

scores = pd.DataFrame(score_rows)
val_summary = summarise(scores, "val_", baseline_val)
print(f"\nValidation MSE ({len(val)} participants, {len(seeds)} seed(s))\n{val_summary.round(3).to_string()}")

# Correlation and R² on the validation set. Like the validation MSE they are optimistic, because the best epoch
# was chosen on these same participants. The mean baseline has no r (constant prediction) and R² slightly below 0.
val_fit_summary = summarise_fit(scores, "val_")
print(f"\nValidation correlation and R² ({len(val)} participants, {len(seeds)} seed(s))\n"
      f"{val_fit_summary.round(3).to_string()}")
if not args.smoke:
    val_fit_summary.round(4).to_csv(RESULTS_DIR / f"{run_name}_r_r2.csv")


# =====================================================================================================
# 8. Final run only: summary tables on the test set
# =====================================================================================================
if args.final:
    # Table 1: test MSE, our model vs. Zhang et al. vs. the mean baseline.
    baseline_test = mse(test, {trait: keras.ops.full((len(test),), train_mean[trait]) for trait in QUESTIONS})
    # Zhang et al. predict observer ratings, so their column only appears next to our observer results.
    if args.target == "observer":
        zhang_for_table = ZHANG_MSE
    else:
        zhang_for_table = None
    summary = summarise(scores, "test_", baseline_test, zhang=zhang_for_table)
    print(f"\nTest MSE ({len(test)} participants, {len(seeds)} seeds)\n{summary.round(3).to_string()}")

    # Table 2: correlation and R² of our predictions with the actual ratings (averaged over seeds).
    # Zhang et al. report only MSE, so there is no column to compare with. The mean baseline has R² slightly
    # below 0 (it predicts the training mean, not the test mean) and no correlation (its prediction is constant).
    fit_summary = summarise_fit(scores, "test_")
    print(f"\nTest correlation and R² ({len(test)} participants, {len(seeds)} seeds)\n"
          f"{fit_summary.round(3).to_string()}")

    # Save only aggregate numbers (no participant data), so the files may be committed.
    # The self-report results get their own files, so they never overwrite the observer results.
    if args.target == "observer":
        final_name = "replication_results"
    else:
        final_name = "replication_results_self"
    summary.round(4).to_csv(Path(__file__).with_name(f"{final_name}.csv"))
    fit_summary.round(4).to_csv(Path(__file__).with_name(f"{final_name}_r_r2.csv"))


# =====================================================================================================
# 9. How close are we to Zhang et al.? And the learning curves (both made by report.py).
# This runs last, after all the results files above are saved, so an error here cannot lose any results.
# =====================================================================================================
# The final run compares on the test set, like Zhang et al. All other runs use the validation set as a preview:
# those are other participants than Zhang's test set, so the comparison is only a rough indication.
# Zhang et al. predict observer ratings, so self-report runs have nothing to compare with.
compare = args.target == "observer"
if compare:
    if args.final:
        comparison = compare_with_zhang(targets(test), test_predictions_per_seed)
        comparison_note = f"test set, {len(test)} participants"
    else:
        comparison = compare_with_zhang(y_val, val_predictions_per_seed)
        comparison_note = f"validation set, {len(val)} participants: a preview, Zhang et al. report test MSE"
    print(f"\nHow close are we to Zhang et al.? ({comparison_note}, {len(seeds)} seed(s))\n"
          f"{comparison.round(3).to_string()}")

if not args.smoke:
    if compare:
        comparison.round(4).to_csv(RESULTS_DIR / f"{run_name}_vs_zhang.csv")
    curves_title = (f"Run {run_name}: {args.target} ratings, {len(seeds)} seed(s), {epochs} epochs, "
                    f"{args.frozen_layers} frozen layers")
    plot_learning_curves(pd.concat(history_tables), baseline_val, RESULTS_DIR / f"{run_name}_curves.png",
                         title=curves_title, show_zhang=compare)

if args.smoke:
    print("\nSmoke test finished, nothing saved. Add a short entry to training_documentation.md (time per batch).")
else:
    saved_files = "_scores.csv, _history.csv, _r_r2.csv, _curves.png"
    if compare:
        saved_files += " and _vs_zhang.csv"
    print(f"\nSaved in {RESULTS_DIR}: {run_name}{saved_files}. "
          "Add this run to training_documentation.md (MSE, r and R², learning curves).")

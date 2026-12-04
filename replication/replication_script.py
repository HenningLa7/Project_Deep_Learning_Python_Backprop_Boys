"""Initial replication of Personality BERT (Jain et al., 2022), adapted to regression.

Spec: replication/instructions_replication.html. One shared BERT reads the answers to q3-q6 separately;
the [CLS] vector of each answer goes into its own linear head (q3->H, q4->X, q5->A, q6->C).

Training is started by a team member in their own terminal, never by an AI agent (see CLAUDE.md):
    python replication/replication_script.py --smoke     # end-to-end check: 32 participants, 1 epoch, 1 seed
    python replication/replication_script.py --seeds 1   # tryout with one seed (validation MSE only)
    python replication/replication_script.py             # all seeds (validation MSE only)
    python replication/replication_script.py --final     # all seeds + test MSE: only once, at the very end
Each run (except --smoke) writes aggregate scores to replication/results/. Log every run in TRAINING_LOG.md.
"""
import argparse
import os
import platform
import time
import warnings
from datetime import datetime
from pathlib import Path

os.environ["KERAS_BACKEND"] = "tensorflow"  # must be set before Keras is imported

# The heads read the [CLS] hidden state, not BERT's pooled output, so the pooler layer never gets a gradient.
# Keras warns about that; the warning is expected, so hide exactly this one (other missing gradients still warn).
warnings.filterwarnings("ignore", message=r"Gradients do not exist for variables \['pooled_dense/kernel', "
                                          r"'pooled_dense/bias'\]")

import keras
import keras_hub
import numpy as np
import pandas as pd
import tensorflow as tf
from tqdm.keras import TqdmCallback  # progress bar for epochs and batches

# --- Settings (all from the spec) ---
DATA_FILE = Path(__file__).resolve().parent.parent / "data" / "AVI_Personality_transcripts.csv"
RESULTS_DIR = Path(__file__).resolve().parent / "results"  # aggregate scores only, safe to commit
PRESET = "bert_base_en_uncased"
MAX_TOKENS = 512
LEARNING_RATE = 1e-5
EPOCHS = 20
# Participants per step. 1 x 32 accumulation steps = Jain's batch size of 32 (Keras averages the accumulated
# gradients, so this is the same update as one batch of 32). 8 per step ran out of memory on a Mac (TRAINING_LOG R01).
BATCH_SIZE = 1
ACCUMULATION_STEPS = 32
SEEDS = [0, 1, 2, 3, 4]
QUESTIONS = {"H": "q3", "X": "q4", "A": "q5", "C": "q6"}  # fixed routing: trait -> question
ZHANG_MSE = {"H": 0.117, "X": 0.292, "A": 0.090, "C": 0.250, "mean": 0.187}  # Zhang et al., Table 5
SMOKE_TRAIN, SMOKE_VAL = 32, 8  # --smoke: 32 participants = exactly one accumulated weight update

# --- Speed-ups that do not change the model ---
# Mixed precision and XLA compilation only on an NVIDIA GPU; the Apple GPU does not support them reliably.
FAST_GPU = bool(tf.config.list_physical_devices("GPU")) and platform.system() != "Darwin"
if FAST_GPU:
    keras.mixed_precision.set_global_policy("mixed_float16")


def clean(texts):
    """Replace links and punctuation with a space, then collapse repeated spaces (as in Jain et al.)."""
    texts = texts.str.replace(r"https?://\S+|www\.\S+", " ", regex=True)
    texts = texts.str.replace(r"[^\w\s]|_", " ", regex=True)
    return texts.str.replace(r"\s+", " ", regex=True).str.strip()


def encode(data, preprocessor):
    """Tokenise all answers once, before training. Returns the model inputs for one data split."""
    inputs = {}
    for question in QUESTIONS.values():
        tokens = preprocessor(clean(data[f"{question}_text"]).to_numpy())
        for name, values in tokens.items():  # token_ids, segment_ids, padding_mask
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
    if shuffle_seed is not None:  # training data: new random order every epoch, reproducible per seed
        n_participants = len(inputs["q3_token_ids"])
        dataset = dataset.shuffle(n_participants, seed=shuffle_seed, reshuffle_each_iteration=True)

    if labels is None:
        dataset = dataset.map(trim_padding)
    else:
        dataset = dataset.map(lambda participant, label: (trim_padding(participant), label))
    return dataset.padded_batch(BATCH_SIZE)  # pads with 0 = [PAD] token, segment 0, mask 0


def targets(data):
    return {trait: data[f"p_{trait}_observer"].to_numpy("float32") for trait in QUESTIONS}


def build_model(train_mean):
    """BERT + four linear heads. train_mean: training-set mean of each trait, used to initialise the head biases."""
    backbone = keras_hub.models.BertBackbone.from_preset(PRESET)  # shared, nothing frozen
    inputs, outputs = {}, {}
    for trait, question in QUESTIONS.items():
        question_inputs = {}
        for name in ("token_ids", "segment_ids", "padding_mask"):
            key = f"{question}_{name}"
            # None = any length up to MAX_TOKENS, because make_dataset() trims the padding.
            inputs[key] = question_inputs[name] = keras.Input((None,), dtype="int32", name=key)
        cls = backbone(question_inputs)["sequence_output"][:, 0, :]  # [CLS], not the pooled output
        # Head initialisation (our choice; Jain et al. and Zhang et al. do not report it): the bias starts at the
        # trait's training mean and the weights start small (BERT's own N(0, 0.02)). The model then starts at the
        # mean baseline instead of predicting ~0 on a 1-5 scale, so training learns differences between people
        # instead of first spending many of its few weight updates (lr 1e-5) on the offset.
        head = keras.layers.Dense(
            1, dtype="float32", name=f"head_{trait}",
            kernel_initializer=keras.initializers.TruncatedNormal(stddev=0.02),
            bias_initializer=keras.initializers.Constant(float(train_mean[trait])),
        )
        outputs[trait] = head(cls)

    model = keras.Model(inputs, outputs)
    model.compile(
        optimizer=keras.optimizers.Adam(LEARNING_RATE, gradient_accumulation_steps=ACCUMULATION_STEPS),
        loss={trait: "mse" for trait in QUESTIONS},  # Keras sums the four losses with equal weights
        jit_compile=FAST_GPU,
    )
    return model


def mse(data, predictions):
    """MSE per trait and the mean over the four traits."""
    scores = {t: float(np.mean((np.ravel(predictions[t]) - data[f"p_{t}_observer"]) ** 2)) for t in QUESTIONS}
    scores["mean"] = float(np.mean(list(scores.values())))
    return scores


def summarise(scores, prefix, baseline, zhang=None):
    """Average and SD over seeds for one split ("val_" or "test_"), next to the mean baseline and Zhang et al."""
    columns = [*QUESTIONS, "mean"]
    ours = scores[[prefix + column for column in columns]]
    ours.columns = columns
    rows = {"ours (average over seeds)": ours.mean(), "ours (SD over seeds)": ours.std()}
    if zhang is not None:
        rows["Zhang Personality BERT"] = pd.Series(zhang)
    rows["mean baseline"] = pd.Series(baseline)
    return pd.DataFrame(rows).T[columns]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--smoke", action="store_true",
                        help=f"quick end-to-end check: {SMOKE_TRAIN} training participants, 1 epoch, 1 seed")
    parser.add_argument("--seeds", type=int, default=len(SEEDS),
                        help=f"how many of the seeds {SEEDS} to run (default: all)")
    parser.add_argument("--final", action="store_true",
                        help="also score the test set; this is the final evaluation, run it only once")
    args = parser.parse_args()
    if args.smoke and args.final:
        parser.error("--smoke and --final cannot be combined")
    if not 1 <= args.seeds <= len(SEEDS):
        parser.error(f"--seeds must be between 1 and {len(SEEDS)}")
    return args


def main():
    args = parse_args()
    epochs = 1 if args.smoke else EPOCHS
    seeds = SEEDS[:1] if args.smoke else SEEDS[:args.seeds]
    run_name = datetime.now().strftime("%Y-%m-%d_%H%M") + ("_final" if args.final else "")

    data = pd.read_csv(DATA_FILE, encoding="utf-8-sig")
    train, val, test = (data[data["split"] == s] for s in ("training", "validation", "testing"))
    if args.smoke:
        train, val = train.head(SMOKE_TRAIN), val.head(SMOKE_VAL)
    print(f"Run {run_name}{' (smoke test)' if args.smoke else ''}: {PRESET}, {MAX_TOKENS} tokens, "
          f"lr {LEARNING_RATE}, batch {BATCH_SIZE} x {ACCUMULATION_STEPS}, {epochs} epochs, seeds {seeds}, "
          f"{len(train)} train / {len(val)} validation participants")

    # Report how many answers are longer than BERT can read.
    tokenizer = keras_hub.models.BertTokenizer.from_preset(PRESET)
    answers = pd.concat([clean(data[f"{q}_text"]) for q in QUESTIONS.values()])
    n_cut = sum(len(tokenizer(text)) > MAX_TOKENS - 2 for text in answers)  # -2 for [CLS] and [SEP]
    print(f"Answers cut at {MAX_TOKENS} tokens: {n_cut} of {len(answers)}")

    preprocessor = keras_hub.models.BertTextClassifierPreprocessor.from_preset(PRESET, sequence_length=MAX_TOKENS)
    x_train, x_val = (encode(part, preprocessor) for part in (train, val))
    if args.final:
        x_test = encode(test, preprocessor)  # the test set is only tokenised and scored in the final run

    # Mean baseline: always predict the training mean.
    train_mean = {t: train[f"p_{t}_observer"].mean() for t in QUESTIONS}
    baseline_val = mse(val, {t: np.full(len(val), train_mean[t]) for t in QUESTIONS})
    print("Mean baseline, validation MSE:", {k: round(v, 3) for k, v in baseline_val.items()})

    score_rows, history_tables = [], []
    for seed in seeds:
        print(f"\n=== Seed {seed} ===")
        keras.backend.clear_session()
        keras.utils.set_random_seed(seed)
        model = build_model(train_mean)
        # patience=epochs: always train all epochs; at the end Keras restores the weights of the epoch with the
        # lowest validation loss (the summed MSE, so the same epoch as the lowest mean MSE).
        keep_best = keras.callbacks.EarlyStopping("val_loss", patience=epochs, restore_best_weights=True)
        progress_bar = TqdmCallback(verbose=1)  # one bar for the epochs, one for the batches of the current epoch
        start = time.time()
        history = model.fit(
            make_dataset(x_train, targets(train), shuffle_seed=seed),
            validation_data=make_dataset(x_val, targets(val)),
            epochs=epochs, callbacks=[keep_best, progress_bar], verbose=0,
            shuffle=False,  # make_dataset() already reshuffles the training data every epoch
        )
        minutes = (time.time() - start) / 60

        # Losses per epoch, for learning curves.
        epoch_table = pd.DataFrame(history.history)
        epoch_table.insert(0, "epoch", range(1, len(epoch_table) + 1))
        epoch_table.insert(0, "seed", seed)
        history_tables.append(epoch_table)

        # Scores of the best epoch (keep_best has restored its weights).
        best_epoch = int(np.argmin(history.history["val_loss"])) + 1
        row = {"seed": seed, "best_epoch": best_epoch, "minutes": round(minutes, 1)}
        print("Scoring the validation set ...")
        val_scores = mse(val, model.predict(make_dataset(x_val), verbose=0))
        row.update({f"val_{k}": v for k, v in val_scores.items()})
        print(f"Best epoch {best_epoch}, validation MSE:", {k: round(v, 3) for k, v in val_scores.items()})
        if args.final:
            # The test set is only used here, after training and epoch selection are finished.
            test_scores = mse(test, model.predict(make_dataset(x_test), verbose=0))
            row.update({f"test_{k}": v for k, v in test_scores.items()})
            print("Test MSE:", {k: round(v, 3) for k, v in test_scores.items()})
        score_rows.append(row)

        if not args.smoke:  # save after every seed, so a crash late in a long run does not lose the earlier seeds
            RESULTS_DIR.mkdir(exist_ok=True)
            pd.DataFrame(score_rows).round(4).to_csv(RESULTS_DIR / f"{run_name}_scores.csv", index=False)
            pd.concat(history_tables).round(4).to_csv(RESULTS_DIR / f"{run_name}_history.csv", index=False)
            print(f"Saved seed {seed} to {RESULTS_DIR.name}/{run_name}_scores.csv and _history.csv")

    scores = pd.DataFrame(score_rows)
    val_summary = summarise(scores, "val_", baseline_val)
    print(f"\nValidation MSE ({len(val)} participants, {len(seeds)} seed(s))\n{val_summary.round(3).to_string()}")

    if args.smoke:
        print("\nSmoke test finished, nothing saved. Add a short entry to TRAINING_LOG.md (time per batch).")
        return

    if args.final:
        baseline_test = mse(test, {t: np.full(len(test), train_mean[t]) for t in QUESTIONS})
        test_summary = summarise(scores, "test_", baseline_test, zhang=ZHANG_MSE)
        print(f"\nTest MSE ({len(test)} participants, {len(seeds)} seeds)\n{test_summary.round(3).to_string()}")
        test_summary.round(4).to_csv(Path(__file__).with_name("replication_results.csv"))  # aggregate numbers only
    print(f"\nSaved {run_name}_scores.csv and {run_name}_history.csv in {RESULTS_DIR}. "
          "Add this run to TRAINING_LOG.md.")


if __name__ == "__main__":
    main()

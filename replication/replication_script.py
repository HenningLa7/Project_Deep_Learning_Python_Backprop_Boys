"""Initial replication of Personality BERT (Jain et al., 2022), adapted to regression.

Spec: replication/instructions_replication.html. One shared BERT reads the answers to q3-q6 separately;
the [CLS] vector of each answer goes into its own linear head (q3->H, q4->X, q5->A, q6->C).

Run (needs a GPU):  python replication/replication_script.py
"""
import os
import platform
from pathlib import Path

os.environ["KERAS_BACKEND"] = "tensorflow"  # must be set before Keras is imported

import keras
import keras_hub
import numpy as np
import pandas as pd
import tensorflow as tf

# --- Settings (all from the spec) ---
DATA_FILE = Path(__file__).resolve().parent.parent / "data" / "AVI_Personality_transcripts.csv"
PRESET = "bert_base_en_uncased"
MAX_TOKENS = 512
LEARNING_RATE = 1e-5
EPOCHS = 20
BATCH_SIZE = 8           # participants per step; 8 x 4 accumulation steps = Jain's batch size of 32
ACCUMULATION_STEPS = 4
SEEDS = [0, 1, 2, 3, 4]
QUESTIONS = {"H": "q3", "X": "q4", "A": "q5", "C": "q6"}  # fixed routing: trait -> question
ZHANG_MSE = {"H": 0.117, "X": 0.292, "A": 0.090, "C": 0.250, "mean": 0.187}  # Zhang et al., Table 5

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


def targets(data):
    return {trait: data[f"p_{trait}_observer"].to_numpy("float32") for trait in QUESTIONS}


def build_model():
    backbone = keras_hub.models.BertBackbone.from_preset(PRESET)  # shared, nothing frozen
    inputs, outputs = {}, {}
    for trait, question in QUESTIONS.items():
        question_inputs = {}
        for name in ("token_ids", "segment_ids", "padding_mask"):
            key = f"{question}_{name}"
            inputs[key] = question_inputs[name] = keras.Input((MAX_TOKENS,), dtype="int32", name=key)
        cls = backbone(question_inputs)["sequence_output"][:, 0, :]  # [CLS], not the pooled output
        outputs[trait] = keras.layers.Dense(1, dtype="float32", name=f"head_{trait}")(cls)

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


def main():
    data = pd.read_csv(DATA_FILE, encoding="utf-8-sig")
    train, val, test = (data[data["split"] == s] for s in ("training", "validation", "testing"))

    # Report how many answers are longer than BERT can read.
    tokenizer = keras_hub.models.BertTokenizer.from_preset(PRESET)
    answers = pd.concat([clean(data[f"{q}_text"]) for q in QUESTIONS.values()])
    n_cut = sum(len(tokenizer(text)) > MAX_TOKENS - 2 for text in answers)  # -2 for [CLS] and [SEP]
    print(f"Answers cut at {MAX_TOKENS} tokens: {n_cut} of {len(answers)}")

    preprocessor = keras_hub.models.BertTextClassifierPreprocessor.from_preset(PRESET, sequence_length=MAX_TOKENS)
    x_train, x_val, x_test = (encode(part, preprocessor) for part in (train, val, test))

    # Mean baseline: always predict the training mean.
    train_mean = {t: train[f"p_{t}_observer"].mean() for t in QUESTIONS}
    baseline_val = mse(val, {t: np.full(len(val), train_mean[t]) for t in QUESTIONS})
    baseline_test = mse(test, {t: np.full(len(test), train_mean[t]) for t in QUESTIONS})
    print("Mean baseline, validation MSE:", {k: round(v, 3) for k, v in baseline_val.items()})

    results = []
    for seed in SEEDS:
        print(f"\n=== Seed {seed} ===")
        keras.backend.clear_session()
        keras.utils.set_random_seed(seed)
        model = build_model()
        # patience=EPOCHS: always train all epochs, then go back to the epoch with the lowest validation loss
        # (the summed MSE, so the same epoch as the lowest mean MSE).
        keep_best = keras.callbacks.EarlyStopping("val_loss", patience=EPOCHS, restore_best_weights=True)
        model.fit(
            x_train, targets(train),
            validation_data=(x_val, targets(val)),
            batch_size=BATCH_SIZE, epochs=EPOCHS, callbacks=[keep_best], verbose=1,
        )
        # The test set is only used here, after training and epoch selection are finished.
        results.append(mse(test, model.predict(x_test, batch_size=BATCH_SIZE)))
        print("Test MSE:", {k: round(v, 3) for k, v in results[-1].items()})

    results = pd.DataFrame(results)
    summary = pd.DataFrame({
        "ours (average over seeds)": results.mean(),
        "ours (SD over seeds)": results.std(),
        "Zhang Personality BERT": pd.Series(ZHANG_MSE),
        "mean baseline": pd.Series(baseline_test),
    }).T[["H", "X", "A", "C", "mean"]]
    print(f"\nTest MSE ({len(test)} participants, {len(SEEDS)} seeds)\n{summary.round(3).to_string()}")
    summary.round(4).to_csv(Path(__file__).with_name("replication_results.csv"))  # aggregate numbers only


if __name__ == "__main__":
    main()

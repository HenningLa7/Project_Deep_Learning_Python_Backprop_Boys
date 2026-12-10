"""Frozen BERT embeddings: one vector per answer, nothing is trained.

Step 1 of the frozen-encoder baseline (step 2 is probe.py, which fits a linear head on these vectors).

What it does:
- Pretrained BERT base reads every answer to the four personality questions (q3-q6) once. It is the same
  pretrained model and the same text cleaning as in the replication, but BERT's weights are never changed.
- Each answer becomes one vector of 768 numbers, in two versions:
    cls   the [CLS] vector (the first position of BERT's output): what the replication's heads read
    mean  the average over all tokens of the answer (padding left out): the usual choice for a frozen encoder,
          because without fine-tuning the [CLS] vector is a weak summary of a text
- The vectors are saved in data/ (git-ignored). They are derived per-participant data: never commit them.
    data/embeddings/bert_base_cls.npz
    data/embeddings/bert_base_mean.npz

Each .npz file holds the participant ids ("id") and one array per question ("q3", "q4", "q5", "q6"), one row
per participant, in the order of the data file. Any other encoder (e.g. SurveyBot3000) only has to write a file
with the same keys into data/embeddings/, and probe.py can score it without changes.

Run by a team member (no training, but BERT reads all 2,584 answers once: roughly 15-30 minutes on a laptop CPU,
longer while a training run uses the same CPU):
    python frozen_encoders/extract_bert.py            # all participants, saves the two files
    python frozen_encoders/extract_bert.py --check    # 8 participants, prints shapes, saves nothing
"""
import argparse
import os
from pathlib import Path

# The Keras backend must be chosen before Keras is imported.
os.environ["KERAS_BACKEND"] = "tensorflow"

import keras
import keras_hub
import numpy as np
import pandas as pd
from tqdm import tqdm  # progress bar over the batches


# =====================================================================================================
# Settings
# =====================================================================================================
REPO_DIR = Path(__file__).resolve().parent.parent
DATA_FILE = REPO_DIR / "data" / "AVI_Personality_transcripts.csv"
EMBEDDINGS_DIR = REPO_DIR / "data" / "embeddings"  # inside data/, so git ignores it
NAME = "bert_base"                # the files are called <NAME>_cls.npz and <NAME>_mean.npz
PRESET = "bert_base_en_uncased"   # the same pretrained BERT as replication_script.py
MAX_TOKENS = 512                  # BERT cannot read more; longer answers are cut (3 of 2,584)
BATCH_SIZE = 8                    # answers per forward pass: only changes speed and memory, not the vectors
QUESTIONS = ["q3", "q4", "q5", "q6"]
CHECK_PARTICIPANTS = 8            # --check: only this many participants


# =====================================================================================================
# Helper functions
# =====================================================================================================
def clean(texts):
    """Clean texts as in Jain et al.: replace links and punctuation with a space.

    Same function as in replication/replication_script.py. It is copied here because importing that script
    would start a training run.
    """
    # Links (http://..., https://..., www....) become a space.
    texts = texts.str.replace(r"https?://\S+|www\.\S+", " ", regex=True)
    # Punctuation and underscores become a space, e.g. "I'm" -> "I m".
    texts = texts.str.replace(r"[^\w\s]|_", " ", regex=True)
    # Several spaces in a row become one space; spaces at the start and end are removed.
    return texts.str.replace(r"\s+", " ", regex=True).str.strip()


def embed_answers(texts, preprocessor, backbone, description):
    """Run frozen BERT over a column of answers.

    Returns two arrays with one row per answer and 768 columns: the [CLS] vectors and the mean vectors.
    """
    # The preprocessor tokenises, adds [CLS] and [SEP], and pads or cuts every answer to MAX_TOKENS.
    tokens = preprocessor(clean(texts).to_numpy())
    token_ids = keras.ops.convert_to_numpy(tokens["token_ids"]).astype("int32")
    segment_ids = keras.ops.convert_to_numpy(tokens["segment_ids"]).astype("int32")
    padding_mask = keras.ops.convert_to_numpy(tokens["padding_mask"]).astype("int32")  # 1 = real token
    lengths = padding_mask.sum(axis=1)

    # Sort the answers by length, so each batch holds answers of similar length and needs little padding.
    # This only saves time: BERT ignores padded positions, so the vectors are the same either way.
    order = np.argsort(lengths)

    n_answers = len(texts)
    cls_vectors = np.zeros((n_answers, backbone.hidden_dim), dtype="float32")
    mean_vectors = np.zeros((n_answers, backbone.hidden_dim), dtype="float32")
    for start in tqdm(range(0, n_answers, BATCH_SIZE), desc=description, unit="batch"):
        batch = order[start:start + BATCH_SIZE]
        batch_length = lengths[batch].max()  # pad only up to the longest answer in this batch
        inputs = {
            "token_ids": token_ids[batch, :batch_length],
            "segment_ids": segment_ids[batch, :batch_length],
            "padding_mask": padding_mask[batch, :batch_length],
        }
        # training=False switches dropout off, so the same answer always gives the same vector.
        output = backbone(inputs, training=False)["sequence_output"]  # (answers, tokens, 768)
        output = keras.ops.convert_to_numpy(output)

        # [CLS] is the first position.
        cls_vectors[batch] = output[:, 0, :]

        # Mean over the real tokens only: multiply padded positions by 0, then divide by the number of real tokens.
        mask = inputs["padding_mask"][:, :, np.newaxis]
        mean_vectors[batch] = (output * mask).sum(axis=1) / mask.sum(axis=1)
    return cls_vectors, mean_vectors


# =====================================================================================================
# Main
# =====================================================================================================
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true",
                        help=f"only {CHECK_PARTICIPANTS} participants, print the shapes, save nothing")
    args = parser.parse_args()

    data = pd.read_csv(DATA_FILE, encoding="utf-8-sig")
    if args.check:
        data = data.head(CHECK_PARTICIPANTS)

    # Stop with a clear message if an answer is missing (it would silently become the text "nan").
    text_columns = [f"{question}_text" for question in QUESTIONS]
    n_missing = int(data[text_columns].isna().sum().sum())
    if n_missing > 0:
        raise ValueError(f"{n_missing} answers are missing in {DATA_FILE.name}")
    print(f"Participants: {len(data)}, answers: {len(data) * len(QUESTIONS)}")

    preprocessor = keras_hub.models.BertTextClassifierPreprocessor.from_preset(PRESET, sequence_length=MAX_TOKENS)
    backbone = keras_hub.models.BertBackbone.from_preset(PRESET)
    backbone.trainable = False  # nothing is trained in this script; this only makes that explicit

    # Participant ids as plain text, so the .npz file can be read without pickle.
    ids = data["id"].to_numpy(dtype=str)
    cls_file = {"id": ids}
    mean_file = {"id": ids}
    for question in QUESTIONS:
        cls_vectors, mean_vectors = embed_answers(data[f"{question}_text"], preprocessor, backbone,
                                                  description=question)
        cls_file[question] = cls_vectors
        mean_file[question] = mean_vectors

    if args.check:
        for question in QUESTIONS:
            print(f"{question}: cls {cls_file[question].shape}, mean {mean_file[question].shape}, "
                  f"all values finite: {np.isfinite(mean_file[question]).all()}")
        print("Check finished: nothing saved.")
        return

    EMBEDDINGS_DIR.mkdir(exist_ok=True)
    for pooling, arrays in (("cls", cls_file), ("mean", mean_file)):
        out_file = EMBEDDINGS_DIR / f"{NAME}_{pooling}.npz"
        np.savez(out_file, **arrays)
        print(f"Saved {out_file.relative_to(REPO_DIR)}")
    print(f"Next: python frozen_encoders/probe.py {NAME}_mean   (and {NAME}_cls)")


if __name__ == "__main__":
    main()

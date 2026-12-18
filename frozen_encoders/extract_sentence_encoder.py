"""Frozen sentence-transformer embeddings: one vector per answer, nothing is trained.

Step 1 of the frozen-encoder runs for sentence transformers (step 2 is probe.py, unchanged). Two models:
    mpnet       all-mpnet-base-v2, a general sentence transformer (built into KerasHub)
    surveybot   SurveyBot3000 (Hommel & Arslan, 2025): all-mpnet-base-v2, further trained on survey items so that
                the similarity of two items predicts how strongly people's answers to them correlate
Both have the same architecture and size, so comparing them shows what the training on survey items adds.

What it does:
- A sentence transformer turns a whole text into one vector itself: it averages its token vectors (mean pooling,
  the "centroid") and scales the result to length 1. These settings, and the maximum input length (384 tokens),
  come with the model; this script does not choose them.
- The text is used as it is (only extra spaces and line breaks are removed). Unlike the BERT runs, punctuation
  stays: sentence transformers were trained on normal text, and the sentence split below needs the full stops.
- Each answer to the four personality questions (q3-q6) becomes one vector of 768 numbers, in two versions:
    full  the whole answer in one go; longer answers are cut after 384 tokens (about 6 % of the answers)
    sent  each sentence separately, then the average of the answer's sentence vectors. Nothing is cut, and every
          piece is about as long as the short texts these models were trained on
- The vectors are saved in data/ (git-ignored). They are derived per-participant data: never commit them.
    data/embeddings/<model>_full.npz
    data/embeddings/<model>_sent.npz
  Same keys as extract_bert.py: "id" and one array per question ("q3" ... "q6"), one row per participant, in the
  order of the data file.

SurveyBot3000 is on Hugging Face with gated access: request it once on the model page
(https://huggingface.co/magnolia-psychometrics/surveybot3000; research use only, cite Hommel & Arslan, 2025) and
log in with a Hugging Face token. If you have the model as a folder instead, pass it with --preset.

Run by a team member (no training, but the model reads all 2,584 answers twice, whole and by sentence; the first
run downloads the model, about 0.4 GB):
    python frozen_encoders/extract_sentence_encoder.py --model mpnet --check   # 8 participants, saves nothing
    python frozen_encoders/extract_sentence_encoder.py --model mpnet           # all participants, saves both files
    python frozen_encoders/extract_sentence_encoder.py --model surveybot
    python frozen_encoders/extract_sentence_encoder.py --model surveybot --preset path/to/surveybot3000
Then, e.g.:
    python frozen_encoders/probe.py mpnet_sent
"""
import argparse
import os
import re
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

# Model name (--model) -> where KerasHub loads it from. "hf://" = Hugging Face, in the format of the
# sentence-transformers library; KerasHub converts it and reads its pooling, normalisation and maximum length.
MODELS = {
    "mpnet": "all_mpnet_base_v2",
    "surveybot": "hf://magnolia-psychometrics/surveybot3000",
}
BATCH_SIZE = 16                   # texts per forward pass: only changes speed and memory, not the vectors
QUESTIONS = ["q3", "q4", "q5", "q6"]
CHECK_PARTICIPANTS = 8            # --check: only this many participants
SENTENCE_END = r"(?<=[.!?])\s+"   # a sentence ends with . ! or ? followed by a space


# =====================================================================================================
# Helper functions
# =====================================================================================================
def tidy(texts):
    """Replace runs of spaces and line breaks with one space. Punctuation stays (unlike the BERT cleaning)."""
    return texts.str.replace(r"\s+", " ", regex=True).str.strip()


def split_sentences(text):
    """Split an answer into sentences. An answer without . ! or ? stays one piece."""
    pieces = re.split(SENTENCE_END, text)
    return [piece for piece in pieces if piece.strip() != ""]


def embed_texts(texts, preprocessor, embedder, description):
    """Run the frozen sentence transformer over a list of texts.

    Returns one row of 768 numbers per text, and how many texts were cut at the maximum length.
    """
    # The preprocessor tokenises, adds the start and end tokens, and pads or cuts every text to the maximum length.
    tokens = preprocessor(np.array(texts, dtype=object))
    token_ids = keras.ops.convert_to_numpy(tokens["token_ids"]).astype("int32")
    padding_mask = keras.ops.convert_to_numpy(tokens["padding_mask"]).astype("int32")  # 1 = real token
    lengths = padding_mask.sum(axis=1)
    n_cut = int((lengths == preprocessor.sequence_length).sum())  # texts that fill the whole length were cut

    # Sort the texts by length, so each batch holds texts of similar length and needs little padding.
    # This only saves time: the model ignores padded positions, so the vectors are the same either way.
    order = np.argsort(lengths)

    vectors = np.zeros((len(texts), embedder.backbone.hidden_dim), dtype="float32")
    for start in tqdm(range(0, len(texts), BATCH_SIZE), desc=description, unit="batch"):
        batch = order[start:start + BATCH_SIZE]
        batch_length = lengths[batch].max()  # pad only up to the longest text in this batch
        inputs = {
            "token_ids": token_ids[batch, :batch_length],
            "padding_mask": padding_mask[batch, :batch_length],
        }
        # training=False switches dropout off, so the same text always gives the same vector.
        # The output is already pooled (one vector per text) and normalised, as the model defines it.
        output = embedder(inputs, training=False)
        vectors[batch] = keras.ops.convert_to_numpy(output)
    return vectors, n_cut


def embed_by_sentence(texts, preprocessor, embedder, description):
    """One vector per answer: the average of the vectors of its sentences.

    Returns the answer vectors, the number of sentences, and how many sentences were cut at the maximum length.
    """
    # All sentences of all answers in one list, plus which answer each sentence came from.
    sentences = []
    answer_of_sentence = []
    for answer_index, text in enumerate(texts):
        for sentence in split_sentences(text):
            sentences.append(sentence)
            answer_of_sentence.append(answer_index)
    answer_of_sentence = np.array(answer_of_sentence)

    sentence_vectors, n_cut = embed_texts(sentences, preprocessor, embedder, description)

    # Average the sentence vectors of each answer: every sentence counts the same, short or long.
    answer_vectors = np.zeros((len(texts), sentence_vectors.shape[1]), dtype="float32")
    for answer_index in range(len(texts)):
        answer_vectors[answer_index] = sentence_vectors[answer_of_sentence == answer_index].mean(axis=0)
    return answer_vectors, len(sentences), n_cut


# =====================================================================================================
# Main
# =====================================================================================================
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=sorted(MODELS), required=True, help="which sentence transformer to use")
    parser.add_argument("--preset", help="load the model from this folder instead (e.g. a copy of SurveyBot3000)")
    parser.add_argument("--check", action="store_true",
                        help=f"only {CHECK_PARTICIPANTS} participants, print the shapes, save nothing")
    args = parser.parse_args()
    preset = args.preset or MODELS[args.model]

    data = pd.read_csv(DATA_FILE, encoding="utf-8-sig")
    if args.check:
        data = data.head(CHECK_PARTICIPANTS)

    # Stop with a clear message if an answer is missing (it would silently become the text "nan").
    text_columns = [f"{question}_text" for question in QUESTIONS]
    n_missing = int(data[text_columns].isna().sum().sum())
    if n_missing > 0:
        raise ValueError(f"{n_missing} answers are missing in {DATA_FILE.name}")
    print(f"Participants: {len(data)}, answers: {len(data) * len(QUESTIONS)}")

    # The preset brings the model's own settings: pooling, normalisation and maximum length.
    # preprocessor=None: this script tokenises itself (above), to pad each batch only to its longest text.
    preprocessor = keras_hub.models.MPNetTextEmbedderPreprocessor.from_preset(preset)
    embedder = keras_hub.models.MPNetTextEmbedder.from_preset(preset, preprocessor=None)
    embedder.trainable = False  # nothing is trained in this script; this only makes that explicit
    print(f"Model: {preset} | pooling: {embedder.pooling_mode}, normalised: {embedder.normalize}, "
          f"maximum length: {preprocessor.sequence_length} tokens")

    # Participant ids as plain text, so the .npz files can be read without pickle.
    ids = data["id"].to_numpy(dtype=str)
    full_file = {"id": ids}
    sent_file = {"id": ids}
    for question in QUESTIONS:
        texts = tidy(data[f"{question}_text"]).to_list()
        full_file[question], n_cut = embed_texts(texts, preprocessor, embedder, f"{question} whole answers")
        sent_file[question], n_sentences, n_cut_sentences = embed_by_sentence(
            texts, preprocessor, embedder, f"{question} sentences")
        print(f"{question}: {n_cut} of {len(texts)} answers cut at {preprocessor.sequence_length} tokens; "
              f"{n_sentences} sentences, {n_cut_sentences} of them cut")

    if args.check:
        for question in QUESTIONS:
            all_finite = np.isfinite(full_file[question]).all() and np.isfinite(sent_file[question]).all()
            print(f"{question}: full {full_file[question].shape}, sent {sent_file[question].shape}, "
                  f"all values finite: {all_finite}")
        print("Check finished: nothing saved.")
        return

    EMBEDDINGS_DIR.mkdir(exist_ok=True)
    for version, arrays in (("full", full_file), ("sent", sent_file)):
        out_file = EMBEDDINGS_DIR / f"{args.model}_{version}.npz"
        np.savez(out_file, **arrays)
        print(f"Saved {out_file.relative_to(REPO_DIR)}")
    print(f"Next: python frozen_encoders/probe.py {args.model}_full   (and {args.model}_sent)")


if __name__ == "__main__":
    main()

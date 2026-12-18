"""How do the three frozen encoders represent personality statements? (no participant data, no training)

The encoders differ only in what they were trained for, so we compare them on the same public texts: the 240
IPIP-HEXACO items (Ashton, Lee & Goldberg, 2007; frozen_encoders/hexaco_ipip_items.csv). Each item belongs to one
facet (e.g. Sincerity) of one trait and is keyed positively ("I tell the truth") or negatively ("I lie").

Every item becomes one vector, exactly as the answers did for the ridge heads:
    bert_base_mean   BERT-base, mean over the tokens (text cleaned as in extract_bert.py)
    mpnet_full       all-mpnet-base-v2, the model's own pooling and normalisation
    surveybot_full   SurveyBot3000, the same

Then the cosine similarity of every pair of items, averaged by pair type:
    same facet, same keying       two items that people answer alike
    same facet, opposite keying   an item and its reverse ("I tell the truth" / "I lie")
    same trait, other facet
    other trait
An encoder that captures personality should rate reversed pairs as dissimilar; one that captures topic and
wording should rate them as similar as any other pair about the same theme.

Writes analysis/results/item_similarity.csv (aggregate only).

Run (about a minute on a laptop CPU; needs the Hugging Face access to SurveyBot3000, see extract_sentence_encoder.py):
    python analysis/encoder_items.py
"""
import sys
from pathlib import Path

import keras_hub
import numpy as np
import pandas as pd

REPO_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_DIR / "frozen_encoders"))  # reuse the embedding code of the frozen-encoder runs

from extract_bert import MAX_TOKENS, PRESET as BERT_PRESET, embed_answers  # noqa: E402
from extract_sentence_encoder import MODELS as SENTENCE_MODELS, embed_texts, tidy  # noqa: E402

ITEMS_FILE = REPO_DIR / "frozen_encoders" / "hexaco_ipip_items.csv"
OUT_FILE = Path(__file__).resolve().parent / "results" / "item_similarity.csv"


def bert_vectors(items):
    """Mean-pooled frozen BERT vectors, as in extract_bert.py."""
    preprocessor = keras_hub.models.BertTextClassifierPreprocessor.from_preset(BERT_PRESET,
                                                                                sequence_length=MAX_TOKENS)
    backbone = keras_hub.models.BertBackbone.from_preset(BERT_PRESET)
    _, mean_vectors = embed_answers(items, preprocessor, backbone, "bert_base_mean")
    return mean_vectors


def sentence_vectors(items, model):
    """Pooled and normalised sentence-transformer vectors, as in extract_sentence_encoder.py."""
    preset = SENTENCE_MODELS[model]
    preprocessor = keras_hub.models.MPNetTextEmbedderPreprocessor.from_preset(preset)
    embedder = keras_hub.models.MPNetTextEmbedder.from_preset(preset, preprocessor=None)
    vectors, _ = embed_texts(tidy(items).to_list(), preprocessor, embedder, f"{model}_full")
    return vectors


def pair_type(item_a, item_b):
    """Label of a pair of items (rows of the item table)."""
    if item_a["domain"] != item_b["domain"]:
        return "other trait"
    if item_a["facet"] != item_b["facet"]:
        return "same trait, other facet"
    if item_a["keyed"] == item_b["keyed"]:
        return "same facet, same keying"
    return "same facet, opposite keying"


def mean_similarity_by_pair_type(vectors, items):
    """Average cosine similarity of all item pairs, per pair type."""
    unit = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    similarity = unit @ unit.T
    rows = []
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            rows.append({"pair_type": pair_type(items.iloc[i], items.iloc[j]), "cosine": similarity[i, j]})
    pairs = pd.DataFrame(rows)
    return pairs.groupby("pair_type")["cosine"].agg(["mean", "count"]).reset_index()


def main():
    items = pd.read_csv(ITEMS_FILE)
    encoders = {
        "bert_base_mean": lambda: bert_vectors(items["item"]),
        "mpnet_full": lambda: sentence_vectors(items["item"], "mpnet"),
        "surveybot_full": lambda: sentence_vectors(items["item"], "surveybot"),
    }
    tables = []
    for name, make_vectors in encoders.items():
        table = mean_similarity_by_pair_type(make_vectors(), items)
        table.insert(0, "encoder", name)
        tables.append(table)
    result = pd.concat(tables).rename(columns={"mean": "mean_cosine", "count": "n_pairs"})
    OUT_FILE.parent.mkdir(exist_ok=True)
    result.round(4).to_csv(OUT_FILE, index=False)
    print(result.round(3).to_string(index=False))
    print(f"Saved {OUT_FILE.relative_to(REPO_DIR)}")


if __name__ == "__main__":
    main()

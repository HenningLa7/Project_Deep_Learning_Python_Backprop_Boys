"""Aggregate description of the data set for the project notebook (no training, no participant-level output).

The data are covered by a user agreement and cannot be shared, so the notebook reads these summaries instead of
the data. Every number is a mean, SD, percentile or correlation over many participants.

Writes three small tables to analysis/results/:
    data_targets.csv     mean and SD of every rating per trait, source (observer, self) and split
    data_answers.csv     answer length in words per question (mean and percentiles)
    data_agreement.csv   correlation between observer rating and self-report per trait (all 646 participants)

Run (seconds):
    python analysis/describe_data.py
"""
from pathlib import Path

import numpy as np
import pandas as pd


REPO_DIR = Path(__file__).resolve().parent.parent
DATA_FILE = REPO_DIR / "data" / "AVI_Personality_transcripts.csv"
RESULTS_DIR = Path(__file__).resolve().parent / "results"

QUESTIONS = {"H": "q3", "X": "q4", "A": "q5", "C": "q6"}
SPLITS = ["training", "validation", "testing"]
SOURCES = {"observer": "p_{trait}_observer", "self": "{trait}_self"}


def describe_targets(data):
    """Mean and SD of the observer ratings and self-reports, per trait and split."""
    rows = []
    for trait in QUESTIONS:
        for source, pattern in SOURCES.items():
            column = pattern.format(trait=trait)
            for split in SPLITS:
                values = data.loc[data["split"] == split, column]
                rows.append({"trait": trait, "source": source, "split": split, "n": int(values.count()),
                             "mean": values.mean(), "sd": values.std()})
    return pd.DataFrame(rows)


def describe_answers(data):
    """Answer length in words for the four personality questions."""
    rows = []
    for trait, question in QUESTIONS.items():
        words = data[f"{question}_words"]
        rows.append({"trait": trait, "question": question, "mean_words": words.mean(),
                     "p10_words": words.quantile(0.1), "median_words": words.median(),
                     "p90_words": words.quantile(0.9)})
    return pd.DataFrame(rows)


def describe_agreement(data):
    """How strongly observer ratings and self-reports of the same trait agree (Pearson r)."""
    rows = []
    for trait in QUESTIONS:
        observer = data[SOURCES["observer"].format(trait=trait)]
        self_report = data[SOURCES["self"].format(trait=trait)]
        rows.append({"trait": trait, "n": int(len(data)), "r_observer_self": np.corrcoef(observer, self_report)[0, 1]})
    return pd.DataFrame(rows)


def main():
    data = pd.read_csv(DATA_FILE, encoding="utf-8-sig")
    RESULTS_DIR.mkdir(exist_ok=True)
    tables = {
        "data_targets.csv": describe_targets(data),
        "data_answers.csv": describe_answers(data),
        "data_agreement.csv": describe_agreement(data),
    }
    for file_name, table in tables.items():
        table.round(4).to_csv(RESULTS_DIR / file_name, index=False)
        print(f"Saved analysis/results/{file_name}")


if __name__ == "__main__":
    main()

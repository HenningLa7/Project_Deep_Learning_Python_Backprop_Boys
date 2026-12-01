"""Step 3: merge the labels and the Whisper transcripts into one CSV (one row per participant).

Usage (from the repository root):
    python scripts/build_dataset.py [work_dir] [out_csv]

Defaults: work_dir = data/raw, out_csv = data/AVI_Personality_transcripts.csv
(UTF-8 with BOM, so Excel shows it correctly). Columns:
    id, split, all original label/demographic columns (unchanged, see CODEBOOK.md),
    then per question qN (q1-q2 generic, q3-q6 personality):
        qN_text      transcript (Whisper, English)
        qN_seconds   speech duration
        qN_words     word count
        qN_flag      ASR quality warning ('' = fine), see quality_flag()
    n_videos, all_text (q1..q6 joined), personality_text (q3..q6 joined)

Prints only counts, never transcript text.
"""
import argparse
import json
from pathlib import Path

import pandas as pd

from config import FINAL_CSV, WORK_DIR

QUESTIONS = ["q1", "q2", "q3", "q4", "q5", "q6"]


def quality_flag(rec):
    """Standard Whisper failure signals, joined with ';' ('' = no problem found).

    empty             no text recognised
    retried_large_v3  turbo looped; re-transcribed with large-v3 (see retry_loops.py)
    loop              still a repetition loop after the retry: treat the text as unreliable
    repetition        a segment with compression_ratio > 2.4 (Whisper repeating itself)
    no_speech         mean no_speech_prob > 0.6 (mostly silence or noise)
    low_conf          mean avg_logprob < -1.0 (uncertain recognition)
    very_short        fewer than 15 words
    """
    segments, words = rec["segments"], len(rec["text"].split())
    if words == 0:
        return "empty"
    flags = []
    if rec.get("retry", {}).get("fixed"):
        flags.append("retried_large_v3")
    elif rec.get("retry"):
        flags.append("loop")
    if any(s["compression_ratio"] > 2.4 for s in segments):
        flags.append("repetition")
    if sum(s["no_speech_prob"] for s in segments) / len(segments) > 0.6:
        flags.append("no_speech")
    if sum(s["avg_logprob"] for s in segments) / len(segments) < -1.0:
        flags.append("low_conf")
    if words < 15:
        flags.append("very_short")
    return ";".join(flags)


def load_labels(meta):
    labels = pd.concat(
        [pd.read_csv(meta / f"{s}.csv", dtype={"id": str}).assign(split=s.lower())
         for s in ("Training", "Validation", "Testing")], ignore_index=True)
    return labels[["id", "split"] + [c for c in labels.columns if c not in ("id", "split")]]


def load_transcripts(work):
    rows = {}
    for p in sorted((work / "transcripts").rglob("*.json")):
        if p.name.endswith(".turbo.json"):  # backup of a looped transcript
            continue
        rec = json.loads(p.read_text())
        q, row = rec["question"], rows.setdefault(rec["participant"], {})
        row[f"{q}_text"] = " ".join(rec["text"].split())  # collapse whitespace and newlines
        row[f"{q}_seconds"] = round(rec["duration"], 1)
        row[f"{q}_words"] = len(rec["text"].split())
        row[f"{q}_flag"] = quality_flag(rec)
    table = pd.DataFrame.from_dict(rows, orient="index").rename_axis("id").reset_index()
    cols = ["id"] + [f"{q}_{k}" for q in QUESTIONS for k in ("text", "seconds", "words", "flag")]
    return table.reindex(columns=cols)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("work", nargs="?", default=WORK_DIR, type=Path, help="work folder (default: data/raw)")
    ap.add_argument("out", nargs="?", default=FINAL_CSV, type=Path, help="output CSV")
    args = ap.parse_args()
    work = args.work.expanduser().resolve()

    labels = load_labels(work / "meta")
    transcripts = load_transcripts(work)
    df = labels.merge(transcripts, on="id", how="left", validate="one_to_one")

    texts = df[[f"{q}_text" for q in QUESTIONS]]
    df["n_videos"] = texts.notna().sum(axis=1)
    df["all_text"] = texts.apply(lambda r: " ".join(r.dropna()), axis=1)
    df["personality_text"] = df[[f"q{i}_text" for i in (3, 4, 5, 6)]].apply(
        lambda r: " ".join(r.dropna()), axis=1)

    df.to_csv(args.out, index=False, encoding="utf-8-sig")

    print(f"{args.out}\n{len(df)} participants x {df.shape[1]} columns")
    print("split:", df["split"].value_counts().to_dict())
    print("videos per participant:", df["n_videos"].value_counts().sort_index().to_dict())
    orphans = set(transcripts["id"]) - set(labels["id"])
    if orphans:
        print(f"WARNING: {len(orphans)} transcribed ids are not in the label CSVs")
    flags = pd.Series([f for q in QUESTIONS for f in df[f"{q}_flag"].dropna() if f])
    print("ASR flags:", flags.str.split(";").explode().value_counts().to_dict() if len(flags) else "none")


if __name__ == "__main__":
    main()

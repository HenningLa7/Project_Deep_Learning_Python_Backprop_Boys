"""Step 2: re-transcribe answers where Whisper turbo looped (hallucinated repetitions).

Finds transcripts with a 3-8 word phrase repeated >= 3 times in a row, downloads the video again and
re-runs the slower Whisper large-v3 with word timestamps and hallucination_silence_threshold. The new
transcript is kept only if the loop is gone; the old one is saved as <name>.turbo.json. Adds a "retry"
entry to the JSON. Transcripts marked "repeat_checked": true (checked by hand, genuine repetition)
are skipped.

Usage (from the repository root):
    python scripts/retry_loops.py [work_dir] [--dry-run]
"""
import argparse
import json
from pathlib import Path

from config import RETRY_MODEL, WORK_DIR
from transcribe_avi import clean_segments, fetch_audio, log, write_json


def max_repeat(text):
    """Longest run of the same 3-8 word phrase repeated back to back."""
    words, best = text.split(), 1
    for n in range(3, 9):
        for i in range(len(words) - 2 * n):
            k = 1
            while words[i + k * n:i + (k + 1) * n] == words[i:i + n]:
                k += 1
            best = max(best, k)
    return best


def looped_transcripts(work):
    looped = []
    for p in sorted((work / "transcripts").rglob("*.json")):
        if p.name.endswith(".turbo.json"):
            continue
        rec = json.loads(p.read_text())
        if not rec.get("repeat_checked") and max_repeat(rec["text"]) >= 3:
            looped.append(p)
    return looped


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("work", nargs="?", default=WORK_DIR, type=Path, help="work folder (default: data/raw)")
    ap.add_argument("--dry-run", action="store_true", help="only count looped transcripts")
    args = ap.parse_args()
    work = args.work.expanduser().resolve()

    bad = looped_transcripts(work)
    log(work, f"retry: {len(bad)} looped transcripts")
    if args.dry_run or not bad:
        return

    import mlx_whisper

    for path in bad:
        rec = json.loads(path.read_text())
        flac = fetch_audio(work, rec["file"])
        result = mlx_whisper.transcribe(str(flac), path_or_hf_repo=RETRY_MODEL, language="en",
                                        condition_on_previous_text=False, word_timestamps=True,
                                        hallucination_silence_threshold=2.0, verbose=None)
        flac.unlink(missing_ok=True)

        text = result["text"].strip()
        old_rep, new_rep = max_repeat(rec["text"]), max_repeat(text)
        fixed = new_rep < 3
        if fixed:
            write_json(path.with_suffix(".turbo.json"), rec)  # keep the old version
            segments = clean_segments(result["segments"])
            rec.update(text=text, segments=segments, model=RETRY_MODEL,
                       duration=segments[-1]["end"] if segments else rec["duration"])
        rec["retry"] = {"model": RETRY_MODEL, "fixed": fixed,
                        "old_max_repeat": old_rep, "new_max_repeat": new_rep}
        write_json(path, rec)
        status = "FIXED" if fixed else "still looping"
        log(work, f"retry {path.name}: repeat {old_rep} -> {new_rep} {status}, {len(text.split())} words")


if __name__ == "__main__":
    main()

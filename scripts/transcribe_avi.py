"""Step 1: stream AVI-Personality videos from Hugging Face -> audio -> Whisper transcripts.

Never keeps more than a few videos on disk: each mp4 is downloaded, converted to 16 kHz mono FLAC,
the mp4 is deleted, the audio is transcribed with mlx-whisper on the Apple GPU, and the FLAC is
deleted as well (unless --keep-audio). Resumable: videos that already have a transcript are skipped,
and network drops are waited out instead of skipped.

Usage (run from the repository root, after `hf auth login` with the approved account):
    python scripts/transcribe_avi.py [work_dir] [--limit N] [--keep-audio]

Output in work_dir (default data/raw/):
    meta/                                 label CSVs, codebook, README from Hugging Face
    transcripts/<split>/<id>_qN_*.json    {file, split, participant, question, duration, text, segments}
    transcripts.csv                       one row per video (rebuilt at the end)
    log.txt
"""
import argparse
import json
import queue
import shutil
import subprocess
import threading
import time
from pathlib import Path

from config import HF_REPO, WHISPER_MODEL, WORK_DIR

FFMPEG = shutil.which("ffmpeg") or "/usr/local/bin/ffmpeg"
SEGMENT_KEYS = ("start", "end", "text", "avg_logprob", "no_speech_prob", "compression_ratio")


def order_key(path):
    """Personality questions (q3-q6) first, then generic q1-q2; within that Training, Validation, Testing."""
    question = 0 if "_personality" in path else 1
    split = {"Training": 0, "Validation": 1, "Testing": 2}.get(path.split("/")[0], 3)
    return (question, split, path)


def log(work, msg):
    line = f"{time.strftime('%H:%M:%S')} {msg}"
    print(line, flush=True)
    with open(work / "log.txt", "a") as f:
        f.write(line + "\n")


def fetch_audio(work, video):
    """Download one mp4, convert it to FLAC, delete the mp4. Returns the FLAC path."""
    from huggingface_hub import hf_hub_download

    flac = work / "audio" / Path(video).with_suffix(".flac")
    if flac.exists() and flac.stat().st_size > 0:
        return flac
    flac.parent.mkdir(parents=True, exist_ok=True)
    mp4 = Path(hf_hub_download(HF_REPO, video, repo_type="dataset", local_dir=work / "_tmp_video"))
    part = flac.with_suffix(".part.flac")
    subprocess.run([FFMPEG, "-nostdin", "-loglevel", "error", "-y", "-i", str(mp4),
                    "-vn", "-ac", "1", "-ar", "16000", "-c:a", "flac", str(part)], check=True)
    part.rename(flac)
    mp4.unlink(missing_ok=True)
    return flac


def clean_segments(segments):
    """Keep only the segment fields we need, floats rounded to 3 decimals."""
    return [{k: round(s[k], 3) if isinstance(s[k], float) else s[k] for k in SEGMENT_KEYS}
            for s in segments]


def write_json(path, record):
    """Write via a temporary file, so a crash leaves either a complete JSON or none."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(record, ensure_ascii=False, indent=1))
    tmp.rename(path)


def transcript_path(work, video):
    return work / "transcripts" / Path(video).with_suffix(".json")


def is_done(work, video):
    """A video is finished when its transcript JSON exists and can be read."""
    try:
        return bool(json.loads(transcript_path(work, video).read_text())["file"])
    except (OSError, ValueError, KeyError):
        return False


def build_video_csv(work):
    import pandas as pd

    rows = []
    for p in sorted((work / "transcripts").rglob("*.json")):
        if p.name.endswith(".turbo.json"):  # backup of a looped transcript (see retry_loops.py)
            continue
        d = json.loads(p.read_text())
        rows.append({k: d[k] for k in ("file", "split", "participant", "question", "duration", "text")})
    pd.DataFrame(rows).to_csv(work / "transcripts.csv", index=False)
    return len(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("work", nargs="?", default=WORK_DIR, type=Path, help="work folder (default: data/raw)")
    ap.add_argument("--limit", type=int, default=0, help="only the first N videos (test run)")
    ap.add_argument("--prefetch", type=int, default=6, help="videos converted ahead of Whisper")
    ap.add_argument("--keep-audio", action="store_true", help="keep the FLAC files")
    args = ap.parse_args()
    work = args.work.expanduser().resolve()
    (work / "meta").mkdir(parents=True, exist_ok=True)

    import mlx_whisper  # imported late so --help works without it
    from huggingface_hub import HfApi, hf_hub_download

    # Label CSVs and documentation (everything that is not a video) go to meta/.
    files = [s.rfilename for s in HfApi().dataset_info(HF_REPO).siblings]
    for f in files:
        if not f.endswith(".mp4") and not f.startswith(".") and not (work / "meta" / f).exists():
            hf_hub_download(HF_REPO, f, repo_type="dataset", local_dir=work / "meta")

    videos = sorted((f for f in files if f.endswith(".mp4")), key=order_key)
    todo = [v for v in videos if not is_done(work, v)]
    log(work, f"{len(videos)} videos, {len(videos) - len(todo)} done, {len(todo)} to do")
    if args.limit:
        todo = todo[:args.limit]

    # A background thread downloads and converts videos while Whisper transcribes.
    ready = queue.Queue(maxsize=args.prefetch)

    def producer():
        for v in todo:
            attempt = 0
            while True:
                try:
                    ready.put((v, fetch_audio(work, v)))
                    break
                except subprocess.CalledProcessError as e:  # broken video: skip after 3 tries
                    attempt += 1
                    log(work, f"ffmpeg error {v} (try {attempt}): {e}")
                    if attempt >= 3:
                        break
                except Exception as e:  # usually no network: wait and try again
                    attempt += 1
                    log(work, f"download error {v} (try {attempt}, retrying): {type(e).__name__}: {str(e)[:120]}")
                    time.sleep(min(60, 10 * attempt))
        ready.put(None)

    threading.Thread(target=producer, daemon=True).start()

    start, n_done, audio_seconds = time.time(), 0, 0.0
    while (item := ready.get()) is not None:
        video, flac = item
        result = mlx_whisper.transcribe(str(flac), path_or_hf_repo=WHISPER_MODEL, language="en",
                                        condition_on_previous_text=False, verbose=None)
        segments = clean_segments(result["segments"])
        duration = segments[-1]["end"] if segments else 0.0
        stem = Path(video).stem  # <participant>_qN_<type>
        write_json(transcript_path(work, video), {
            "file": video, "split": video.split("/")[0], "participant": stem.split("_")[0],
            "question": stem.split("_")[1], "duration": duration, "text": result["text"].strip(),
            "model": WHISPER_MODEL, "segments": segments})
        if not args.keep_audio:
            flac.unlink(missing_ok=True)  # audio can be downloaded again from Hugging Face

        n_done += 1
        audio_seconds += duration
        elapsed = time.time() - start
        eta_min = elapsed / n_done * (len(todo) - n_done) / 60
        log(work, f"[{n_done}/{len(todo)}] {video} {duration:.0f}s audio | "
                  f"{audio_seconds / elapsed:.1f}x realtime | ETA {eta_min:.0f} min")

    log(work, f"done: {build_video_csv(work)} transcripts in transcripts.csv")


if __name__ == "__main__":
    main()

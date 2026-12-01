"""Live progress bar for transcribe_avi.py. Only counts files; safe to stop with Ctrl+C at any time.

Usage (in a second terminal, from the repository root):
    python scripts/progress.py [work_dir]
"""
import sys
import time
from pathlib import Path

from config import N_VIDEOS, WORK_DIR

BAR_WIDTH = 30


def count_done(transcripts):
    return sum(1 for p in transcripts.rglob("*.json") if not p.name.endswith(".turbo.json"))


def show(done, start_done, start_time):
    share = done / N_VIDEOS
    bar = "#" * int(share * BAR_WIDTH)
    per_second = (done - start_done) / max(time.time() - start_time, 1e-9)
    if done >= N_VIDEOS:
        eta = "done"
    elif per_second > 0:
        eta = f"{(N_VIDEOS - done) / per_second / 60:.0f} min"
    else:
        eta = "?"
    print(f"\r[{bar:<{BAR_WIDTH}}] {done}/{N_VIDEOS} videos ({share:.0%}) | ETA {eta}   ", end="", flush=True)


def main():
    work = Path(sys.argv[1]).expanduser() if len(sys.argv) > 1 else WORK_DIR
    transcripts = work / "transcripts"
    start_done, start_time = count_done(transcripts), time.time()
    done = start_done
    show(done, start_done, start_time)
    while done < N_VIDEOS:
        time.sleep(5)
        done = count_done(transcripts)
        show(done, start_done, start_time)
    print()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print()

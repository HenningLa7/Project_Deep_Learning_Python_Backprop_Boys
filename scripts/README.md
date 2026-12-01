# Transcription pipeline

The AVI-Personality dataset contains interview videos and labels, but no transcripts. These scripts make the
transcripts locally with OpenAI Whisper and merge them with the labels into one CSV:
`data/AVI_Personality_transcripts.csv` (one row per participant, 646 rows).

**You only need this to re-create the data.** The finished CSV already exists; ask the group for it and put it
in `data/` (see `AGENTS.md`).

## Steps

| Step | Script | What it does |
|---|---|---|
| 1 | `transcribe_avi.py` | Downloads each video from Hugging Face, extracts 16 kHz mono audio with ffmpeg, transcribes it with Whisper `large-v3-turbo` (mlx-whisper, Apple GPU), saves one JSON per answer and deletes video and audio again. Resumable: finished answers are skipped. |
| 2 | `retry_loops.py` | Finds answers where turbo hallucinated a repetition loop and re-transcribes them with Whisper `large-v3`. Keeps the old version as `*.turbo.json`. |
| 3 | `build_dataset.py` | Merges labels and transcripts into the final CSV and adds quality flags per answer (`qN_flag`). Prints counts only. |
| – | `progress.py` | Progress bar with ETA for step 1. Run it in a second terminal; it only counts files. |
| – | `run_all.sh` | Runs steps 1–3 and copies `CODEBOOK.md` to `data/`. Keeps the Mac awake (`caffeinate`). |

Paths and model names are in `config.py`. All scripts default to `data/raw/` as the work folder and take a
different folder as first argument.

## Run it

Requirements: a Mac with Apple Silicon, ffmpeg (`brew install ffmpeg`), approved access to the Hugging Face
dataset [APAL-SEU/AVI-Personality](https://huggingface.co/datasets/APAL-SEU/AVI-Personality), and a few GB
of free disk space for the Whisper models (videos and audio are deleted as soon as they are transcribed).

```bash
python3 -m venv ~/.whisper-venv
~/.whisper-venv/bin/python -m pip install -r scripts/requirements-transcription.txt
~/.whisper-venv/bin/hf auth login                         # the account with dataset access

PYTHON=~/.whisper-venv/bin/python scripts/run_all.sh      # run from the repository root
~/.whisper-venv/bin/python scripts/progress.py            # second terminal: progress bar
```

Test run with a few videos first: `~/.whisper-venv/bin/python scripts/transcribe_avi.py --limit 5`.
If the run stops (sleep, network loss, Ctrl+C), start it again; it continues where it stopped.

## Facts about the result

- 3,876 answers (646 participants × 6 questions), about 80 hours of audio. A full run took about 12 hours on
  an Apple Silicon laptop (Nov 20–21, 2026).
- Automatic speech recognition, no manual correction, English, `condition_on_previous_text=False`. Whisper
  tends to drop fillers ("um", "uh").
- 26 answers were re-transcribed with `large-v3` (flag `retried_large_v3`). 3 more repetitions were checked
  by hand and are genuine speech (`"repeat_checked": true` in their JSON).

## Data protection

All outputs go to `data/`, which is git-ignored. `data/` must not be in a cloud-synced folder, and transcripts
must never be committed, uploaded or shown in notebook outputs. See `AGENTS.md`.

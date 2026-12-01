"""Shared settings for the transcription scripts.

All paths are relative to the repository, so the scripts work on every clone.
`data/` is git-ignored (see AGENTS.md); on a cloud-synced machine it is a symlink to a local folder.
"""
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"         # final CSV + codebook live here
WORK_DIR = DATA_DIR / "raw"           # label CSVs, transcript JSONs, temporary audio, log
FINAL_CSV = DATA_DIR / "AVI_Personality_transcripts.csv"

HF_REPO = "APAL-SEU/AVI-Personality"  # Hugging Face dataset (access must be granted first)
N_VIDEOS = 3876                       # number of videos in the dataset

WHISPER_MODEL = "mlx-community/whisper-large-v3-turbo"  # main transcription model (fast)
RETRY_MODEL = "mlx-community/whisper-large-v3-mlx"      # slower model for answers where turbo looped

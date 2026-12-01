#!/bin/bash
# Run (or resume) the whole transcription pipeline from the repository root:
#   transcribe -> fix looped transcripts -> final CSV in data/.
# Usage: scripts/run_all.sh            (uses `python3`)
#        PYTHON=/path/to/venv/bin/python scripts/run_all.sh
# Outputs go to data/ (git-ignored). Make sure data/ is not in a cloud-synced folder (see CLAUDE.md).
set -e
SCRIPTS="$(cd "$(dirname "$0")" && pwd)"
REPO="$(dirname "$SCRIPTS")"
PY="${PYTHON:-python3}"

# caffeinate keeps the Mac awake while the long transcription runs.
caffeinate -dims "$PY" -W ignore "$SCRIPTS/transcribe_avi.py"
"$PY" "$SCRIPTS/retry_loops.py"
"$PY" "$SCRIPTS/build_dataset.py"
cp "$REPO/data/raw/meta/CODEBOOK.md" "$REPO/data/"
echo "Done: $REPO/data/AVI_Personality_transcripts.csv"

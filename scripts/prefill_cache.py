"""Pre-fill the KerasHub/kagglehub cache for the BERT preset (native Windows workaround).

What it does: downloads the files of `bert_base_en_uncased` one by one, using forward-slash paths.

Why: keras-hub 0.33 builds the tokenizer asset path with os.path.join, which gives a backslash path
("assets\\tokenizer\\vocabulary.txt") on Windows. kagglehub sends that path to Kaggle unchanged, Kaggle answers
404, and `from_preset` fails with FileNotFoundError. Downloading with forward slashes also writes the per-file
".complete" markers, so `from_preset` later finds everything in the local cache and never calls Kaggle.

When to run: once per machine on native Windows, before `replication/replication_script.py` (the weights are
~420 MB). Not needed on macOS, Linux or WSL2. No Kaggle login is needed.

Usage (from the repository root, with the virtual environment active):
    python scripts/prefill_cache.py
"""

import kagglehub

HANDLE = "keras/bert/keras/bert_base_en_uncased/3"
FILES = [
    "config.json",
    "tokenizer.json",
    "assets/tokenizer/vocabulary.txt",
    "model.weights.h5",
    "metadata.json",
]

for name in FILES:
    try:
        print(name, "->", kagglehub.model_download(HANDLE, name))
    except Exception as error:  # report and continue, so every file's status is visible
        print(name, "FAILED:", type(error).__name__, str(error)[:200])

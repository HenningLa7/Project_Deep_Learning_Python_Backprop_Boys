# Project Deep Learning in Python - Group Backprop Boys
This is the git repository of the project group "Backprop Boys" in the Deep Learning in Python Course of the Behavioural Data Science Master at the University of Amsterdam.

**Can language models judge personality like experts?** We predict four HEXACO personality traits
(Honesty-Humility, Extraversion, Agreeableness, Conscientiousness) from the transcripts of 646 asynchronous job
interviews (AVI-Personality; Zhang et al., 2026). We replicate the paper's Personality BERT in Keras, show that a
frozen encoder with a ridge regression head per trait does as well as fine-tuning, and compare three frozen
encoders: BERT-base, all-mpnet-base-v2 and SurveyBot3000. Every model also predicts the applicants' self-reports.

## Start here

`project_notebook.ipynb` is the project report (methods, results, discussion). It runs with "Run All" on Kaggle,
Colab or a laptop in about two minutes: upload the notebook on its own, and its first cell clones this repository.
On Kaggle, internet access must be on (notebook settings).

The data are not in this repository (see below). The notebook therefore re-runs a step only when the data are
present, and otherwise reads the aggregate results that each step saved here.

## Repository layout

| Folder | Content |
|---|---|
| `replication/` | Keras replication of Personality BERT: training script, log of every training run (`training_documentation.md`), aggregate results and learning curves |
| `frozen_encoders/` | Frozen encoders with one ridge regression head per trait: embedding scripts, `probe.py`, test scores with bootstrap confidence intervals (`test_ci.py`). Also our tryout with the Lunaria API (not part of the report) |
| `analysis/` | Aggregate data description, comparison of the encoders on public questionnaire items, error analysis of the final models |
| `figures/` | Figures for the poster, drawn from the aggregate results by `figure_script.py` |
| `poster/` | Final poster, the script that builds it, and its reference list |
| `scripts/` | Transcription pipeline (Whisper), only needed to re-create the data |

## Data

AVI-Personality (https://github.com/APAL-SEU/AVI6) is available for research under a user agreement that does not
allow passing the data on. The repository therefore holds no transcripts, ratings, embeddings or model weights,
only code and aggregate results. With access, place our transcript file `AVI_Personality_transcripts.csv` (made with
`scripts/`) in a folder `data/` in the repository root; `data/` is git-ignored.

## Re-running the experiments

Python 3.12 or 3.13 with `pip install "tensorflow>=2.21,<2.22" keras-hub pandas matplotlib tqdm safetensors`
(SurveyBot3000 also needs a Hugging Face login with access to the model). With the data in `data/`, "Run All" in the
notebook re-runs the frozen-encoder pipeline; setting `RUN_TRAINING = True` also re-runs the fine-tuning
(2.5 to 5 hours per seed on a laptop CPU). Section 2.6 of the notebook lists every command.

# Group members:
- Danielius Rimas
- Robin Lux
- Henning Lang

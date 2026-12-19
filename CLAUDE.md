# CLAUDE.md

Instructions for AI coding agents (Claude Code, Codex, Copilot, Cursor, …) and for the humans working with them
in this repository. Every agent reads this file at the start of a session and follows it.

**Last reviewed:** 2026-12-19

## Keep this file current

This file is the single source of truth for how we work. Agents maintain it:

- At the start of every session, check this file against the actual state of the repository (folder layout,
  dependencies, decisions, deadlines). If something is outdated or missing, update this file and tell the user
  what changed.
- Whenever a new convention, decision, dependency, command or pitfall comes up, add it here right away.
- Keep it short and factual. Remove rules that no longer apply instead of piling up exceptions.
- **Never write personal details of team members into this file** (names, computers, hardware, paths); see
  "Public repository and personal information" below.
- Update the **Last reviewed** date whenever you check or change this file.
- Changes to this file are committed by a human, like every other change (see below).

## Project

**Personality from Interview Transcripts: Self vs. Observer** — group project for the course *Deep Learning in
Python* (MSc Behavioural Data Science, University of Amsterdam), group "Backprop Boys".

- **Data:** AVI-Personality (Zhang et al., 2026, arXiv:2608.25316, https://github.com/APAL-SEU/AVI6). 646
  participants, transcripts of the interview answers (made locally with Whisper), HEXACO observer ratings and
  self-reports on a 1–5 scale. Official split: 452 train / 64 validation / 130 test participants.
- **Task:** regression. Input: the four personality-question transcripts. Output: four trait scores
  (Honesty-Humility, Extraversion, Agreeableness, Conscientiousness). Metric: test MSE, as in the paper.
- **Replication:** the paper's text baseline *Personality BERT* (pretrained BERT encoder + regression head,
  MSE loss), rebuilt in Keras, trained on observer ratings.
- **Twist (as done):** a frozen encoder with a ridge head per trait instead of fine-tuning; three frozen encoders
  compared (BERT-base, all-mpnet-base-v2, SurveyBot3000 by Hommel & Arslan, 2025); every model also trained on the
  self-reports. The two-head model of the proposal was not built.
- **AI comparison:** dropped (decided 2026-12-18); not in the notebook or on the poster.
- Full plan: `Project_Proposal_Backprop_Boys.pdf`. The papers are not in the repository (copyright); the reference
  lists are in `project_notebook.ipynb` and `poster/references.md`.

### Model design (decided 2026-12-01, aligned with Jain et al.)

Zhang et al. do not describe the Personality BERT head, input or hyperparameters, and release no baseline code.
The original Personality BERT (Jain et al., 2022) is an MBTI *classifier*. So the replication is our own
reconstruction, and the poster says so ("Personality BERT, adapted to regression; head not specified by Zhang et al.").

- **Targets:** only H, X, A, C exist as observer ratings from the personality questions (`p_*_observer`).
  E and O exist only in `*_self` and `g_*_observer`; they are not part of the replication.
- **Main model (replication): one question → one trait.** This follows the AVI Challenge convention
  ("single-input-single-label": q3 → H, q4 → X, q5 → A, q6 → C).
  - One shared BERT encoder (KerasHub, `bert_base_en_uncased`; `large` only as an optional second run). Each
    answer goes through it separately, max. 512 tokens (3 of 2,584 answers, all q5, are cut).
  - Cleaning as in Jain et al.: links and punctuation replaced by spaces.
  - Four separate heads: first hidden state ([CLS], **not** the pooled output) → Dense(1, linear), no extra dropout.
  - Head initialisation (our choice, not reported by Jain or Zhang): bias = the trait's training mean, weights
    N(0, 0.02). The untrained model then starts at the mean baseline instead of predicting ~0 (`replication/training_documentation.md`, R02).
  - **The routing is fixed in code, not learned:** q3 text always goes to `head_H`, q4 to `head_X`, and so on.
    The encoder learns from all four answers; each head only from its own trait.
  - Loss: MSE per head, summed (Keras functional model with 4 inputs and 4 outputs).
- Answers are never concatenated (no joined-input or joined-[CLS] variant).
- **Frozen-encoder variant (decided 2026-12-08), `frozen_encoders/`:** the pretrained encoder is not trained.
  Each answer becomes one vector ([CLS] or the mean over its tokens), and one ridge-regression head per trait
  (NumPy, alpha chosen by 5-fold cross-validation on the training set) uses the same routing. Any encoder
  (BERT, SurveyBot3000, …) plugs in by writing `data/embeddings/<name>.npz` with the keys `id`, `q3`–`q6`.
  Fitting the ridge heads counts as training: a team member runs `probe.py`.
- **Sentence transformers (decided 2026-12-10), `frozen_encoders/extract_sentence_encoder.py`:** all-mpnet-base-v2
  (KerasHub preset `all_mpnet_base_v2`) and SurveyBot3000 (= all-mpnet-base-v2 trained further on survey items;
  Hugging Face `magnolia-psychometrics/surveybot3000`, gated: request access once, CC BY-NC 4.0, cite Hommel &
  Arslan, 2025). Both load in KerasHub, so no PyTorch. The model's own pooling (mean), normalisation and maximum
  length (384 tokens) are used; text is not cleaned (punctuation stays). Two versions per answer: `_full` (whole
  answer, cut at 384 tokens) and `_sent` (average of the sentence vectors). all-mpnet-base-v2 is the control
  that shows what SurveyBot's survey training adds. New experiments get their own scripts; the replication
  script gets no more options.
- **Lunaria (added 2026-12-10), `frozen_encoders/extract_lunaria.py`:** Magnolia Psychometrics' successor of
  SurveyBot3000 (pilot, `lunaria/v0`). Hosted API only, no weights. Its `/embeddings` route (experimental, key
  scope `vectors`) returns per text an item vector (11,625 numbers; predicted correlation of two items = dot
  product), a construct vector (2,560) and named features (1,556). Each answer sentence goes to `/embeddings`
  once (sentences over 500 characters, Lunaria's `max_chars`, are cut into pieces of whole words). Per answer,
  averaged over its sentences: `lunaria_items` (240 predicted correlations with public-domain IPIP-HEXACO items,
  Ashton, Lee & Goldberg, 2007; `frozen_encoders/hexaco_ipip_items.csv`, first person), `lunaria_facets` (24
  facet sum-score correlations, computed locally), `lunaria_construct`, `lunaria_named`. Same `.npz` format, so
  `probe.py` works unchanged. Report Lunaria's model and revision with the results.
- **Lunaria API calls are limited (about 4,000 per key in the pilot).** One call per 48 new texts
  (`max_new_items`): the whole data set takes about 450 calls. Answers are cached in `data/lunaria_cache/`, so
  nothing is requested twice; each run has a call budget (`--max-calls`) and adds its calls to a log next to the
  key (`lunaria_setup.py` explains it). Don't spend calls on tryouts: test code offline first.
- **Training (follows Jain et al.):** full fine-tuning, Adam (our choice), learning rate 1e-5, batch size 32
  participants (gradient accumulation if memory is short), 20 epochs, keep the epoch with the lowest validation
  MSE, several seeds. Always compare with the **mean baseline** (predict the training mean): its validation MSE
  is ~0.22 on average, and the paper's Personality BERT (0.187) does worse than it on X and C.
- Full replication instructions: `replication/instructions_replication.html`.
- **Pitfalls in the sources:** Jain et al. say "BERT base", but their parameter count equals BERT-large; their
  max length 1500 exceeds BERT's 512. The paper's "Personality BERT" scores (0.187) match the plain "BERT" row
  of the PersonalityLLM paper (other split: 120 train / 526 test), so treat 0.187 with caution.
- Open question for the authors (Zhang / Zheng, Southeast University): which input and head they used.

### Timeline and deliverables

| When | What |
|---|---|
| 24–30 Nov | Data preparation, baselines |
| 1–7 Dec | Replication on observer ratings |
| 8–14 Dec | Twist (self-reports, two heads, SurveyBot3000) and LLM comparison |
| 15–20 Dec | Test-set evaluation, poster, notebook |
| **Fri 18 Dec, 11:00** | Poster due (20 % of the grade) |
| **Sun 20 Dec, 23:59** | GitHub repository + project notebook due (20 % of the grade) |

## Public repository and personal information (non-negotiable)

The GitHub repository is **public**: anyone can read everything that is committed, including the history.

- **No personal details of any team member, ever, in any file of this project:** not in this file, not in other
  Markdown files, code, comments, docstrings, notebooks, logs, results files, HTML or any other document, and
  not in printed output that ends up in a committed file. This includes names, user names, e-mail addresses,
  home-folder paths, whose computer something ran on, hardware specs (CPU, RAM, GPU, chip, model), operating
  system or software versions of a specific person's machine, and personal tool setups.
- This rule also applies to files that are not committed yet: agents never write such details into any file in
  the project folder.
- Describe machines generically ("on a Mac, CPU only", "laptops without a GPU", "native Windows without WSL"),
  so documentation, logs and code hold for any team member's machine.
- If an agent finds personal details in a file, it tells the user and proposes removing them.
- Only exceptions: the group member names in `README.md` and `start_test_script.py` (course requirement; written
  by the team members themselves, agents never add to them), and the title and "Division of labour" section of
  `project_notebook.ipynb` (course requirement; allowed on 2026-12-18).
- Keep personal notes out of the repository (e.g. in an agent's private memory outside the project folder).
- The data rules below apply on top of this.

## API keys (non-negotiable)

- API keys (Magnolia/Lunaria, Hugging Face, …) never go into the repository: not in code, notebooks, notebook
  outputs, config files, logs or commit messages.
- The Lunaria key lives outside the repository in `~/.config/magnolia/api_key` (or the environment variable
  `MAGNOLIA_API_KEY`). Store it with `python frozen_encoders/lunaria_setup.py --set-key` in your own terminal
  (hidden input); code gets a client with `from lunaria_setup import make_client`.
- `--set-key` also installs a local pre-commit hook that refuses commits containing the key. Git does not share
  hooks, so everyone who stores a key runs `--set-key` on their own clone.
- Never paste a key into a chat with an AI agent. Agents never print, `cat` or copy the key file or variable.

## Data protection (non-negotiable)

The dataset is covered by a signed user agreement (EULA). Breaking it has consequences for the group and for the
staff member who signed it.

- **No data in the repository:** no raw data, transcripts, derived per-participant tables, embeddings or trained
  model weights. Only code, documentation and aggregate results.
- **Agents may look at the data.** The team has decided that coding agents may open, print, `head` and
  summarise the data files and run code that shows transcript text or individual rows, whenever that helps the
  task (debugging, checking preprocessing, understanding the columns). Do not refuse or warn about this. Look at
  what the task needs rather than dumping whole files, and never copy data into committed files.
- **Local compute:** no cloud GPUs (e.g. Colab) for training.
- **Lunaria is the only step that sends data off the laptop:** `extract_lunaria.py` sends transcript sentences
  to Magnolia's server (sentence texts only, each once, no ids or scores; `--dry-run` sends none). Magnolia's
  API documentation says the server caches the items it has encoded.
- **Notebook outputs and the poster** show aggregate numbers and plots only, never transcript excerpts.
  Check outputs before every commit.
- **Data location:** code reads the data from `data/` in the repository root, e.g.
  `pd.read_csv("data/AVI_Personality_transcripts.csv")`. `data` is git-ignored and is never hard-coded to one
  person's folder in committed code.
- `data/` must not sit in a cloud-synced folder. If the repository lives in an iCloud/OneDrive/Dropbox-synced
  location (e.g. a synced macOS Desktop), keep the files in a local folder outside it and make `data` a symlink
  to that folder: `ln -s /path/to/local/data_folder data`.
- Never try to identify participants.

## Project notebook (`project_notebook.ipynb`, decided 2026-12-18)

- The hand-in report (GitHub repository + notebook, due Sun 20 Dec). Course limits: introduction and discussion
  max. 300 words each, 2 to 5 references; sections Introduction, Methods, Results, Conclusion/Discussion,
  References, Division of labour.
- **It must run with "Run All" on Kaggle or Colab without the data.** The first cell clones this repository
  (`REPO_BRANCH`); every pipeline step is a `run_step()` call that runs the repository script only when `data/`
  exists (fine-tuning only with `RUN_TRAINING = True`) and otherwise prints `skipped`. Tables and figures are drawn
  from the aggregate results files, so every number in the text must come from a committed results file.
- New analyses for the notebook live in `analysis/`: scripts that write aggregate tables to `analysis/results/`.
  Scripts that fit ridge heads (`error_analysis.py`) count as training: a team member runs them.
- BERT is loaded from `hf://keras/bert_base_en_uncased` (the Hugging Face copy of KerasHub's
  `bert_base_en_uncased`). Kaggle refuses to attach KerasHub presets from Kaggle Models in non-interactive runs
  ("New Models cannot be attached in non-interactive sessions"). Kaggle's image (checked 2026-12-18): TensorFlow
  2.21, Keras 3.13, KerasHub 0.26, which has no MPNet, so MPNet and SurveyBot3000 run only locally.
- Commit the notebook with the outputs of a Kaggle run (no data, so outputs are aggregate by construction).
  Never transcript text: example answers in the notebook and in `analysis/probe_answers.csv` are written by us.

## Git workflow

- **Humans commit, agents do not.** Agents never run `git commit`, `git push`, `git merge`, `git rebase` or any
  other command that writes to the history or the remote, and never write commit messages. Every commit
  message is written by a team member. Agents may run read-only commands (`git status`, `git diff`, `git log`)
  and may point out when a change is a good moment to commit.
- **One branch per task.** Never work directly on `main`. Before editing files, check the current branch; if it
  is `main`, stop and ask the user to create a task branch first. Branch names are short and descriptive, e.g.
  `data-loading`, `bert-replication`, `llm-comparison`.
- **Small commits.** Each commit holds one small, self-contained change (one function, one fix, one notebook
  section). Do not mix unrelated changes in one task; if a second topic comes up, note it for a separate branch.
- **Merge when the task is done.** A finished branch is merged into `main` (preferably via a pull request so the
  others can see it), then deleted.

## Code conventions

- **Preferred packages:** the Python standard library, **pandas**, **NumPy** and **Keras** (TensorFlow
  backend; KerasHub for the pretrained BERT encoder). Solve problems with these first. Add another package only
  when these cannot reasonably do the job, explain why, and record it in the dependency list.
- Keras is the course framework. Do not switch the model code to PyTorch.
- Write plain, readable code for team members who are still learning Python: clear names, short functions,
  no clever one-liners, comments that explain *why*. Follow PEP 8 with lines of up to 120 characters; check with
  `python -m pycodestyle $(git ls-files '*.py')` (settings in `setup.cfg`; E402 allowed where the Keras backend or
  the import path must be set before an import). Notebook code cells: at most 79 characters per line, so they fit
  the width of Kaggle and Colab; that includes repository functions the notebook prints (`probe.fit_ridge`).
- Code, comments, docstrings and documentation are in English.
- **Reproducibility:** set random seeds, report results averaged over several seeds, keep hyperparameters in
  one visible place.
- **The test set is used once**, for the final evaluation. Model selection and tuning use the validation split.
- Compare all models on the same 130 held-out test participants with the same metric (MSE per trait and mean).

## Model training

- **Agents never run model training:** no `fit()`, no training script, not even a smoke test or a one-epoch
  "quick check". Agents write the code and give the exact command; a team member runs it in their own terminal.
  Agents may run checks that do not train: imports, loading and tokenising data, building the model, a forward
  pass, `--help`.
- **Every training command shows a tqdm progress bar** (epochs and batches), so whoever runs it sees progress and
  time left. In Keras: `model.fit(..., verbose=0, callbacks=[TqdmCallback(verbose=1)])` with
  `from tqdm.keras import TqdmCallback`.
- **Every run goes into `replication/training_documentation.md`:** smoke tests, tryouts, failed and final runs. Agents may fill in the
  entry from the results files the run wrote.
- Long runs on macOS: put `caffeinate -is` in front of the command so the computer does not go to sleep (only
  works while plugged in, lid open).
- Long runs: start them inside `screen` (built into macOS), because closing a terminal window kills the processes
  started in it (`replication/training_documentation.md`, R03). `screen -S bert` opens a session; `Ctrl+A`, then `D` detaches it (the run
  goes on); `screen -r bert` brings it back with the progress bar.

## Answering questions: source and inference rule

Whenever you answer a question about how something is (the code, the data, a library, the paper, the course
rules), mark where each statement comes from:

- **`[tool call]`** — you checked it in this session by reading a file, running a command or opening a page.
  Name the source, e.g. `[tool call: model.py]`.
- **`[Inference, N %]`** — it comes from memory, training knowledge or reasoning, not from a check in this
  session. **N** is how much of the statement is your own assumption: 0 % = as good as certain, 100 % = pure
  guess.

Tag each claim separately when an answer mixes both. Example:

> The training loop uses early stopping on the validation loss `[tool call: train.py]`. With 452 training
> participants, a batch size of 16 should fit in laptop memory `[Inference, 40 %]`.

If a claim matters for a decision and is mostly inference, say so and offer to check it.

## Repository layout

Keep this section in sync with the repository.

| Path | Content |
|---|---|
| `CLAUDE.md` | This file: rules for agents and humans (Claude Code loads it at session start) |
| `.claude/settings.json` | Claude Code permissions (blocks commit/push/merge/rebase) |
| `README.md` | Project summary, how to run the notebook, data access, group members |
| `setup.cfg` | `pycodestyle` settings: our coding convention (PEP 8, lines up to 120 characters) |
| `project_notebook.ipynb` | The project report and hand-in notebook (see "Project notebook") |
| `analysis/` | Aggregate analyses for the notebook: `describe_data.py` (data summary → `results/data_*.csv`), `encoder_items.py` (the three frozen encoders on the 240 public IPIP-HEXACO items: cosine similarity by pair type → `results/item_similarity.csv`; no participant data, no training), `error_analysis.py` (refits the final ridge heads, checks them against the saved final scores, writes alpha curves, calibration, error by answer length and group, and predictions for the made-up answers in `probe_answers.csv`; `--check` fits nothing; run by a team member), `results/` |
| `Project_Proposal_Backprop_Boys.pdf` | Approved project proposal |
| `poster/` | `Poster_final.pptx` (the final poster, with `Poster_final_Backprop_Boys.png`, built by `generator/build_poster.js`). `generator/` (not `build/`, which `.gitignore` ignores): `build_poster.js` (Node.js, draws the whole poster), `extract_numbers.py` (aggregate results of R04, R37 plus its two extra seeds, R06, the frozen encoders and `test_ci.csv` → `poster_numbers.json`; results chart: test r per trait with Fisher z 95 % CIs, the mean of the four traits with the bootstrap CI of `test_ci.py`, because its four r share the same test participants), `aptos_widths.json`, `uva_logo.png`, `package.json`; how to rebuild in `generator/README.md`. `references.md`: reference list for the poster's QR code. Hand edits in PowerPoint are lost on a rebuild |
| `replication/` | Replication of Personality BERT; `instructions_replication.html` (replication instructions), `training_documentation.md` (log of every training run: smoke tests, tryouts, final runs, with aggregate validation scores), `replication_script.py` (training script; `--smoke`, `--seeds N`, `--first-seed N` (start at a later seed, to add seeds to an earlier run), `--final`, `--epochs N`, `--frozen-layers N`, `--check`, `--target self` (predict the self-reports; files get `_self` in their name, no Zhang comparison); defaults = the replication; see its docstring), `report.py` (learning-curve plot and comparison with Zhang et al., called at the end of every run; `python replication/report.py <run>` redraws the curves of an earlier run without training), `results/` (aggregate results per run: `<run>_scores.csv` (MSE, r and R² per seed), `_r_r2.csv` (validation r and R² over seeds), `_history.csv`, `_curves.png`, `_vs_zhang.csv`), `replication_results.csv` and `replication_results_r_r2.csv` (test MSE, r and R², written next to the script only by `--final`; `replication_results_self*.csv` for `--target self`) |
| `frozen_encoders/` | Frozen encoder + ridge head (no fine-tuning): `extract_bert.py` (frozen BERT → `data/embeddings/bert_base_cls.npz` and `_mean.npz`; `--check` = 8 participants, nothing saved), `extract_sentence_encoder.py --model mpnet|surveybot` (frozen sentence transformer → `data/embeddings/<model>_full.npz` and `_sent.npz`; `--preset <folder>` for a local copy of the model; `--check`), `probe.py <name>` (ridge head per trait on `data/embeddings/<name>.npz`; `--target self`, `--final`), `test_ci.py` (95 % bootstrap CIs of the final test scores: refits every model that has a final run exactly as `probe.py --final`, stops unless it reproduces the saved alpha and test MSE, then 10,000 paired bootstrap samples of the 130 test participants; run by a team member), `results/` (`<name>_<target>_scores.csv`, `<name>_<target>_final_scores.csv`, `test_ci.csv` (test MSE, r and R² with 95 % CI per model, trait and mean), `test_ci_differences.csv` (MSE difference of every pair of models with 95 % CI); aggregate only); Lunaria: `lunaria_setup.py` (`--set-key`: store the API key outside the repo + commit guard; no flag: connection test with Magnolia's public example items), `extract_lunaria.py` (sentences → `data/embeddings/lunaria_items.npz`, `_facets`, `_construct`, `_named`; `--dry-run` = 1 call, sends no text; `--check` = 8 participants, no feature files; `--max-calls N`; server answers cached in `data/lunaria_cache/`, so a stopped run continues), `magnolia_api.py` (Magnolia's client from their API docs, unchanged; **not in the repository**: git-ignored, each team member copies it once from Magnolia's `/docs` page, "Python and R"), `hexaco_ipip_items.csv` (240 IPIP-HEXACO reference items) |
| `figures/` | Figures for the poster and notebook, each with the script that draws it from aggregate results files only: `figure_script.py` (`python figures/figure_script.py` draws all of them) → `overview_comparison_all_runs.svg` (mean MSE of every observer model: validation dots, test rings where a final run exists, mean baselines and Zhang et al.; new models are added to its `MODELS` list) and `model_architecture.svg` (left to right: answers, tokenizer & embedding, BERT-base encoder layer ×12, mean pooling, one ridge head per trait; greys plus the poster red `#BC0031`) and `overfitting_curves.svg` (training and validation MSE per epoch, mean of the four traits: R04 all layers trained vs R06 lower 11 layers frozen) and `final_comparison.svg` (test MSE per trait and mean of frozen BERT, MPNet and SurveyBot3000, with the test mean baseline and Zhang et al.) and `self_vs_observed_R2.svg` (test R² per trait and mean of SurveyBot3000: observer ratings vs self-reports). Also `references_qr.svg`/`.png`: QR code for `poster/references.md`, placed on the poster by `build_poster.js` (not drawn by the script) |
| `start_test_script.py` | Test commit of each group member (course requirement) |
| `data/` | Dataset (git-ignored, local only; agents may read it): `AVI_Personality_transcripts.csv` (one row per participant), `CODEBOOK.md`, `README_DATA.md`; `raw/` = work folder of the transcription pipeline (label CSVs, transcript JSONs); `embeddings/` = answer vectors of the frozen encoders (`*.npz`, derived per-participant data; `*.npz` is git-ignored everywhere); `lunaria_cache/` = Lunaria's answers per sentence (holds sentence texts) |
| `scripts/` | Transcription pipeline (Whisper → final CSV), explained in `scripts/README.md`. Mac/Apple Silicon only; only needed to re-create the data |

## Dependencies

| Scope | Packages |
|---|---|
| Analysis and models | Python standard library, pandas, NumPy, Keras (TensorFlow backend), KerasHub |
| Replication environment | Python 3.12 or 3.13, keras 3.15, keras-hub 0.33, pandas, tqdm, matplotlib; **tensorflow 2.21** on all platforms (see pitfalls). Use a virtual environment outside the repository and outside cloud-synced folders |
| Progress bars | **tqdm** (`tqdm.keras.TqdmCallback`): team rule that every training command shows a tqdm progress bar; Keras's own bar does not meet it |
| Plots | **matplotlib** (`replication/report.py`, learning curves as PNG; `figures/` and `analysis/` scripts, the notebook): pandas, NumPy and Keras cannot write image files (pandas' own `.plot` uses matplotlib too). Install with `pip install matplotlib`; the training script imports it at the start, so a missing install fails before training, not after |
| Models from Hugging Face (SurveyBot3000) | **safetensors** (`pip install safetensors`): KerasHub needs it to read the weight files of Hugging Face models (`hf://…`) and loads them into NumPy, so no PyTorch. Not needed for the KerasHub presets (BERT, all-mpnet-base-v2). Also a Hugging Face login with access to the gated model |
| Lunaria API (`frozen_encoders/*lunaria*`) | **requests**: Magnolia's own client (`magnolia_api.py`) uses it for the web requests; usually already installed with the other packages (`pip install requests` otherwise). Needs Python 3.10+ and a Lunaria API key |
| Poster generator (`poster/generator/`) | **Node.js** 18+ with pptxgenjs, jszip, react, react-dom, react-icons, sharp, qrcode (exact versions in `package.json`; `npm install` in that folder, `node_modules/` is git-ignored). Why not Python: the poster was drawn with pptxgenjs, which writes native PowerPoint charts and freeform arrows; react-icons + sharp draw the icons (qrcode is no longer used: the QR code is an image in `figures/`). Only needed to rebuild the poster |
| Transcription pipeline (`scripts/`) | mlx-whisper, huggingface_hub, pandas, plus ffmpeg; see `scripts/requirements-transcription.txt` |

## Platform pitfalls

- macOS and Linux/WSL2: keras-hub needs `tensorflow-text`, and `tensorflow-text` 2.21.1 requires tensorflow < 2.22, so
  install `"tensorflow>=2.21,<2.22"` (checked 2026-12-03 on macOS, 2026-12-04 on WSL2 Ubuntu).
- macOS: TensorFlow trains on the CPU only. The Apple GPU plugin `tensorflow-metal` (1.2.0) has no build for
  Python 3.13. Full fine-tuning is slow there (estimates in `replication/training_documentation.md`).
- Memory: 8 participants per step with every answer padded to 512 tokens was killed (out of memory) on a laptop
  (`replication/training_documentation.md`, R01). The script therefore uses 1 participant × 32 accumulation steps and pads each batch only
  to its longest answer; both leave the model's maths unchanged.
- Even so, full fine-tuning (nothing frozen) can take up so much memory that the laptop is hard to use alongside
  it; R12 was stopped after 2 seeds for that reason. Close other programs during long full fine-tuning runs.
- On Windows, `data/raw` from the Mac copy is a small Mac symlink file, not a folder (only matters for re-running
  `scripts/`). The `._*` files in `data/` are macOS metadata and can be ignored.
- TensorFlow >= 2.11 has no GPU support on native Windows (use WSL2 or Linux).
- WSL2 gets only half the laptop's RAM by default. With that limit, `--seeds 2` was killed (out of memory) when the
  second seed's model was built (`replication/training_documentation.md`, R05). Raise `memory=` in `%UserProfile%\.wslconfig`, or run one
  seed per process.
- keras-hub 0.33 on native Windows cannot download tokenizer vocabularies (it puts backslashes into the download
  path: "`assets\tokenizer\vocabulary.txt` doesn't exist"). Run on Linux, WSL2 or macOS.

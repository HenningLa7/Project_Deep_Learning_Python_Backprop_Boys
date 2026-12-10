"""One-page overview of all runs: the model, the main results and small learning curves.

It only reads aggregate results files (no training, no participant data) and writes overview/runs_overview.pdf,
one A4 landscape page:
    left         the model: one BERT encoder layer drawn in the style of the Transformer paper's figure
    right, top   one row per run: which parts are trained, validation MSE (mean and per trait)
    right, below training and validation MSE per epoch of the fine-tuned runs

Runs without results yet (e.g. a run that is still training) are marked "running". Run the script again once
their files exist:
    python overview/make_overview.py

To add a run (e.g. SurveyBot3000 embeddings + ridge head), add one entry to RUNS below.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # only write files, never open a window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle

# report.py (in replication/) holds Zhang et al.'s scores and the mean baseline.
REPO_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_DIR / "replication"))
from report import ZHANG_MSE, mean_baseline_mse  # noqa: E402


# =====================================================================================================
# Settings
# =====================================================================================================
DATA_FILE = REPO_DIR / "data" / "AVI_Personality_transcripts.csv"   # only used for the mean baseline
REPLICATION_RESULTS = REPO_DIR / "replication" / "results"
FROZEN_RESULTS = REPO_DIR / "frozen_encoders" / "results"
OUT_FILE = Path(__file__).resolve().parent / "runs_overview.pdf"

TRAITS = ["H", "X", "A", "C"]
N_LAYERS = 12                 # BERT base has 12 encoder layers
PAGE_SIZE = (11.69, 8.27)     # A4 landscape, in inches

# Every run in the overview, in the order they are shown.
# - results: for fine-tuned runs the start time that names the files in replication/results/, or "newest" for
#            the newest run with (12 - trained_layers) frozen layers; for frozen runs the name of the scores file
#            in frozen_encoders/results/ without "_scores.csv".
# - line_color: only for the learning curves; darker = more layers fine-tuned.
RUNS = [
    {"label": "R04", "name": "full fine-tuning", "kind": "fine-tuned", "trained_layers": 12,
     "results": "2026-12-03_1256", "line_color": "#9a3c0b"},
    {"label": "R05", "name": "top 4 layers", "kind": "fine-tuned", "trained_layers": 4,
     "results": "2026-12-04_1855", "line_color": "#e0601c"},
    {"label": "R06", "name": "top layer", "kind": "fine-tuned", "trained_layers": 1,
     "results": "newest", "planned_seeds": 3, "line_color": "#f5935f"},
    {"label": "R07", "name": "frozen, [CLS] + ridge", "kind": "frozen", "trained_layers": 0,
     "results": "bert_base_cls_observer"},
    {"label": "R08", "name": "frozen, mean + ridge", "kind": "frozen", "trained_layers": 0,
     "results": "bert_base_mean_observer"},
]

# Text and lines.
INK = "#1a1a1a"
INK_SOFT = "#5c5c5c"
RULE = "#c8c8c8"
GRID = "#ececec"
BASELINE_COLOR = "#5c5c5c"    # mean baseline: dashed grey line

# The model drawing: one pastel colour per kind of block, in the spirit of the Transformer paper's figure.
EMBEDDING_FILL = "#f9d3d6"    # pink
ATTENTION_FILL = "#fcdcae"    # light orange
ADD_NORM_FILL = "#f3f5c2"     # light yellow
FEED_FORWARD_FILL = "#c7e6f7"  # light blue
POOLING_FILL = "#d3ecc9"      # light green
LINEAR_FILL = "#dcdcf3"       # lavender
LAYER_FRAME_FILL = "#f2f2f2"  # the grey frame around the repeated layer

# Results: orange = trained / BERT fine-tuned, blue = frozen / BERT frozen (checked for colour blindness).
TRAINED = "#e0601c"
FROZEN = "#257de0"
FROZEN_CELL = "#cfe0f5"

# One serif typeface for everything, like the figures of an ACL paper (STIX ships with matplotlib).
plt.rcParams.update({
    "font.family": "STIXGeneral",
    "mathtext.fontset": "stix",
    "font.size": 10.5,
    "axes.titlesize": 11,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.edgecolor": INK_SOFT,
    "axes.linewidth": 0.7,
    "xtick.color": INK_SOFT,
    "ytick.color": INK_SOFT,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
    "pdf.fonttype": 42,       # embed the font, so the text in the PDF stays sharp and selectable
})


# =====================================================================================================
# Loading the results
# =====================================================================================================
def find_newest_results(frozen_layers):
    """Name of the newest replication run with this many frozen layers, or None if there is none yet."""
    newest = None
    # The file names start with the start time, so sorting them by name sorts them by time.
    for scores_file in sorted(REPLICATION_RESULTS.glob("*_scores.csv")):
        if "_final" in scores_file.name:
            continue  # the final test run is not part of the overview
        scores = pd.read_csv(scores_file)
        if "target" in scores.columns and (scores["target"] != "observer").any():
            continue  # this overview shows the observer runs only (older runs have no "target" column)
        if "frozen_layers" in scores.columns and (scores["frozen_layers"] == frozen_layers).all():
            newest = scores_file.name.replace("_scores.csv", "")
    return newest


def load_fine_tuned(run):
    """Validation scores (averaged over seeds) and learning curves of a run of replication_script.py."""
    name = run["results"]
    if name == "newest":
        name = find_newest_results(N_LAYERS - run["trained_layers"])
    if name is None or not (REPLICATION_RESULTS / f"{name}_scores.csv").exists():
        return None

    scores = pd.read_csv(REPLICATION_RESULTS / f"{name}_scores.csv")
    history = pd.read_csv(REPLICATION_RESULTS / f"{name}_history.csv")
    result = {"n_seeds": len(scores), "history": history}
    for column in TRAITS + ["mean"]:
        result[f"mse_{column}"] = float(scores[f"val_{column}"].mean())
        result[f"sd_{column}"] = float(scores[f"val_{column}"].std())  # NaN with only one seed
    return result


def load_frozen(run):
    """Validation scores of a frozen encoder + ridge head (frozen_encoders/probe.py)."""
    scores_file = FROZEN_RESULTS / f"{run['results']}_scores.csv"
    if not scores_file.exists():
        return None

    scores = pd.read_csv(scores_file).iloc[0]  # one row
    result = {"n_seeds": None, "history": None}
    for column in TRAITS + ["mean"]:
        result[f"mse_{column}"] = float(scores[f"val_{column}"])
        result[f"sd_{column}"] = np.nan  # no seeds: the ridge solution is exact
    return result


def load_all_results():
    """A dictionary run label -> its results, or None if the run has no results yet."""
    results = {}
    for run in RUNS:
        if run["kind"] == "fine-tuned":
            results[run["label"]] = load_fine_tuned(run)
        else:
            results[run["label"]] = load_frozen(run)
    return results


# =====================================================================================================
# Left: the model
# =====================================================================================================
def rounded_box(ax, x_center, y_bottom, width, height, text, facecolor, fontsize=10.5):
    ax.add_patch(FancyBboxPatch((x_center - width / 2, y_bottom), width, height,
                                boxstyle="round,pad=0,rounding_size=0.18", facecolor=facecolor,
                                edgecolor=INK, linewidth=0.8))
    ax.text(x_center, y_bottom + height / 2, text, ha="center", va="center", fontsize=fontsize, linespacing=1.15)


def arrow(ax, start, end):
    ax.annotate("", xy=end, xytext=start,
                arrowprops={"arrowstyle": "-|>", "color": INK, "linewidth": 0.8, "mutation_scale": 9,
                            "shrinkA": 0, "shrinkB": 0})


def line(ax, xs, ys):
    ax.plot(xs, ys, color=INK, linewidth=0.8, solid_capstyle="butt")


def plus_circle(ax, x, y, radius=0.2):
    """The ⊕ sign: here the positional encoding is added to the token embedding."""
    ax.add_patch(Circle((x, y), radius, facecolor="white", edgecolor=INK, linewidth=0.8))
    line(ax, [x - radius, x + radius], [y, y])
    line(ax, [x, x], [y - radius, y + radius])


def positional_encoding_symbol(ax, x, y, radius=0.3):
    """A circle with a small sine wave, the usual symbol for positional encoding."""
    ax.add_patch(Circle((x, y), radius, facecolor="white", edgecolor=INK, linewidth=0.8))
    wave_x = np.linspace(-0.7 * radius, 0.7 * radius, 50)
    wave_y = 0.35 * radius * np.sin(wave_x / (0.7 * radius) * 2 * np.pi)
    ax.plot(x + wave_x, y + wave_y, color=INK, linewidth=0.8)


def draw_model(ax):
    """One answer's path through the model. The same encoder (same weights) reads all four answers."""
    ax.set_xlim(-3.4, 3.4)
    ax.set_ylim(-0.2, 13.4)
    ax.set_aspect("equal")
    ax.axis("off")
    width = 2.4  # width of the blocks
    right = 1.75  # x of the residual (skip) connections, right of the blocks

    # Input, token embedding and positional encoding.
    ax.text(0, 0.35, r"answer $q_t$", ha="center", va="center", fontsize=11)
    arrow(ax, (0, 0.7), (0, 1.25))
    rounded_box(ax, 0, 1.25, width, 0.9, "Token\nEmbedding", EMBEDDING_FILL)
    arrow(ax, (0, 2.15), (0, 2.8))
    plus_circle(ax, 0, 3.0)
    positional_encoding_symbol(ax, -1.25, 3.0)
    line(ax, [-0.95, -0.2], [3.0, 3.0])
    ax.text(-1.7, 3.0, "Positional\nEncoding", ha="right", va="center", fontsize=10, linespacing=1.15)

    # The encoder layer, repeated 12 times (grey frame).
    ax.add_patch(FancyBboxPatch((-1.55, 3.6), 3.75, 5.55, boxstyle="round,pad=0,rounding_size=0.3",
                                facecolor=LAYER_FRAME_FILL, edgecolor="#9a9a9a", linewidth=0.8))
    ax.text(-1.75, 6.4, "12×", ha="right", va="center", fontsize=14)
    line(ax, [0, 0], [3.2, 4.05])

    # Multi-head attention with its three inputs (queries, keys, values) and the first residual connection.
    line(ax, [-0.7, 0.7], [4.05, 4.05])
    for x in (-0.7, 0, 0.7):
        arrow(ax, (x, 4.05), (x, 4.4))
    rounded_box(ax, 0, 4.4, width, 0.95, "Multi-Head\nAttention", ATTENTION_FILL)
    line(ax, [0, right], [3.85, 3.85])
    line(ax, [right, right], [3.85, 6.0])
    arrow(ax, (right, 6.0), (width / 2, 6.0))
    arrow(ax, (0, 5.35), (0, 5.75))
    rounded_box(ax, 0, 5.75, width, 0.5, "Add & Norm", ADD_NORM_FILL, fontsize=10)

    # Feed-forward network and the second residual connection.
    arrow(ax, (0, 6.25), (0, 6.7))
    line(ax, [0, right], [6.45, 6.45])
    line(ax, [right, right], [6.45, 8.4])
    arrow(ax, (right, 8.4), (width / 2, 8.4))
    rounded_box(ax, 0, 6.7, width, 0.95, "Feed\nForward", FEED_FORWARD_FILL)
    arrow(ax, (0, 7.65), (0, 8.15))
    rounded_box(ax, 0, 8.15, width, 0.5, "Add & Norm", ADD_NORM_FILL, fontsize=10)

    # From the encoder to the trait score: one vector per answer, then the linear head of that trait.
    arrow(ax, (0, 8.65), (0, 9.7))
    rounded_box(ax, 0, 9.7, width, 0.6, "[CLS] or mean", POOLING_FILL, fontsize=10)
    arrow(ax, (0, 10.3), (0, 10.7))
    rounded_box(ax, 0, 10.7, width, 0.6, r"Linear$_t$", LINEAR_FILL)
    arrow(ax, (0, 11.3), (0, 11.75))
    ax.text(0, 12.1, r"$\hat{y}_t$", ha="center", va="center", fontsize=16)
    ax.text(0, 12.95, r"$q_3 \rightarrow$ H,   $q_4 \rightarrow$ X,   $q_5 \rightarrow$ A,   $q_6 \rightarrow$ C",
            ha="center", va="center", fontsize=10.5, color=INK_SOFT)


# =====================================================================================================
# Right, top: one row per run
# =====================================================================================================
# Horizontal layout of the results panel (in the units of the drawing, 0 to 101).
NAME_X = 5.5          # run name, after the label at x = 0
STRIP_X = 27.0        # first cell of the "what is trained" strip
CELL = 1.0            # width of one cell in the strip
DOTS_LEFT, DOTS_RIGHT = 46.0, 68.0   # x range of the dot plot
MSE_LOW, MSE_HIGH = 0.155, 0.235     # MSE range of the dot plot
MEAN_X = 75.5         # right edge of the "mean" number column
TRAIT_X = {"H": 82.1, "X": 88.4, "A": 94.7, "C": 101.0}


def mse_to_x(mse):
    """Position of an MSE value in the dot plot."""
    return DOTS_LEFT + (mse - MSE_LOW) / (MSE_HIGH - MSE_LOW) * (DOTS_RIGHT - DOTS_LEFT)


def draw_strip(ax, y, run):
    """14 cells: embeddings, layers 1-12, head. Orange = trained in this run, blue = frozen."""
    trained = [run["trained_layers"] == N_LAYERS]                            # embeddings
    trained += [layer >= N_LAYERS - run["trained_layers"] for layer in range(N_LAYERS)]  # layers 1-12
    trained += [True]                                                        # head: always trained
    for i, is_trained in enumerate(trained):
        x = STRIP_X + i * CELL
        if i == len(trained) - 1:
            x += 0.5 * CELL  # small gap before the head
        if i > 0:
            x += 0.3 * CELL  # small gap after the embeddings
        color = TRAINED if is_trained else FROZEN_CELL
        ax.add_patch(Rectangle((x, y - 0.22), CELL * 0.82, 0.44, facecolor=color, edgecolor="none"))


def best_runs(results):
    """For each score column, the label of the run with the lowest MSE (for bold numbers)."""
    finished = {label: result for label, result in results.items() if result is not None}
    best = {}
    for column in TRAITS + ["mean"]:
        best[column] = min(finished, key=lambda label: finished[label][f"mse_{column}"])
    return best


def draw_results(ax, results, baseline):
    ax.set_xlim(-0.5, 101.5)
    ax.set_ylim(-1.4, 8.9)
    ax.axis("off")
    n_runs = len(RUNS)
    best = best_runs(results)

    # Column headers.
    header_y = 8.25
    ax.text(STRIP_X, header_y + 0.45, "embeddings · layers 1–12 · head", fontsize=9.5, color=INK_SOFT,
            va="center")
    ax.add_patch(Rectangle((STRIP_X, header_y - 0.3), 0.9, 0.36, facecolor=TRAINED, edgecolor="none"))
    ax.text(STRIP_X + 1.4, header_y - 0.12, "trained", fontsize=9.5, va="center")
    ax.add_patch(Rectangle((STRIP_X + 7.6, header_y - 0.3), 0.9, 0.36, facecolor=FROZEN_CELL, edgecolor="none"))
    ax.text(STRIP_X + 9.0, header_y - 0.12, "frozen", fontsize=9.5, va="center")
    ax.text((DOTS_LEFT + DOTS_RIGHT) / 2, header_y, "validation MSE", ha="center", va="center", fontsize=10.5)
    ax.text(MEAN_X, header_y, "mean", ha="right", va="center", fontsize=10.5, fontweight="bold")
    for trait, x in TRAIT_X.items():
        ax.text(x, header_y, trait, ha="right", va="center", fontsize=10.5)
    ax.plot([-0.5, 101.5], [7.7, 7.7], color=INK, linewidth=0.8)

    # The dot plot's frame: light vertical lines, the mean baseline, tick labels at the bottom.
    rows_top, rows_bottom = 7.4, -0.4
    for tick in (0.16, 0.18, 0.20, 0.22):
        ax.plot([mse_to_x(tick)] * 2, [rows_bottom, rows_top], color=GRID, linewidth=0.8, zorder=0)
        ax.text(mse_to_x(tick), rows_bottom - 0.45, f"{tick:.2f}", ha="center", va="center", fontsize=9,
                color=INK_SOFT)
    ax.plot([mse_to_x(baseline["mean"])] * 2, [rows_bottom, rows_top], color=BASELINE_COLOR,
            linestyle=(0, (4, 3)), linewidth=0.9, zorder=1)

    # One row per run.
    for i, run in enumerate(RUNS):
        y = 7.0 - i
        result = results[run["label"]]
        ax.text(0, y, run["label"], va="center", fontsize=10.5, fontweight="bold")
        name = run["name"]
        if result is not None and run.get("planned_seeds") and result["n_seeds"] < run["planned_seeds"]:
            name += f" ({result['n_seeds']}/{run['planned_seeds']} seeds)"
        ax.text(NAME_X, y, name, va="center", fontsize=10.5)
        draw_strip(ax, y, run)
        if result is None:
            ax.text(mse_to_x(0.165), y, "running", va="center", fontsize=10, style="italic", color=INK_SOFT)
            continue

        color = TRAINED if run["kind"] == "fine-tuned" else FROZEN
        mse = result["mse_mean"]
        if not np.isnan(result["sd_mean"]):
            sd = result["sd_mean"]
            ax.plot([mse_to_x(mse - sd), mse_to_x(mse + sd)], [y, y], color=color, linewidth=1.6, zorder=2)
        ax.plot(mse_to_x(mse), y, marker="o", markersize=7.5, color=color, markeredgecolor="white",
                markeredgewidth=1.2, linestyle="none", zorder=3)
        weight = "bold" if best["mean"] == run["label"] else "normal"
        ax.text(MEAN_X, y, f"{mse:.3f}", ha="right", va="center", fontsize=10.5, fontweight=weight)
        for trait, x in TRAIT_X.items():
            weight = "bold" if best[trait] == run["label"] else "normal"
            ax.text(x, y, f"{result[f'mse_{trait}']:.3f}", ha="right", va="center", fontsize=9.5,
                    color=INK, fontweight=weight)

    # The two references below a thin rule.
    ax.plot([-0.5, 101.5], [7.0 - n_runs + 0.5, 7.0 - n_runs + 0.5], color=RULE, linewidth=0.6)
    references = [
        ("mean baseline", baseline, None),
        ("Zhang et al. (test set)", ZHANG_MSE, "D"),
    ]
    for j, (name, scores, marker) in enumerate(references):
        y = 7.0 - n_runs - j
        ax.text(NAME_X, y, name, va="center", fontsize=10.5, color=INK_SOFT)
        if marker is not None:
            ax.plot(mse_to_x(scores["mean"]), y, marker=marker, markersize=6, markerfacecolor="white",
                    markeredgecolor=INK, markeredgewidth=1.1, linestyle="none", zorder=3)
        ax.text(MEAN_X, y, f"{scores['mean']:.3f}", ha="right", va="center", fontsize=10.5, color=INK_SOFT)
        for trait, x in TRAIT_X.items():
            ax.text(x, y, f"{scores[trait]:.3f}", ha="right", va="center", fontsize=9.5, color=INK_SOFT)


# =====================================================================================================
# Right, below: learning curves
# =====================================================================================================
def draw_curves(ax_train, ax_val, results, baseline):
    for run in RUNS:
        result = results[run["label"]]
        if result is None or result["history"] is None:
            continue  # frozen runs have no epochs; running runs have no curves yet
        history = result["history"]
        # Keras's loss is the sum of the four trait losses; divided by four it is the mean MSE over traits.
        average = history.groupby("epoch")[["loss", "val_loss"]].mean() / len(TRAITS)
        ax_train.plot(average.index, average["loss"], color=run["line_color"], linewidth=1.5, label=run["label"])
        ax_val.plot(average.index, average["val_loss"], color=run["line_color"], linewidth=1.5)

    ax_val.axhline(baseline["mean"], color=BASELINE_COLOR, linestyle=(0, (4, 3)), linewidth=0.9)
    ax_train.set_title("training MSE", fontsize=10.5)
    ax_val.set_title("validation MSE", fontsize=10.5)
    for ax in (ax_train, ax_val):
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.set_xticks([1, 5, 10, 15, 20])
        ax.set_xlim(0.5, 20.5)
        ax.set_xlabel("epoch", fontsize=10)
    ax_val.set_ylim(ax_train.get_ylim())
    if ax_train.get_legend_handles_labels()[0]:
        ax_train.legend(loc="upper right", fontsize=9.5, handlelength=1.5)


# =====================================================================================================
# The page
# =====================================================================================================
def make_page(results, baseline):
    figure = plt.figure(figsize=PAGE_SIZE)
    figure.text(0.04, 0.95, "Personality BERT on AVI-Personality: runs so far", fontsize=16, va="center")

    draw_model(figure.add_axes((0.02, 0.07, 0.32, 0.83)))
    figure.text(0.18, 0.89, "Model", ha="center", fontsize=12)

    figure.text(0.37, 0.89, "Results (validation, n = 64; lower is better)", fontsize=12)
    draw_results(figure.add_axes((0.36, 0.38, 0.62, 0.49)), results, baseline)

    figure.text(0.37, 0.325, "Learning curves of the fine-tuned runs (mean of the 4 traits)", fontsize=12)
    ax_train = figure.add_axes((0.41, 0.125, 0.25, 0.16))
    ax_val = figure.add_axes((0.72, 0.125, 0.25, 0.16))
    draw_curves(ax_train, ax_val, results, baseline)

    figure.text(0.04, 0.03, "Dashed line: mean baseline (predict the training mean). Fine-tuned runs: mean ± SD "
                            "over seeds. Bold: best of our runs. Zhang et al. report test MSE (n = 130).",
                fontsize=9.5, color=INK_SOFT)
    return figure


def main():
    data = pd.read_csv(DATA_FILE, encoding="utf-8-sig")
    baseline = mean_baseline_mse(data, "validation")
    results = load_all_results()
    for run in RUNS:
        status = "running / no results yet" if results[run["label"]] is None else "found"
        print(f"{run['label']} ({run['name']}): {status}")

    figure = make_page(results, baseline)
    figure.savefig(OUT_FILE, metadata={"Title": "Overview of the training runs", "Author": "Backprop Boys"})
    plt.close(figure)
    print(f"Saved {OUT_FILE.relative_to(REPO_DIR)}")


if __name__ == "__main__":
    main()

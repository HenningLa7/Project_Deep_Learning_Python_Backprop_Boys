"""Figures for the poster. Vector graphics (SVG), so they stay sharp at any size.

It only reads aggregate results files (no training, no participant data) and writes
    figures/overview_comparison_all_runs.svg   mean MSE of every observer-rating model we tried
    figures/model_architecture.svg             the model: frozen BERT, mean pooling, one ridge head per trait

Model comparison: one row per model. Filled dot = validation MSE (64 participants); for fine-tuned runs it is the average over
seeds, with a line for +/- 1 SD over seeds. Open ring = test MSE (130 participants), only for the four models that
were scored on the test set (R29-R36). Vertical lines: mean baseline (validation and test) and Zhang et al.'s
Personality BERT (test). Lower is better.

Run (seconds, needs matplotlib):
    python figures/figure_script.py
To add a model, add one entry to MODELS below.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # only write files, never open a window
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import FancyBboxPatch

# report.py (in replication/) holds Zhang et al.'s scores.
REPO_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_DIR / "replication"))
from report import ZHANG_MSE  # noqa: E402


# =====================================================================================================
# Settings
# =====================================================================================================
REPLICATION_RESULTS = REPO_DIR / "replication" / "results"
FROZEN_RESULTS = REPO_DIR / "frozen_encoders" / "results"
OUT_DIR = Path(__file__).resolve().parent

# Every model in the figure, top to bottom, grouped by family.
# - kind "fine-tuned": results = start time that names the files in replication/results/
# - kind "frozen":     results = name of the scores file in frozen_encoders/results/ without "_observer_scores.csv";
#                      the test score is read from <name>_observer_final_scores.csv if that file exists
MODELS = [
    {"group": "Fine-tuned BERT", "label": "All layers trained (replication)", "run": "R04",
     "kind": "fine-tuned", "results": "2026-12-03_1256"},
    {"group": "Fine-tuned BERT", "label": "Lower 8 layers frozen", "run": "R05",
     "kind": "fine-tuned", "results": "2026-12-04_1855"},
    {"group": "Fine-tuned BERT", "label": "Only top layer trained", "run": "R06",
     "kind": "fine-tuned", "results": "2026-12-08_1343"},
    {"group": "Frozen BERT + ridge", "label": "[CLS] vector", "run": "R07",
     "kind": "frozen", "results": "bert_base_cls"},
    {"group": "Frozen BERT + ridge", "label": "Mean vector", "run": "R08",
     "kind": "frozen", "results": "bert_base_mean"},
    {"group": "Frozen sentence encoders + ridge", "label": "all-mpnet-base-v2, whole answer", "run": "R13",
     "kind": "frozen", "results": "mpnet_full"},
    {"group": "Frozen sentence encoders + ridge", "label": "all-mpnet-base-v2, sentence average", "run": "R14",
     "kind": "frozen", "results": "mpnet_sent"},
    {"group": "Frozen sentence encoders + ridge", "label": "SurveyBot3000, whole answer", "run": "R17",
     "kind": "frozen", "results": "surveybot_full"},
    {"group": "Frozen sentence encoders + ridge", "label": "SurveyBot3000, sentence average", "run": "R18",
     "kind": "frozen", "results": "surveybot_sent"},
    {"group": "Lunaria features + ridge", "label": "Facet correlations (24)", "run": "R21",
     "kind": "frozen", "results": "lunaria_facets"},
    {"group": "Lunaria features + ridge", "label": "Item correlations (240)", "run": "R22",
     "kind": "frozen", "results": "lunaria_items"},
    {"group": "Lunaria features + ridge", "label": "Construct vector (2,560)", "run": "R23",
     "kind": "frozen", "results": "lunaria_construct"},
    {"group": "Lunaria features + ridge", "label": "Named features (1,556)", "run": "R24",
     "kind": "frozen", "results": "lunaria_named"},
]

# The mean baseline is read from this final scores file (every final file holds the same baseline numbers).
BASELINE_FILE = FROZEN_RESULTS / "bert_base_mean_observer_final_scores.csv"

# Colours (blue and orange are checked for colour blindness); text stays in neutral inks.
VALIDATION_COLOR = "#257de0"
TEST_COLOR = "#f47230"
INK = "#1a1a1a"
INK_SOFT = "#5c5c5c"
GRID = "#ececec"
BAND = "#f5f5f5"   # light background behind every second group

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.edgecolor": INK_SOFT,
    "axes.linewidth": 0.7,
    "xtick.color": INK_SOFT,
    "ytick.color": INK,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.spines.left": False,
    "svg.fonttype": "path",   # text saved as outlines, so it looks the same without the font installed
})


# =====================================================================================================
# Loading the results
# =====================================================================================================
def load_model(model):
    """Validation mean MSE, its SD over seeds (or None), the number of seeds and the test MSE (or None)."""
    if model["kind"] == "fine-tuned":
        scores = pd.read_csv(REPLICATION_RESULTS / f"{model['results']}_scores.csv")
        sd = float(scores["val_mean"].std()) if len(scores) > 1 else None
        return {"val": float(scores["val_mean"].mean()), "sd": sd, "n_seeds": len(scores), "test": None}

    scores = pd.read_csv(FROZEN_RESULTS / f"{model['results']}_observer_scores.csv").iloc[0]
    final_file = FROZEN_RESULTS / f"{model['results']}_observer_final_scores.csv"
    test = float(pd.read_csv(final_file).iloc[0]["test_mean"]) if final_file.exists() else None
    return {"val": float(scores["val_mean"]), "sd": None, "n_seeds": None, "test": test}


# =====================================================================================================
# Drawing
# =====================================================================================================
def round_mse(value):
    """MSE as text with 3 decimals, rounding halves up (0.1515 -> 0.152, as in training_documentation.md)."""
    return f"{round(value + 1e-9, 3):.3f}"


def row_positions():
    """y position of every model, with a gap between groups; also the y range of each group."""
    positions = []
    groups = []   # (group name, first y, last y)
    y = 0.0
    previous_group = None
    for model in MODELS:
        if model["group"] != previous_group:
            if previous_group is not None:
                y += 0.8   # gap between groups
            groups.append([model["group"], y, y])
            previous_group = model["group"]
        positions.append(y)
        groups[-1][2] = y
        y += 1.0
    return positions, groups


def draw_figure(results, baseline_val, baseline_test):
    positions, groups = row_positions()
    fig, ax = plt.subplots(figsize=(11, 7.5))

    x_min, x_max = 0.125, 0.245
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(positions[-1] + 1.2, -1.6)   # inverted: first model on top, room for line labels above

    # Light bands behind every second group, and the group names above their rows.
    for index, (group, first_y, last_y) in enumerate(groups):
        if index % 2 == 0:
            ax.axhspan(first_y - 0.5, last_y + 0.5, color=BAND, zorder=0, linewidth=0)
        ax.text(-0.01, first_y - 0.62, group, transform=ax.get_yaxis_transform(), ha="right", va="center",
                fontsize=10, fontweight="bold", color=INK)

    # Reference lines, each labelled directly. The two baselines lie close together, so the validation
    # baseline is labelled at the bottom of the plot and the other two at the top.
    bottom_y = positions[-1] + 0.65
    reference_lines = [
        (baseline_val, "Mean baseline (validation)", "--", bottom_y),
        (baseline_test, "Mean baseline\n(test)", ":", -1.0),
        (ZHANG_MSE["mean"], "Zhang et al. (2026)\nPersonality BERT (test)", "-.", -1.0),
    ]
    for x, text, style, label_y in reference_lines:
        ax.axvline(x, color=INK_SOFT, linestyle=style, linewidth=1.1, zorder=1)
        ax.text(x, label_y, f"{text}\n{round_mse(x)}", ha="center", va="center", fontsize=8.5,
                color=INK_SOFT, bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5}, zorder=5)

    ax.grid(axis="x", color=GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)

    # The models: filled dot = validation, open ring = test; thin line = +/- 1 SD over seeds.
    for model, y in zip(MODELS, positions):
        result = results[model["run"]]
        if result["sd"] is not None:
            ax.plot([result["val"] - result["sd"], result["val"] + result["sd"]], [y, y],
                    color=VALIDATION_COLOR, linewidth=2, solid_capstyle="round", zorder=2)
        ax.scatter(result["val"], y, s=70, color=VALIDATION_COLOR, edgecolor="white", linewidth=1.5, zorder=4)
        if result["test"] is not None:
            ax.scatter(result["test"], y, s=70, facecolor="white", edgecolor=TEST_COLOR, linewidth=2.2,
                       zorder=3)

        # Value column on the right: validation (and test) MSE as numbers.
        values = round_mse(result["val"])
        if result["test"] is not None:
            values += "   " + round_mse(result["test"])
        ax.text(1.01, y, values, transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=9,
                color=INK, family="DejaVu Sans Mono")

    # Column headers of the value column.
    ax.text(1.01, -1.0, " val   test", transform=ax.get_yaxis_transform(), ha="left", va="center",
            fontsize=8.5, color=INK_SOFT, family="DejaVu Sans Mono")

    # Model names (with run number and seeds) on the y axis.
    labels = []
    for model in MODELS:
        result = results[model["run"]]
        seeds = ""
        if result["n_seeds"] is not None:
            seeds = f", {result['n_seeds']} seed" + ("s" if result["n_seeds"] > 1 else "")
        labels.append(f"{model['label']}  ({model['run']}{seeds})")
    ax.set_yticks(positions)
    ax.set_yticklabels(labels)
    ax.tick_params(axis="y", length=0, pad=8)

    ax.set_xlabel("Mean MSE over H, X, A, C (observer ratings)   ← lower is better", color=INK)

    # Legend for the two marker types.
    ax.scatter([], [], s=70, color=VALIDATION_COLOR, edgecolor="white", linewidth=1.5,
               label="Validation MSE (64 participants; fine-tuned: mean ± 1 SD over seeds)")
    ax.scatter([], [], s=70, facecolor="white", edgecolor=TEST_COLOR, linewidth=2.2,
               label="Test MSE (130 participants, scored once)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=2, frameon=False, fontsize=9,
              handletextpad=0.3, columnspacing=2.0)

    ax.set_title("Predicting observer-rated personality from interview answers: all models",
                 loc="left", x=-0.42, fontsize=13, fontweight="bold", color=INK, pad=12)

    fig.subplots_adjust(left=0.33, right=0.88, top=0.93, bottom=0.12)
    return fig


# =====================================================================================================
# Figure 2: the model architecture
# =====================================================================================================
# Black, white and greys, with the poster red as the one accent: full red for the ridge heads and the
# title marks, a very light red for the two main blocks of the encoder layer.
ACCENT = "#BC0031"
ACCENT_LIGHT = "#f6dde4"       # very light red: attention and feed forward
ACCENT_LIGHTEST = "#fcf1f4"    # almost white red: ridge heads
LINE = "#1a1a1a"
BOX_EDGE = "#4d4d4d"
INPUT_FILL = "#ffffff"
EMBEDDING_FILL = "#e8e8e8"
ADD_NORM_FILL = "#ffffff"
POOLING_FILL = "#e8e8e8"
LAYER_FRAME_FILL = "#f5f5f5"
LAYER_FRAME_EDGE = "#9a9a9a"

TEXT_SIZE = 17                      # text in the boxes (large: the poster is read from afar)
TRAITS_IN_ORDER = ["H", "X", "A", "C"]
ROW_Y = [15.9, 11.1, 6.3, 1.5]        # y of the four input and head rows (top to bottom: H, X, A, C)
ROW_HEIGHT = 1.35                   # height of the input and ridge boxes
MIDDLE_Y = sum(ROW_Y) / len(ROW_Y)  # the one shared stream runs along this line
BLOCK_HEIGHT = 4.3                  # height of the blocks on the shared stream
TITLE_Y = 18.2                       # y of the part titles above the drawing


def rounded_box(ax, x_left, y_center, width, height, text, facecolor, fontsize=TEXT_SIZE, edgecolor=BOX_EDGE,
                linewidth=0.9, rotation=0):
    """A box given by its left edge and vertical centre, with centred text."""
    ax.add_patch(FancyBboxPatch((x_left, y_center - height / 2), width, height,
                                boxstyle="round,pad=0,rounding_size=0.18", facecolor=facecolor,
                                edgecolor=edgecolor, linewidth=linewidth, zorder=3))
    ax.text(x_left + width / 2, y_center, text, ha="center", va="center", fontsize=fontsize,
            linespacing=1.2, color=INK, rotation=rotation, zorder=4)


def arrow(ax, start, end):
    ax.annotate("", xy=end, xytext=start, zorder=2,
                arrowprops={"arrowstyle": "-|>", "color": LINE, "linewidth": 1.2, "mutation_scale": 13,
                            "shrinkA": 0, "shrinkB": 0})


def line(ax, xs, ys):
    ax.plot(xs, ys, color=LINE, linewidth=1.2, solid_capstyle="butt", zorder=2)


def part_title(ax, x, text):
    """Bold title above one part of the model, with a short red mark under it."""
    ax.text(x, TITLE_Y, text, ha="center", va="center", fontsize=17, fontweight="bold", color=INK)
    ax.plot([x - 0.6, x + 0.6], [TITLE_Y - 0.7, TITLE_Y - 0.7], color=ACCENT, linewidth=3,
            solid_capstyle="round")


def residual(ax, x_from, x_to, top_y):
    """Skip connection: branches off the stream at x_from, runs above the blocks and enters the Add & Norm
    box at x_to from above."""
    line(ax, [x_from, x_from], [MIDDLE_Y, top_y])
    line(ax, [x_from, x_to], [top_y, top_y])
    arrow(ax, (x_to, top_y), (x_to, MIDDLE_Y + BLOCK_HEIGHT / 2))


def draw_encoder_layer(ax, left):
    """One BERT encoder layer, left to right: attention, add & norm, feed forward, add & norm, with both skip
    connections, inside its grey frame (repeated 12 times). Three shadow frames behind it stand for the four
    passes, one per answer, through the same weights. Returns the x of the frame's left and right edge."""
    norm_width = 0.85          # Add & Norm blocks (text turned by 90 degrees)
    attention_width = 3.85     # wide enough for "Multi-Head"
    feed_forward_width = 3.1   # wide enough for "Forward"
    gap = 0.3                  # space between two blocks
    residual_y = MIDDLE_Y + BLOCK_HEIGHT / 2 + 0.5
    frame_bottom, frame_top = MIDDLE_Y - BLOCK_HEIGHT / 2 - 0.4, residual_y + 0.4

    # x positions of the blocks, left to right.
    split_x = left + 0.45                     # where the stream splits into queries, keys and values
    attention = split_x + 0.35
    norm_1 = attention + attention_width + gap
    feed_forward = norm_1 + norm_width + 0.5
    norm_2 = feed_forward + feed_forward_width + gap
    right = norm_2 + norm_width + 0.25
    frame_width = right - left

    for shift in (0.39, 0.26, 0.13):
        ax.add_patch(FancyBboxPatch((left + shift, frame_bottom - shift), frame_width, frame_top - frame_bottom,
                                    boxstyle="round,pad=0,rounding_size=0.3", facecolor=LAYER_FRAME_FILL,
                                    edgecolor="#c4c4c4", linewidth=0.6, zorder=1))
    ax.add_patch(FancyBboxPatch((left, frame_bottom), frame_width, frame_top - frame_bottom,
                                boxstyle="round,pad=0,rounding_size=0.3", facecolor=LAYER_FRAME_FILL,
                                edgecolor=LAYER_FRAME_EDGE, linewidth=0.9, zorder=1))
    ax.text(left + frame_width / 2, frame_bottom - 1.3, "12×", ha="center", va="center", fontsize=21,
            color=INK)

    # Multi-head attention with its three inputs (queries, keys, values).
    line(ax, [left - 0.45, split_x], [MIDDLE_Y, MIDDLE_Y])
    line(ax, [split_x, split_x], [MIDDLE_Y - 0.75, MIDDLE_Y + 0.75])
    for y in (MIDDLE_Y - 0.75, MIDDLE_Y, MIDDLE_Y + 0.75):
        arrow(ax, (split_x, y), (attention, y))
    rounded_box(ax, attention, MIDDLE_Y, attention_width, BLOCK_HEIGHT, "Multi-Head\nAttention", ACCENT_LIGHT)
    arrow(ax, (attention + attention_width, MIDDLE_Y), (norm_1, MIDDLE_Y))
    rounded_box(ax, norm_1, MIDDLE_Y, norm_width, BLOCK_HEIGHT, "Add & Norm", ADD_NORM_FILL, fontsize=15,
                rotation=90)
    residual(ax, left + 0.3, norm_1 + norm_width / 2, residual_y)

    # Feed-forward network and the second skip connection.
    arrow(ax, (norm_1 + norm_width, MIDDLE_Y), (feed_forward, MIDDLE_Y))
    rounded_box(ax, feed_forward, MIDDLE_Y, feed_forward_width, BLOCK_HEIGHT, "Feed\nForward", ACCENT_LIGHT)
    arrow(ax, (feed_forward + feed_forward_width, MIDDLE_Y), (norm_2, MIDDLE_Y))
    rounded_box(ax, norm_2, MIDDLE_Y, norm_width, BLOCK_HEIGHT, "Add & Norm", ADD_NORM_FILL, fontsize=15,
                rotation=90)
    residual(ax, norm_1 + norm_width + 0.25, norm_2 + norm_width / 2, residual_y)

    # The stream leaves the last block (the arrow continues past the frame in draw_architecture).
    line(ax, [norm_2 + norm_width, right], [MIDDLE_Y, MIDDLE_Y])
    return left, right


def draw_architecture():
    """Left to right: four answers -> one shared BERT (one pass per answer) -> mean -> ridge per trait."""
    fig, ax = plt.subplots(figsize=(11.9, 7.1))
    ax.set_xlim(-0.1, 30.35)
    ax.set_ylim(0.7, 18.95)
    ax.set_aspect("equal")
    ax.axis("off")

    # Input: the four answers, each read on its own (the arrows meet, but the texts are never joined).
    input_left, input_width = 0.0, 3.5
    embedding_left, embedding_width = 4.2, 4.2
    part_title(ax, input_left + input_width / 2, "Input")
    for y, trait in zip(ROW_Y, TRAITS_IN_ORDER):
        rounded_box(ax, input_left, y, input_width, ROW_HEIGHT, f"Answer {trait}", INPUT_FILL)
        arrow(ax, (input_left + input_width, y), (embedding_left, MIDDLE_Y))

    # Tokenizer and token embedding in one step.
    part_title(ax, embedding_left + embedding_width / 2, "Embedding")
    rounded_box(ax, embedding_left, MIDDLE_Y, embedding_width, BLOCK_HEIGHT, "Tokenizer &\nEmbedding",
                EMBEDDING_FILL)

    # BERT body: the encoder layer, repeated 12 times.
    frame_left, frame_right = draw_encoder_layer(ax, embedding_left + embedding_width + 0.4)
    part_title(ax, (frame_left + frame_right) / 2, "BERT-base")

    # Mean over the answer's tokens: one vector per answer.
    pooling_left, pooling_width = frame_right + 0.8, 2.85
    arrow(ax, (frame_right, MIDDLE_Y), (pooling_left, MIDDLE_Y))
    part_title(ax, pooling_left + pooling_width / 2, "Pooling")
    rounded_box(ax, pooling_left, MIDDLE_Y, pooling_width, BLOCK_HEIGHT, "Mean\nPooling", POOLING_FILL)

    # Fixed routing: each answer's vector goes to the ridge regression of its own trait.
    ridge_left, ridge_width = pooling_left + pooling_width + 0.85, 2.7
    part_title(ax, ridge_left + ridge_width / 2, "Regression")
    output_x = ridge_left + ridge_width + 1.95
    part_title(ax, output_x, "Output")
    for y, trait in zip(ROW_Y, TRAITS_IN_ORDER):
        arrow(ax, (pooling_left + pooling_width, MIDDLE_Y), (ridge_left, y))
        rounded_box(ax, ridge_left, y, ridge_width, ROW_HEIGHT, f"Ridge$_{trait}$", ACCENT_LIGHTEST,
                    edgecolor=ACCENT, linewidth=1.8)
        arrow(ax, (ridge_left + ridge_width, y), (output_x - 0.5, y))
        ax.text(output_x, y, rf"$\hat{{y}}_{trait}$", ha="center", va="center", fontsize=26, color=INK)

    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)
    return fig


# =====================================================================================================
# Figure 3: overfitting with and without frozen BERT layers
# =====================================================================================================
# The two fine-tuned runs whose learning curves are compared (files in replication/results/).
CURVE_RUNS = [
    {"results": "2026-12-03_1256", "title": "All BERT layers trained"},     # R04, 4 seeds
    {"results": "2026-12-08_1343", "title": "11 of 12 layers frozen"},      # R06, 3 seeds
]
TRAIN_COLOR = "#5c3306"   # dark brown (other colours than the model comparison plots)
VAL_COLOR = "#f0787f"     # light red; dark brown vs light red also differ in lightness (colour blindness)
TRAITS = ["H", "X", "A", "C"]


def mean_over_traits(history):
    """Training and validation MSE averaged over the four traits, per seed and epoch.

    Keras's "loss" is the sum of the four trait losses, so dividing by four gives the mean MSE over the traits.
    """
    history = history.copy()
    history["train_mean"] = history["loss"] / len(TRAITS)
    history["val_mean"] = history["val_loss"] / len(TRAITS)
    return history


def draw_overfitting(baseline_val):
    """Two panels: training and validation MSE per epoch, mean over the four traits and over the seeds.
    Left: everything fine-tuned (overfits); right: only the top layer trained."""
    histories = [mean_over_traits(pd.read_csv(REPLICATION_RESULTS / f"{run['results']}_history.csv"))
                 for run in CURVE_RUNS]

    fig, axes = plt.subplots(1, 2, figsize=(11.9, 6.2), sharey=True)
    for ax, run, history in zip(axes, CURVE_RUNS, histories):
        average = history.groupby("epoch")[["train_mean", "val_mean"]].mean()   # average over the seeds
        ax.plot(average.index, average["train_mean"], color=TRAIN_COLOR, linewidth=3.2, label="Training set")
        ax.plot(average.index, average["val_mean"], color=VAL_COLOR, linewidth=3.2, label="Validation set")
        ax.axhline(baseline_val, color=INK_SOFT, linestyle="--", linewidth=1.4, label="Mean baseline")

        ax.set_title(run["title"], fontsize=23, fontweight="bold", color=INK, pad=14)
        ax.set_xlabel("Epoch", fontsize=20, color=INK)
        ax.set_xlim(0.5, 20.5)
        ax.set_xticks([1, 5, 10, 15, 20])
        ax.set_ylim(0, 0.26)
        ax.tick_params(labelsize=18)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.spines["left"].set_visible(True)

    axes[0].set_ylabel("MSE (mean of H, X, A, C)", fontsize=20, color=INK)
    axes[0].legend(loc="upper center", bbox_to_anchor=(1.06, -0.2), ncol=3, frameon=False, fontsize=20,
                   handlelength=2.2, columnspacing=2.5)
    fig.subplots_adjust(left=0.115, right=0.98, top=0.9, bottom=0.27, wspace=0.12)
    return fig


# =====================================================================================================
# Figure 4: final comparison on the test set (observer ratings)
# =====================================================================================================
# The three frozen encoders + ridge head that were scored on the test set, with one colour each
# (the first three slots of a colour-blind-checked palette).
FINAL_MODELS = [
    {"results": "bert_base_mean", "label": "Personality BERT (frozen)", "color": "#257de0"},      # R32, frozen BERT
    {"results": "mpnet_full", "label": "MPNet (frozen)", "color": "#f47230"},             # R35
    {"results": "surveybot_full", "label": "SurveyBot3000 (frozen)", "color": "#00b894"},  # R31
]
FINAL_ROWS = [   # (column in the results files, label on the y axis), top to bottom
    ("H", "Honesty-Humility"),
    ("X", "Extraversion"),
    ("A", "Agreeableness"),
    ("C", "Conscientiousness"),
    ("mean", "Mean"),
]
FINAL_MARKER_SIZE = 15   # points (diameter)


def draw_final_comparison():
    """Test MSE (130 participants) per trait and mean: one dot per model, the dots of one model connected by a
    thin line, next to the test mean baseline and Zhang et al.'s Personality BERT. Both references differ per
    trait, so each is a short line per row."""
    finals = [pd.read_csv(FROZEN_RESULTS / f"{model['results']}_observer_final_scores.csv").iloc[0]
              for model in FINAL_MODELS]
    baseline = finals[0]   # every final file holds the same test baseline

    row_y = [0, 1, 2, 3, 4.4]   # y position of each row: a gap before "Mean"

    fig, ax = plt.subplots(figsize=(11.9, 7.8))
    for y, (column, _) in zip(row_y, FINAL_ROWS):
        ax.plot([baseline[f"test_baseline_{column}"]] * 2, [y - 0.38, y + 0.38], color=INK_SOFT,
                linestyle="--", linewidth=2, zorder=2)
        ax.plot([ZHANG_MSE[column]] * 2, [y - 0.38, y + 0.38], color=INK, linestyle=":", linewidth=2.8,
                zorder=2)

    # One line per model through its five values; the dots sit on the row heights.
    for model, final in zip(FINAL_MODELS, finals):
        values = [final[f"test_{column}"] for column, _ in FINAL_ROWS]
        ax.plot(values, row_y, color=model["color"], linewidth=1.4, marker="o", markersize=FINAL_MARKER_SIZE,
                markeredgewidth=0, label=model["label"], zorder=3)

    # Light band behind the mean row, so it reads as the summary.
    ax.axhspan(row_y[-1] - 0.5, row_y[-1] + 0.5, color=BAND, zorder=0, linewidth=0)

    ax.set_yticks(row_y)
    ax.set_yticklabels([label for _, label in FINAL_ROWS])
    ax.get_yticklabels()[-1].set_fontweight("bold")
    ax.set_ylim(row_y[-1] + 0.6, -0.6)   # inverted: Honesty-Humility on top, Mean at the bottom
    ax.set_xlim(0.07, 0.31)
    ax.set_xlabel("Test MSE (observer ratings)", fontsize=20, color=INK)
    ax.tick_params(axis="x", labelsize=18)
    ax.tick_params(axis="y", labelsize=20, length=0, pad=12)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)

    # Legend in two rows: the three models, and below them the two reference lines.
    model_handles, _ = ax.get_legend_handles_labels()
    reference_handles = [
        ax.plot([], [], color=INK_SOFT, linestyle="--", linewidth=2, label="Mean baseline")[0],
        ax.plot([], [], color=INK, linestyle=":", linewidth=2.8, label="Zhang et al.")[0],
    ]
    # Both rows are centred on the whole figure (not on the plot), so the long first row fits.
    model_legend = fig.legend(handles=model_handles, loc="center", bbox_to_anchor=(0.5, 0.115), ncol=3,
                              frameon=False, fontsize=20, handlelength=1.3, handletextpad=0.4, columnspacing=1.0)
    fig.add_artist(model_legend)   # keep it when the second legend is added
    fig.legend(handles=reference_handles, loc="center", bbox_to_anchor=(0.5, 0.045), ncol=2,
               frameon=False, fontsize=20, handlelength=2.4, handletextpad=0.5, columnspacing=2.5)

    fig.subplots_adjust(left=0.25, right=0.97, top=0.97, bottom=0.3)
    return fig


# =====================================================================================================
# Figure 5: self-reports vs observer ratings (R², test set, SurveyBot3000)
# =====================================================================================================
# One series per target: the same model (frozen SurveyBot3000 + ridge), fitted once on the observer ratings
# (R31) and once on the self-reports (R33). R², not MSE: the self-reports vary more, so their MSE is larger
# even for an equally good model.
TARGET_SERIES = [   # in this order from top to bottom within each row: observer ratings always above
    {"target": "observer", "label": "Observer ratings", "color": "#4b2a9e"},   # dark violet
    {"target": "self", "label": "Self-reports", "color": "#c08a00"},           # dark yellow
]
BAR_HEIGHT = 0.36


def draw_self_vs_observer():
    """Test R² (130 participants) per trait and mean of SurveyBot3000, for observer ratings and self-reports.
    Same rows as the final comparison (the mean at the bottom); per row two bars, observer ratings on top."""
    finals = [pd.read_csv(FROZEN_RESULTS / f"surveybot_full_{series['target']}_final_scores.csv").iloc[0]
              for series in TARGET_SERIES]
    row_y = [0, 1, 2, 3, 4.4]   # y position of each row: a gap before "Mean"
    # The y axis is inverted (first row on top), so the smaller offset puts the observer bar above.
    offsets = [-BAR_HEIGHT / 2 - 0.02, BAR_HEIGHT / 2 + 0.02]

    fig, ax = plt.subplots(figsize=(11.9, 7.8))
    for series, final, offset in zip(TARGET_SERIES, finals, offsets):
        values = [final[f"test_r2_{column}"] for column, _ in FINAL_ROWS]
        positions = [y + offset for y in row_y]
        ax.barh(positions, values, height=BAR_HEIGHT, color=series["color"], label=series["label"], zorder=3)
        for value, y in zip(values, positions):
            ax.text(value + 0.015, y, f"{value:.2f}", ha="left", va="center", fontsize=20, color=INK, zorder=4)

    # Light band behind the mean row, so it reads as the summary.
    ax.axhspan(row_y[-1] - 0.55, row_y[-1] + 0.55, color=BAND, zorder=0, linewidth=0)
    ax.axvline(0, color=INK, linewidth=1.2, zorder=4)   # R² = 0: no better than predicting the training mean

    ax.set_yticks(row_y)
    ax.set_yticklabels([label for _, label in FINAL_ROWS])
    ax.get_yticklabels()[-1].set_fontweight("bold")
    ax.set_ylim(row_y[-1] + 0.65, -0.65)   # inverted: Honesty-Humility on top, Mean at the bottom
    ax.set_xlim(0, 1)                      # R² is at most 1
    ax.set_xlabel("Test R² (SurveyBot3000)", fontsize=24, color=INK)
    ax.tick_params(axis="x", labelsize=22)
    ax.tick_params(axis="y", labelsize=24, length=0, pad=12)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)

    fig.legend(loc="center", bbox_to_anchor=(0.5, 0.06), ncol=2, frameon=False, fontsize=24,
               handlelength=1.4, handletextpad=0.5, columnspacing=2.5)
    fig.subplots_adjust(left=0.3, right=0.95, top=0.97, bottom=0.25)
    return fig


def main():
    results = {model["run"]: load_model(model) for model in MODELS}
    baseline = pd.read_csv(BASELINE_FILE).iloc[0]
    figures = {
        "overview_comparison_all_runs.svg": draw_figure(results, float(baseline["val_baseline_mean"]),
                                                        float(baseline["test_baseline_mean"])),
        "model_architecture.svg": draw_architecture(),
        "overfitting_curves.svg": draw_overfitting(float(baseline["val_baseline_mean"])),
        "final_comparison.svg": draw_final_comparison(),
        "self_vs_observed_R2.svg": draw_self_vs_observer(),
    }
    for file_name, fig in figures.items():
        out_file = OUT_DIR / file_name
        fig.savefig(out_file)
        print(f"Written: {out_file.relative_to(REPO_DIR)}")


if __name__ == "__main__":
    main()

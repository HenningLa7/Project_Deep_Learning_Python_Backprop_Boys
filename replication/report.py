"""Learning curves and the comparison with Zhang et al. (2026), for the runs of replication_script.py.

replication_script.py calls both functions at the end of every run (except --smoke and --check):
- plot_learning_curves(): training and validation MSE per epoch          -> results/<run>_curves.png
- compare_with_zhang():   our MSE with a 95 % confidence interval,
                          next to Zhang et al.'s Personality BERT         -> results/<run>_vs_zhang.csv

This file can also be run on its own, to draw the learning curves of an earlier run (no training; it only reads
results/<run>_history.csv, and the data file for the mean baseline):
    python replication/report.py 2026-12-03_1256

Everything plotted and saved is aggregate (MSE per epoch or per trait), never per-participant data.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # only write image files, never open a window (works inside screen and without a display)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator


# =====================================================================================================
# Settings
# =====================================================================================================
DATA_FILE = Path(__file__).resolve().parent.parent / "data" / "AVI_Personality_transcripts.csv"
RESULTS_DIR = Path(__file__).resolve().parent / "results"  # aggregate results only, safe to commit

TRAITS = ["H", "X", "A", "C"]
TRAIT_NAMES = {"H": "Honesty-Humility", "X": "Extraversion", "A": "Agreeableness", "C": "Conscientiousness"}

# Which rating the model predicts (--target in replication_script.py): the observers' ratings of the
# personality questions (the replication) or the participants' self-reports (the twist).
TARGETS = ["observer", "self"]

# Test MSE of Personality BERT reported by Zhang et al. (2026), Table 5. This is the score we compare with.
# These are observer ratings, so there is nothing of Zhang et al. to compare the self-report runs with.
# Caution (CLAUDE.md): these numbers equal the plain "BERT" row of the PersonalityLLM paper, which used another split.
ZHANG_MSE = {"H": 0.117, "X": 0.292, "A": 0.090, "C": 0.250, "mean": 0.187}

# Bootstrap for the confidence intervals: how many resamples, and a fixed seed so the interval is reproducible.
BOOTSTRAP_RESAMPLES = 2000
BOOTSTRAP_SEED = 0

# Colours of the plot. Blue and orange stay distinguishable for colour-blind readers.
TRAIN_COLOR = "#257de0"           # blue
VAL_COLOR = "#f47230"             # orange
BASELINE_COLOR = "#666666"        # grey
ZHANG_COLOR = "#191919"           # near-black
GRID_COLOR = "#e7e7e7"            # light grey
AXIS_COLOR = "#c2c2c2"
SECONDARY_TEXT_COLOR = "#666666"


# =====================================================================================================
# Targets
# =====================================================================================================
def target_column(trait, target="observer"):
    """Name of the data column with the rating to predict, e.g. "p_H_observer" or "H_self"."""
    if target == "observer":
        return f"p_{trait}_observer"
    if target == "self":
        return f"{trait}_self"
    raise ValueError(f'target must be one of {TARGETS}, not "{target}"')


# =====================================================================================================
# Learning curves
# =====================================================================================================
def style_axes(ax):
    """Quiet axes: a light horizontal grid, no box line on top and right, grey ticks, whole-number epochs."""
    ax.grid(axis="y", color=GRID_COLOR, linewidth=0.8)
    ax.set_axisbelow(True)  # grid behind the lines
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS_COLOR)
    ax.tick_params(colors=SECONDARY_TEXT_COLOR)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))


def plot_learning_curves(history, baseline, out_file, title, show_zhang=True):
    """Draw training and validation MSE per epoch and save the picture as a PNG file.

    One panel for the mean of the four traits (the number the best epoch is chosen on) and one per trait.
    - Thick lines: average over the seeds. Thin lines: one seed each, to show how much the seeds differ.
    - Dots: the epoch that was kept for each seed (lowest validation loss).
    - Grey dashed line: the mean baseline on the validation set. A useful model stays below it.
    - Black dotted line: Zhang et al.'s Personality BERT. That is a test score, so for validation curves it is
      only a rough guide. Left out with show_zhang=False (self-report runs: Zhang et al. predict observer ratings).

    history:  the run's history table, one row per seed and epoch (as saved in results/<run>_history.csv).
    baseline: validation MSE of the mean baseline, per trait and "mean".
    """
    history = history.copy()
    # Keras's "loss" is the sum of the four trait losses. Divided by four it is the mean MSE over the traits,
    # the same "mean" as in the scores table.
    history["mean_loss"] = history["loss"] / len(TRAITS)
    history["val_mean_loss"] = history["val_loss"] / len(TRAITS)

    panels = ["mean"] + TRAITS
    figure, axes = plt.subplots(1, len(panels), figsize=(4 * len(panels), 4.4), sharey=True)

    for ax, panel in zip(axes, panels):
        train_column = f"{panel}_loss"
        val_column = f"val_{panel}_loss"

        # Thick lines: the average over seeds, per epoch. zorder puts them on top of the thin seed lines.
        average = history.groupby("epoch")[[train_column, val_column]].mean()
        ax.plot(average.index, average[train_column], color=TRAIN_COLOR, linewidth=2, zorder=3, label="training")
        ax.plot(average.index, average[val_column], color=VAL_COLOR, linewidth=2, zorder=3, label="validation")

        # Thin lines and dots: one per seed.
        first_seed = True
        for seed, seed_history in history.groupby("seed"):
            ax.plot(seed_history["epoch"], seed_history[train_column], color=TRAIN_COLOR, linewidth=0.8, alpha=0.35)
            ax.plot(seed_history["epoch"], seed_history[val_column], color=VAL_COLOR, linewidth=0.8, alpha=0.35)

            # The epoch Keras kept for this seed: the lowest validation loss (summed over the four traits).
            best_row = seed_history.loc[seed_history["val_loss"].idxmin()]
            if first_seed:
                dot_label = "epoch kept (one dot per seed)"
            else:
                dot_label = "_nolegend_"  # the legend needs the dot only once
            ax.plot(best_row["epoch"], best_row[val_column], linestyle="none", marker="o", markersize=6,
                    color=VAL_COLOR, markeredgecolor="white", zorder=4, label=dot_label)
            first_seed = False

        # Reference lines.
        ax.axhline(baseline[panel], color=BASELINE_COLOR, linestyle="--", linewidth=1.2,
                   label="mean baseline (validation)")
        if show_zhang:
            ax.axhline(ZHANG_MSE[panel], color=ZHANG_COLOR, linestyle=":", linewidth=1.5,
                       label="Zhang et al. Personality BERT (test)")

        if panel == "mean":
            ax.set_title("Mean of the four traits", fontweight="bold")
        else:
            ax.set_title(f"{panel}: {TRAIT_NAMES[panel]}")
        ax.set_xlabel("Epoch", color=SECONDARY_TEXT_COLOR)
        style_axes(ax)

    axes[0].set_ylabel("MSE", color=SECONDARY_TEXT_COLOR)

    # One legend for the whole figure, below the panels, and a short note on how to read the two curves.
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.05), ncol=len(labels), frameon=False)
    figure.text(0.5, 0.01,
                "Training MSE: average over each epoch while the weights change (dropout on). "
                "Validation MSE: measured after each epoch.",
                ha="center", color=SECONDARY_TEXT_COLOR, fontsize=9)
    figure.suptitle(title)
    figure.tight_layout(rect=(0, 0.12, 1, 1))  # leave room at the bottom for the legend and the note
    figure.savefig(out_file, dpi=150)
    plt.close(figure)


# =====================================================================================================
# Comparison with Zhang et al.
# =====================================================================================================
def bootstrap_ci(squared_errors):
    """95 % confidence interval of an MSE, by resampling the participants (bootstrap).

    squared_errors: one number per participant. Each resample draws as many participants as there are, with
    replacement, and computes their MSE. The middle 95 % of these MSEs is the interval: the range in which the
    MSE could have landed if other, similar participants had been in the evaluation set.
    """
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    n_participants = len(squared_errors)
    resampled_mse = np.empty(BOOTSTRAP_RESAMPLES)
    for i in range(BOOTSTRAP_RESAMPLES):
        drawn = rng.integers(0, n_participants, size=n_participants)  # participant numbers, with repeats
        resampled_mse[i] = np.mean(squared_errors[drawn])
    low, high = np.percentile(resampled_mse, [2.5, 97.5])
    return float(low), float(high)


def compare_with_zhang(y_true, predictions_per_seed):
    """How close is our MSE to Zhang et al.'s? Returns a table with one row per trait and one for the mean.

    y_true:               the actual ratings, a dictionary trait -> array (one value per participant).
    predictions_per_seed: a list with one dictionary per seed, trait -> predictions (as model.predict returns them).

    Columns:
    - ours:               our MSE, averaged over the seeds (the same number as in the summary table)
    - ci_low, ci_high:    95 % bootstrap confidence interval of ours
    - zhang:              Zhang et al.'s test MSE
    - difference:         ours - zhang (negative = our error is smaller)
    - difference_percent: the difference as a percentage of Zhang's MSE
    - verdict:            "no clear difference" if Zhang's value lies inside our interval, otherwise which is lower

    The interval only covers the uncertainty on our side (which participants were scored); Zhang et al. report
    no interval. So "no clear difference" means our data cannot tell the two apart, not that they are equal.
    """
    # Squared error of every participant, per trait, averaged over the seeds.
    squared_errors = {}
    for trait in TRAITS:
        errors_per_seed = []
        for predictions in predictions_per_seed:
            y_pred = np.ravel(np.asarray(predictions[trait], dtype="float32"))  # shape (n, 1) -> (n,)
            errors_per_seed.append((y_pred - y_true[trait]) ** 2)
        squared_errors[trait] = np.mean(errors_per_seed, axis=0)
    # For the "mean" row: every participant's squared error averaged over the four traits. Its average over the
    # participants is the mean of the four trait MSEs, as in the summary table.
    squared_errors["mean"] = np.mean([squared_errors[trait] for trait in TRAITS], axis=0)

    rows = {}
    for name, errors in squared_errors.items():
        ours = float(np.mean(errors))
        ci_low, ci_high = bootstrap_ci(errors)
        zhang = ZHANG_MSE[name]
        if ci_low <= zhang <= ci_high:
            verdict = "no clear difference (Zhang inside our CI)"
        elif ours < zhang:
            verdict = "ours lower (better)"
        else:
            verdict = "ours higher (worse)"
        rows[name] = {
            "ours": ours,
            "ci_low": ci_low,
            "ci_high": ci_high,
            "zhang": zhang,
            "difference": ours - zhang,
            "difference_percent": 100 * (ours - zhang) / zhang,
            "verdict": verdict,
        }
    return pd.DataFrame.from_dict(rows, orient="index")


# =====================================================================================================
# On its own: learning curves of an earlier run
# =====================================================================================================
def mean_baseline_mse(data, split, target="observer"):
    """MSE of always predicting the training mean, on one split ("validation" or "testing"), per trait and mean."""
    train = data[data["split"] == "training"]
    evaluation = data[data["split"] == split]
    scores = {}
    for trait in TRAITS:
        column = target_column(trait, target)
        scores[trait] = float(np.mean((evaluation[column] - train[column].mean()) ** 2))
    scores["mean"] = float(np.mean(list(scores.values())))
    return scores


def main():
    parser = argparse.ArgumentParser(description="Draw the learning curves of an earlier run (no training).")
    parser.add_argument("run_name", help='the start time that names the run\'s files, e.g. "2026-12-03_1256"')
    args = parser.parse_args()

    history_file = RESULTS_DIR / f"{args.run_name}_history.csv"
    if not history_file.exists():
        parser.error(f"{history_file} does not exist")
    history = pd.read_csv(history_file)

    # Which rating the run predicted. Runs from before the --target option have no "target" column: observer.
    scores = pd.read_csv(RESULTS_DIR / f"{args.run_name}_scores.csv")
    if "target" in scores.columns:
        target = scores["target"].iloc[0]
    else:
        target = "observer"

    data = pd.read_csv(DATA_FILE, encoding="utf-8-sig")
    baseline_val = mean_baseline_mse(data, "validation", target)

    n_seeds = history["seed"].nunique()
    n_epochs = history["epoch"].max()
    out_file = RESULTS_DIR / f"{args.run_name}_curves.png"
    plot_learning_curves(history, baseline_val, out_file,
                         title=f"Run {args.run_name}: {target} ratings, {n_seeds} seed(s), {n_epochs} epochs",
                         show_zhang=(target == "observer"))
    print(f"Saved {out_file}")


if __name__ == "__main__":
    main()

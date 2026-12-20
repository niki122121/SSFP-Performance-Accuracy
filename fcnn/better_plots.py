#!/usr/bin/env python3
"""Create training loss, absolute difference, test loss and accuracy plots."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


# Set this to the directory that contains metrics.csv.
METRICS_DIR = Path("./experiment_d16_3epochs_v2")

# Training configuration
NUM_EPOCHS = 3
STEPS_PER_EPOCH = 200
TOTAL_STEPS = NUM_EPOCHS * STEPS_PER_EPOCH


# Global plotting configuration
plt.rcParams.update({
    "figure.figsize": (10, 6),
    "figure.constrained_layout.use": True,

    # Font sizes
    "font.size": 16,
    "axes.titlesize": 22,
    "axes.labelsize": 19,
    "xtick.labelsize": 16,
    "ytick.labelsize": 16,
    "legend.fontsize": 16,

    # Spacing
    "axes.titlepad": 38,
    "axes.labelpad": 10,

    # Axis appearance
    "axes.linewidth": 1.2,
    "xtick.major.size": 6,
    "ytick.major.size": 6,
    "xtick.major.width": 1.2,
    "ytick.major.width": 1.2,

    # Lines and grid
    "lines.linewidth": 2.0,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.alpha": 0.25,

    # Legend
    "legend.framealpha": 0.9,
    "legend.borderpad": 0.6,

    # Export
    "savefig.dpi": 300,
})


def add_epoch_markers(ax):
    """Add epoch shading, vertical separators and labels."""

    # Alternating background shading
    for epoch in range(NUM_EPOCHS):
        start = epoch * STEPS_PER_EPOCH
        end = (epoch + 1) * STEPS_PER_EPOCH

        if epoch % 2 == 1:
            ax.axvspan(
                start, end,
                color="black",
                alpha=0.045,
                linewidth=0,
                zorder=0,
            )

    # Vertical epoch boundaries
    for epoch in range(1, NUM_EPOCHS):
        boundary = epoch * STEPS_PER_EPOCH

        ax.axvline(
            x=boundary,
            color="gray",
            linestyle="--",
            linewidth=1.5,
            alpha=0.75,
            zorder=1,
        )

    # Epoch labels above the plotting area
    for epoch in range(NUM_EPOCHS):
        center = (epoch + 0.5) * STEPS_PER_EPOCH

        ax.text(
            center, 1.02,
            f"Epoch {epoch + 1}",
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="bottom",
            fontsize=15,
            color="dimgray",
            clip_on=False,
        )

    # Consistent horizontal limits and ticks
    ax.set_xlim(0, TOTAL_STEPS)
    ax.set_xticks(np.arange(0, TOTAL_STEPS + 1, 100))


def main():
    csv_path = METRICS_DIR / "metrics.csv"

    with csv_path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)

        required = {
            "step", "numpy_loss_pre", "numpy_loss_post",
            "noir_loss_pre", "validation_loss",
            "train_accuracy", "test_accuracy",
        }

        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Missing CSV columns: {', '.join(sorted(missing))}")

        rows = list(reader)

    if not rows:
        raise ValueError("metrics.csv contains no data rows")

    steps = np.array([int(row["step"]) for row in rows])
    numpy_pre = np.array([float(row["numpy_loss_pre"]) for row in rows])
    numpy_post = np.array([float(row["numpy_loss_post"]) for row in rows])
    ssfp_pre = np.array([float(row["noir_loss_pre"]) for row in rows])
    val_loss = np.array([float(row["validation_loss"]) for row in rows])
    train_acc = np.array([float(row["train_accuracy"]) for row in rows])
    test_acc = np.array([float(row["test_accuracy"]) for row in rows])


    # ============================================================
    # Figure 1: Training loss comparison
    # ============================================================

    fig, ax = plt.subplots()

    ax.plot(
        steps, ssfp_pre,
        label="Noir / SSFP (pre-update)",
        color="#2ca02c",
        linewidth=2.2,
        alpha=0.88,
        linestyle="-",
        zorder=3,
    )

    ax.plot(
        steps, numpy_pre,
        label="NumPy (pre-update)",
        color="#d62728",
        linewidth=1.6,
        alpha=0.9,
        linestyle=":",
        zorder=4,
    )

    ax.set(
        xlabel="Training step",
        ylabel="Cross-entropy loss",
    )

    add_epoch_markers(ax)

    ax.legend()

    output1 = METRICS_DIR / "training_loss_comparison.png"
    fig.savefig(output1)
    plt.close(fig)


    # ============================================================
    # Figure 2: Absolute difference in training loss
    # ============================================================

    fig, ax = plt.subplots()

    abs_diff = np.abs(ssfp_pre - numpy_pre)

    max_abs_diff = np.max(abs_diff)
    mean_abs_diff = np.mean(abs_diff)

    ax.plot(
        steps, abs_diff,
        color="#1f77b4",
        linewidth=1.6,
        alpha=0.9,
        zorder=3,
    )

    ax.fill_between(
        steps, 0, abs_diff,
        color="#1f77b4",
        alpha=0.15,
        zorder=2,
    )

    ax.set(
        xlabel="Training step",
        ylabel="Absolute difference",
    )

    ax.ticklabel_format(
        axis="y",
        style="sci",
        scilimits=(0, 0),
        useMathText=True,
    )

    add_epoch_markers(ax)

    # Maximum and mean absolute differences
    ax.text(
        0.97, 0.96,
        f"Max: {max_abs_diff:.3e}\n"
        f"Mean: {mean_abs_diff:.3e}",
        transform=ax.transAxes,
        fontsize=16,
        ha="right",
        va="top",
        linespacing=1.5,
        bbox=dict(
            facecolor="white",
            edgecolor="lightgray",
            alpha=0.9,
            boxstyle="round,pad=0.5",
        ),
        zorder=5,
    )

    output2 = METRICS_DIR / "training_loss_absolute_difference.png"
    fig.savefig(output2)
    plt.close(fig)


    # ============================================================
    # Figure 3: Training vs test loss
    # ============================================================

    fig, ax = plt.subplots()

    ax.plot(
        steps, numpy_post,
        label="Train loss (post-update)",
        zorder=3,
    )

    ax.plot(
        steps, val_loss,
        label="Test loss (post-update)",
        zorder=3,
    )

    ax.set(
        xlabel="Training step",
        ylabel="Cross-entropy loss",
    )

    add_epoch_markers(ax)

    ax.legend()

    output3 = METRICS_DIR / "train_vs_test_loss.png"
    fig.savefig(output3)
    plt.close(fig)


    # ============================================================
    # Figure 4: Training vs test accuracy
    # ============================================================

    fig, ax = plt.subplots()

    ax.plot(
        steps, train_acc,
        label="Train accuracy",
        color="tab:blue",
        zorder=3,
    )

    ax.plot(
        steps, test_acc,
        label="Test accuracy",
        color="tab:orange",
        zorder=3,
    )

    ax.set(
        xlabel="Training step",
        ylabel="Accuracy",
        ylim=(0, 1),
    )

    add_epoch_markers(ax)

    ax.legend()

    output4 = METRICS_DIR / "accuracy_curve.png"
    fig.savefig(output4)
    plt.close(fig)


    print(f"Saved {output1}")
    print(f"Saved {output2}")
    print(f"Saved {output3}")
    print(f"Saved {output4}")


if __name__ == "__main__":
    main()
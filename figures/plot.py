"""Partial and full parameter resets after FFN pruning.

Rebuild from the repository root in an isolated Python 3.11 environment:

    python -m pip install matplotlib==3.11.2 seaborn==0.13.2 pandas==2.3.3
    python -m figures.plot
"""

from io import StringIO
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets/rewind.svg"
FIGURE_TITLE = "Partial and full parameter resets after FFN pruning"
INK, MUTED = "#182d41", "#44596a"
BLUE, RUST = "#135d86", "#af481c"


def style():
    """Consistent print scales and deterministic SVG identifiers."""
    sns.set_theme(
        context="paper",
        style="ticks",
        font="DejaVu Sans",
        rc={
            "text.color": INK,
            "axes.labelcolor": INK,
            "axes.edgecolor": "#92a2ad",
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "axes.linewidth": 0.75,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "axes.labelsize": 11,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "legend.fontsize": 10,
            "grid.color": "#dce4e9",
            "grid.linewidth": 0.65,
            "axes.axisbelow": True,
            "legend.frameon": False,
            "svg.fonttype": "path",
            "svg.hashsalt": "vision-results",
            "savefig.facecolor": "white",
        },
    )


def heading(fig, note):
    fig.text(0.04, 0.94, FIGURE_TITLE, va="top", family="STIXGeneral", weight="bold", fontsize=18)
    fig.text(0.04, 0.94 - 0.35 / fig.get_figheight(), note, va="top", fontsize=10, color=MUTED)


def plot():
    scores = pd.read_csv(ROOT / "results/ffn-rewinds.csv").set_index(
        ["reset", "stage"], verify_integrity=True
    )
    fig, axes = plt.subplots(1, 3, figsize=(9.5, 4.95), sharey=True)
    fig.subplots_adjust(left=0.087, right=0.968, top=0.642, bottom=0.113, wspace=0.165)
    heading(fig, "SimpleViT L on Imagenette   ·   Feed-forward pruning only   ·   Seed 42")
    for i, ax in enumerate(axes, 1):
        for reset, label, color, marker in [
            ("partial", "Partial reset", BLUE, "o"),
            ("full", "Full reset", RUST, "s"),
        ]:
            y = [
                scores.loc[(reset, f"{stage}_{i}"), "accuracy_pct"]
                for stage in ("rewound", "round")
            ]
            ax.plot(
                [0, 1],
                y,
                marker=marker,
                color=color,
                markersize=7,
                linewidth=1.85,
                markeredgewidth=0.8,
                markeredgecolor="white",
                label=label,
            )
            for x, value in enumerate(y):
                offset = 8 if x == 0 or reset == "partial" else -9
                dx = (-10 if x == 0 else 10) if reset == "full" else 0
                ax.annotate(
                    f"{value:.2f}",
                    (x, value),
                    xytext=(dx, offset),
                    textcoords="offset points",
                    ha="center",
                    va="bottom" if offset > 0 else "top",
                    color=color,
                    fontsize=10,
                    weight="bold",
                )
        ax.set_title(f"Round {i}", loc="left", pad=8)
        ax.set(ylim=(0, 90), xlim=(-0.28, 1.28), yticks=[0, 20, 40, 60, 80])
        ax.set_xticks([0, 1], ["Rewind", "Epoch 10"])
        ax.tick_params(length=3, pad=5)
        ax.grid(axis="y")
    axes[0].set_ylabel("Validation accuracy (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        ncol=2,
        loc="center",
        bbox_to_anchor=(0.5, 0.765),
        columnspacing=3,
        handlelength=2.2,
    )
    return fig


def main():
    style()
    fig = plot()
    svg = StringIO()
    fig.savefig(
        svg,
        format="svg",
        metadata={"Date": None, "Title": FIGURE_TITLE, "Creator": "Matplotlib and Seaborn"},
    )
    plt.close(fig)
    # Matplotlib leaves spaces after SVG path segments. Keep the output diff-friendly.
    OUT.write_text(
        "".join(line.rstrip() + "\n" for line in svg.getvalue().splitlines()),
        encoding="utf-8",
        newline="\n",
    )


if __name__ == "__main__":
    main()

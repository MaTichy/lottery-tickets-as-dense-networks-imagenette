"""Plot measured four-thread latency with python -m figures.cpu (see figures/plot.py)."""

import json
from io import StringIO

import matplotlib.pyplot as plt

from figures.plot import BLUE, MUTED, ROOT, style

TITLE = "SimpleViT CPU forward latency by format"


def plot():
    data = json.loads((ROOT / "results/runtime.json").read_text())
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.85))
    fig.subplots_adjust(left=0.095, right=0.973, bottom=0.115, top=0.64, wspace=0.255)
    fig.text(0.04, 0.94, TITLE, va="top", family="STIXGeneral", weight="bold", fontsize=18)
    fig.text(
        0.04,
        0.865,
        "Xeon Gold 5315Y   ·   Four CPU threads   ·   40 timed forwards per format   ·   Lower is better",
        va="top",
        fontsize=10,
        color=MUTED,
    )
    for batch, ax, letter in zip(("1", "8"), axes, "ab", strict=True):
        pairs = [data[m + "_4"][batch]["median_ms"] for m in ("eager", "frozen")]
        for idx, (key, color) in enumerate([("FP32", MUTED), ("INT8", BLUE)]):
            bars = ax.bar(
                [group + 0.185 * (2 * idx - 1) for group in range(2)],
                [pair[idx] for pair in pairs],
                width=0.33,
                color=color,
                label=key,
            )
            ax.bar_label(bars, fmt="%.2f", padding=4, color=color, fontsize=10.5, weight="bold")
        ax.set_title(f"({letter})  Batch size {batch}", loc="left", pad=10)
        ax.set_xticks([0, 1], ["Eager", "Frozen"])
        ax.set_ylabel("Median batch time (ms)")
        ax.set_ylim(0, 1.22 * max(map(max, pairs)))
        ax.set_xlim(-0.56, 1.56)
        ax.tick_params(length=3, pad=5)
        ax.grid(axis="y")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        ncol=2,
        loc="center",
        bbox_to_anchor=(0.5, 0.765),
        columnspacing=3,
        handlelength=2,
    )
    return fig


def main():
    style()
    fig = plot()
    svg = StringIO()
    fig.savefig(
        svg,
        format="svg",
        metadata={"Title": TITLE, "Date": None, "Creator": "Matplotlib and Seaborn"},
    )
    plt.close(fig)
    path = ROOT / "assets/cpu-latency.svg"
    path.write_text(
        "".join(line.rstrip() + "\n" for line in svg.getvalue().splitlines()),
        encoding="utf-8",
        newline="\n",
    )


if __name__ == "__main__":
    main()

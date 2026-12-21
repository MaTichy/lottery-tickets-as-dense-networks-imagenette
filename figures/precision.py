"""Rebuild the storage and validation comparison with python -m figures.precision."""

import json
from io import StringIO

import matplotlib.pyplot as plt

from figures.plot import BLUE, INK, MUTED, ROOT, RUST, style

TITLE = "State file size and Imagenette validation quality"
METRIC = "cross_entropy"


def rows():
    p = json.loads((ROOT / "results/precision.json").read_text())
    c = json.loads((ROOT / "results/cpu.json").read_text())
    val = c["validation"]
    assert c["checkpoint_sha256"] == p["source_sha256"]
    assert val["total"] == p["targets"]
    for fmt in ("fp32", "fp16", "int8", "int4", "int2"):
        if fmt == "int8":
            size = c["state_bytes"][1]
            correct, loss, flips = val["correct"][1], val[METRIC][1], val["changes"]
        else:
            size = p["bytes"][fmt]
            row = p["quality"]["fp16_native" if fmt == "fp16" else fmt]
            correct, loss, flips = row["correct"], row[METRIC], row["changes"]
        yield fmt.upper(), size / 1e6, correct / p["targets"], loss, flips


def plot():
    data = list(rows())
    fig = plt.figure(figsize=(10.2, 4.35))
    fig.text(0.035, 0.94, TITLE, va="top", family="STIXGeneral", weight="bold", fontsize=18)
    fig.text(
        0.035,
        0.83,
        "SimpleViT L   ·   3,925 validation images   ·   Top-1 accuracy and cross-entropy",
        color=MUTED,
        fontsize=10.4,
    )
    ax = fig.add_axes((0.035, 0.146, 0.93, 0.54))
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.5, 4.5)
    ax.axis("off")
    columns = (0.0, 0.115, 0.644, 0.828, 0.988)
    align = ("left", "left", "right", "right", "right")
    for x, label, ha in zip(
        columns,
        ("Format", "Saved state (MB)", "Accuracy", "Cross-entropy", "Changed"),
        align,
        strict=True,
    ):
        ax.text(x, 4.85, label, ha=ha, va="center", weight="bold", fontsize=11)
    for y in (4.52, -0.52):
        ax.axhline(y, color="#aab9c5", clip_on=False, lw=0.85)
    for i, (name, size, accuracy, loss, flips) in enumerate(data):
        y = 4 - i
        width = 0.338 * size / data[0][1]
        color = {"FP32": MUTED, "INT2": RUST}.get(name, BLUE)
        ax.barh(y, width, left=columns[1], height=0.49, color=color)
        ax.text(
            columns[1] + width + 0.009,
            y,
            f"{size:.2f}",
            color=color,
            va="center",
            fontsize=10.8,
            weight="bold",
        )
        vals = (name, None, f"{accuracy:.2%}", f"{loss:.4f}", f"{flips:,}" if i else "–")
        for x, label, ha in zip(columns, vals, align, strict=True):
            if label:
                ax.text(x, y, label, ha=ha, va="center", color=INK, fontsize=11)
    fig.text(
        0.035,
        0.044,
        "Changed counts predictions that differ from FP32 on the same device. INT4 and INT2 use FP32 arithmetic.",
        color=MUTED,
        fontsize=9.6,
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
    path = ROOT / "assets/precision.svg"
    path.write_text(
        "".join(line.rstrip() + "\n" for line in svg.getvalue().splitlines()),
        encoding="utf-8",
        newline="\n",
    )


if __name__ == "__main__":
    main()

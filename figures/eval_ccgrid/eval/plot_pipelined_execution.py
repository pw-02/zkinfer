#!/usr/bin/env python3

from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import (
    MaxNLocator,
    ScalarFormatter,
    NullLocator,
)


# --------------------------------------------------
# Experimental results
# All raw timings are in seconds.
# --------------------------------------------------

models = ["GPT", "ResNet"]

first_job_ready = {
    "Batch": [
        638.0704931728542,
        368.18382824771106,
    ],
    "zkServe": [
        6.8410836746916175,
        7.5944341160357,
    ],
}

proof_delivery = {
    "Batch": [
        3071.635579,
        4489.347287,
    ],
    "zkServe": [
        1469.932961,
        2322.592391,
    ],
}

# Convert proof delivery latency to minutes
proof_delivery_min = {
    system: np.asarray(values) / 60.0
    for system, values in proof_delivery.items()
}


# --------------------------------------------------
# Plot configuration
# --------------------------------------------------

BLUE = "#7399B5"
GOLD = "#C19A58"

systems = ["Batch", "zkServe"]

styles = {
    "Batch": {
        "color": BLUE,
        "hatch": "//",
    },
    "zkServe": {
        "color": GOLD,
        "hatch": "",
    },
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.titlesize": 8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,

    "axes.linewidth": 0.7,
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,

    "axes.spines.top": False,
    "axes.spines.right": False,

    "pdf.fonttype": 42,
    "ps.fonttype": 42,

    "hatch.linewidth": 0.6,
    "savefig.dpi": 600,
})


# --------------------------------------------------
# Figure
# --------------------------------------------------

fig, axes = plt.subplots(
    1,
    2,
    figsize=(3.5, 2.10),
)

x = np.arange(len(models))
width = 0.34

panels = [
    (
        first_job_ready,
        "First job ready (s)",
        "(a) Job readiness",
    ),
    (
        proof_delivery_min,
        "Proof delivery (min)",
        "(b) Proof delivery",
    ),
]


# --------------------------------------------------
# Draw grouped bars
# --------------------------------------------------

for j, (ax, panel) in enumerate(zip(axes, panels)):

    data, ylabel, panel_title = panel

    for i, system in enumerate(systems):

        offset = (
            i - (len(systems) - 1) / 2
        ) * width

        values = np.asarray(data[system], dtype=float)

        # Logarithmic bars require a positive baseline.
        bottom = 1.0 if j == 0 else 0.0

        ax.bar(
            x + offset,
            values - bottom,
            bottom=bottom,
            width=width * 0.92,
            color=styles[system]["color"],
            hatch=styles[system]["hatch"],
            edgecolor="#333333",
            linewidth=0.45,
            zorder=3,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(models)

    ax.set_xlim(-0.5, len(models) - 0.5)

    ax.set_ylabel(ylabel, labelpad=4)

    ax.set_axisbelow(True)

    ax.grid(
        axis="y",
        which="major",
        linestyle=":",
        linewidth=0.6,
        alpha=0.65,
    )

    ax.tick_params(
        axis="both",
        length=2.5,
        width=0.7,
        pad=2,
    )

    ax.text(
        0.5,
        -0.24,
        panel_title,
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=8,
    )


# --------------------------------------------------
# Panel (a): logarithmic scale
# --------------------------------------------------

axes[0].set_yscale("log")

axes[0].set_ylim(1, 1000)

axes[0].set_yticks([
    1,
    10,
    100,
    1000,
])

axes[0].yaxis.set_major_formatter(
    ScalarFormatter()
)

axes[0].yaxis.set_minor_locator(
    NullLocator()
)


# --------------------------------------------------
# Panel (b): linear scale
# --------------------------------------------------

axes[1].set_ylim(0, 85)

axes[1].set_yticks([
    0,
    20,
    40,
    60,
    80,
])


# --------------------------------------------------
# Shared legend
# --------------------------------------------------

handles = [
    Patch(
        facecolor=styles[system]["color"],
        hatch=styles[system]["hatch"],
        edgecolor="#333333",
        linewidth=0.45,
        label=system,
    )
    for system in systems
]

fig.legend(
    handles=handles,
    loc="upper center",
    bbox_to_anchor=(0.5, 0.99),
    ncol=2,
    frameon=False,
    handlelength=1.5,
    handletextpad=0.5,
    columnspacing=1.6,
    borderaxespad=0.2,
)


# --------------------------------------------------
# Layout
# --------------------------------------------------

fig.subplots_adjust(
    left=0.19,
    right=0.985,
    bottom=0.25,
    top=0.82,
    wspace=0.65,
)


# --------------------------------------------------
# Export
# --------------------------------------------------

output = Path("figures/evaluation")
output.mkdir(parents=True, exist_ok=True)

for ext in ["pdf", "png"]:

    path = output / f"pipelined_execution.{ext}"

    fig.savefig(
        path,
        dpi=600,
        facecolor="white",
    )

    print(f"Saved: {path}")

plt.close(fig)


# --------------------------------------------------
# Performance statistics
# --------------------------------------------------

for i, model in enumerate(models):

    readiness_speedup = (
        first_job_ready["Batch"][i]
        / first_job_ready["zkServe"][i]
    )

    latency_speedup = (
        proof_delivery["Batch"][i]
        / proof_delivery["zkServe"][i]
    )

    latency_reduction = (
        1
        - proof_delivery["zkServe"][i]
        / proof_delivery["Batch"][i]
    ) * 100

    print(f"\n{model}")

    print(
        f"First-job readiness speedup: "
        f"{readiness_speedup:.2f}x"
    )

    print(
        f"Proof delivery speedup: "
        f"{latency_speedup:.2f}x"
    )

    print(
        f"Proof delivery latency reduction: "
        f"{latency_reduction:.2f}%"
    )
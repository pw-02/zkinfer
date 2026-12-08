#!/usr/bin/env python3

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt


# ---------------------------------------------------------
# Experimental results
# ---------------------------------------------------------

workloads = ["GPT", "ResNet", "Mixed"]
policies = ["RR-FIFO", "RR-LPT", "zkServe"]

# Mean proof delivery latency (seconds)
latency_seconds = {
    "RR-FIFO": [1057.823785625, 3957.12964125, 2338.929374125],
    "RR-LPT":  [1068.937929125, 3817.707587, 2467.420711],
    "zkServe": [737.650893, 2568.254966125, 1257.341374625],
}

# Proof delivery makespan (seconds)
makespan_seconds = {
    "RR-FIFO": [1357.565077, 4287.710226, 2796.590620],
    "RR-LPT":  [1200.951426, 4219.150771, 2825.833596],
    "zkServe": [1213.135865, 4292.364999, 2760.970824],
}

# Convert latency to minutes
latency = {
    policy: np.asarray(values) / 60.0
    for policy, values in latency_seconds.items()
}

# Convert makespan to requests per hour
throughput = {
    policy: 8 * 3600 / np.asarray(values)
    for policy, values in makespan_seconds.items()
}


# ---------------------------------------------------------
# Figure style
# ---------------------------------------------------------

colors = {
    "RR-FIFO": "#B9BDC2",
    "RR-LPT":  "#7399B5",
    "zkServe": "#C19A58",
}

hatches = {
    "RR-FIFO": "",
    "RR-LPT":  "/",
    "zkServe": "",
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.titlesize": 9,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 8,

    "axes.linewidth": 0.8,
    "hatch.linewidth": 0.5,

    "axes.spines.top": False,
    "axes.spines.right": False,

    "pdf.fonttype": 42,
    "ps.fonttype": 42,

    "savefig.dpi": 600,
})


# ---------------------------------------------------------
# Figure
# ---------------------------------------------------------

fig, axes = plt.subplots(
    1, 2,
    figsize=(3.5, 1.95),
)

x = np.arange(len(workloads))
width = 0.24

panels = [
    (
        latency,
        "Mean latency (min)",
        "(a) Request latency",
    ),
    (
        throughput,
        "Throughput (req/h)",
        "(b) Throughput",
    ),
]


# ---------------------------------------------------------
# Grouped bars
# ---------------------------------------------------------

for ax, (data, ylabel, title) in zip(axes, panels):

    for i, policy in enumerate(policies):

        ax.bar(
            x + (i - 1) * width,
            data[policy],
            width=width,
            color=colors[policy],
            hatch=hatches[policy],
            edgecolor="#444444",
            linewidth=0.6,
            label=policy,
            zorder=3,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(workloads)

    ax.set_ylabel(ylabel, labelpad=4)

    # Panel titles above the plots
    ax.set_title(
        title,
        fontsize=9,
        pad=5,
    )

    ax.set_xlim(
        -0.5,
        len(workloads) - 0.5,
    )

    ax.set_axisbelow(True)

    ax.grid(
        axis="y",
        linestyle=":",
        linewidth=0.6,
        color="#D0D0D0",
        alpha=0.8,
    )

    ax.tick_params(
        axis="both",
        length=2.5,
        width=0.7,
        pad=2,
    )


# ---------------------------------------------------------
# Axis limits and ticks
# ---------------------------------------------------------

axes[0].set_ylim(0, 80)
axes[0].set_yticks([0, 20, 40, 60, 80])

axes[1].set_ylim(0, 26)
axes[1].set_yticks([0, 5, 10, 15, 20, 25])


# ---------------------------------------------------------
# Shared legend
# ---------------------------------------------------------

handles, labels = axes[0].get_legend_handles_labels()

fig.legend(
    handles,
    labels,
    loc="upper center",
    bbox_to_anchor=(0.5, 1.0),
    ncol=3,
    frameon=False,
    columnspacing=1.0,
    handlelength=1.4,
    handletextpad=0.4,
    borderaxespad=0.2,
)


# ---------------------------------------------------------
# Layout
# ---------------------------------------------------------

fig.subplots_adjust(
    left=0.15,
    right=0.99,
    bottom=0.14,
    top=0.76,
    wspace=0.60,
)


# ---------------------------------------------------------
# Export
# ---------------------------------------------------------

output = Path("figures/evaluation")
output.mkdir(parents=True, exist_ok=True)

for ext in ["pdf", "png"]:

    path = output / f"scheduling_policy.{ext}"

    fig.savefig(
        path,
        dpi=600,
        facecolor="white",
        bbox_inches="tight",
        pad_inches=0.02,
    )

    print(f"Saved: {path}")

plt.close(fig)
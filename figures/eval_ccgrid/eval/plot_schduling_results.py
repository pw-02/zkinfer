from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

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

latency = {
    policy: np.array(values) / 60
    for policy, values in latency_seconds.items()
}

throughput = {
    policy: 8 * 3600 / np.array(values)
    for policy, values in makespan_seconds.items()
}

# ---------------------------------------------------------
# Figure style
# ---------------------------------------------------------

colors = {
    "RR-FIFO": "#B9BDC1",
    "RR-LPT":  "#7297AD",
    "zkServe": "#C4A15D",
}

hatches = {
    "RR-FIFO": "",
    "RR-LPT":  "/",
    "zkServe": "",
}

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.titlesize": 9,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 8,
    "axes.linewidth": 0.8,
    "hatch.linewidth": 0.5,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# ---------------------------------------------------------
# Plot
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
    ax.set_ylabel(ylabel)
    ax.set_title(title, pad=5)

    ax.set_xlim(-0.5, len(workloads) - 0.5)
    ax.set_ylim(bottom=0)

    ax.grid(
        axis="y",
        linestyle=":",
        linewidth=0.6,
        color="#D0D0D0",
        alpha=0.8,
        zorder=0,
    )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.tick_params(
        axis="both",
        length=2.5,
        width=0.7,
        pad=2,
    )

# Axis limits and ticks
axes[0].set_ylim(0, 80)
axes[0].set_yticks([0, 20, 40, 60, 80])

axes[1].set_ylim(0, 28)
axes[1].set_yticks([0, 5, 10, 15, 20, 25])

# Shared legend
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
)

fig.subplots_adjust(
    left=0.13,
    right=0.99,
    bottom=0.14,
    top=0.76,
    wspace=0.55,
)

# ---------------------------------------------------------
# Save
# ---------------------------------------------------------

output = Path("scheduling_policy.pdf")

fig.savefig(
    output,
    bbox_inches="tight",
    pad_inches=0.02,
)

print(f"Saved figure to {output.resolve()}")

plt.show()

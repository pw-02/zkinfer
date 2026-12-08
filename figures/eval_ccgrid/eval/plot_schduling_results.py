from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

# --------------------------------------------------
# Data
# --------------------------------------------------

models = ["GPT", "ResNet", "Mixed"]

policies = ["RR-FIFO", "RR-LPT", "zkServe"]

# Mean request latency in seconds
latency_seconds = {
    "RR-FIFO": [1057.823785625, 3957.12964125, 2338.929374125],
    "RR-LPT":  [1068.937929125, 3817.707587, 2467.420711],
    "zkServe": [737.650893, 2568.254966125, 1257.341374625],
}

# Proof delivery makespan in seconds
makespan_seconds = {
    "RR-FIFO": [1357.565077, 4287.710226, 2796.590620],
    "RR-LPT":  [1200.951426, 4219.150771, 2825.833596],
    "zkServe": [1213.135865, 4292.364999, 2760.970824],
}

# Convert to minutes
latency = {
    policy: np.array(values) / 60
    for policy, values in latency_seconds.items()
}

# Throughput in requests/hour
throughput = {
    policy: 8 * 3600 / np.array(values)
    for policy, values in makespan_seconds.items()
}

# --------------------------------------------------
# Styling (identical to Figure 8)
# --------------------------------------------------

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.titlesize": 8,
    "axes.titleweight": "normal",
    "axes.linewidth": 0.65,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "hatch.linewidth": 0.5,
})

colors = {
    "RR-FIFO": "#B9BDC2",
    "RR-LPT":  "#7399B5",
    "zkServe": "#C19A58",
}

hatches = {
    "RR-FIFO": "",
    "RR-LPT":  "//",
    "zkServe": "",
}

# --------------------------------------------------
# Figure
# --------------------------------------------------

fig, axes = plt.subplots(
    1, 2,
    figsize=(3.45, 1.85),
)

x = np.arange(len(models))
width = 0.24

panels = [
    (latency, "Mean latency (min)", "(a) Request latency"),
    (throughput, "Throughput (req/h)", "(b) Throughput"),
]

for ax, (data, ylabel, title) in zip(axes, panels):

    for i, policy in enumerate(policies):

        offset = (i - 1) * width

        ax.bar(
            x + offset,
            data[policy],
            width=width,
            label=policy,
            color=colors[policy],
            hatch=hatches[policy],
            edgecolor="#333333",
            linewidth=0.5,
            zorder=3,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.set_ylabel(ylabel)

    ax.set_title(
        title,
        fontsize=8,
        fontweight="normal",
        pad=4,
    )

    ax.set_xlim(-0.5, len(models) - 0.5)
    ax.set_ylim(bottom=0)

    ax.yaxis.set_major_locator(
        MaxNLocator(nbins=4)
    )

    ax.grid(
        axis="y",
        linestyle=":",
        linewidth=0.5,
        alpha=0.5,
        zorder=0,
    )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.tick_params(
        direction="out",
        length=2.5,
        width=0.6,
        pad=2,
    )

# --------------------------------------------------
# Axis formatting
# --------------------------------------------------

axes[0].set_ylim(0, 80)
axes[0].set_yticks([0, 20, 40, 60, 80])

axes[1].set_ylim(0, 26)
axes[1].set_yticks([0, 5, 10, 15, 20, 25])

# --------------------------------------------------
# Shared legend
# --------------------------------------------------

handles, labels = axes[0].get_legend_handles_labels()

fig.legend(
    handles,
    labels,
    loc="upper center",
    bbox_to_anchor=(0.5, 1.0),
    ncol=3,
    frameon=False,
    columnspacing=0.9,
    handlelength=1.4,
    handletextpad=0.4,
)

# --------------------------------------------------
# Layout and export
# --------------------------------------------------

fig.subplots_adjust(
    left=0.15,
    right=0.99,
    bottom=0.15,
    top=0.75,
    wspace=0.60,
)

output = Path("figures/evaluation")
output.mkdir(parents=True, exist_ok=True)

fig.savefig(
    output / "scheduling_policy.pdf",
    bbox_inches="tight",
    pad_inches=0.02,
)

fig.savefig(
    output / "scheduling_policy.png",
    dpi=300,
    bbox_inches="tight",
    pad_inches=0.02,
)

plt.show()
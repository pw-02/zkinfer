import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, StrMethodFormatter

# --------------------------------------------------
# Data
# --------------------------------------------------

models = ["NanoGPT", "ResNet20"]

policies = ["Fixed (1)", "Fixed (2)", "ZkServe"]

latency = {
    "Fixed (1)": [6718.997100625, 16809.65],
    "Fixed (2)": [3439.5773005, 8420.15],
    "ZkServe":   [1034.827092875, 3817.707587],
}

throughput = {
    "Fixed (1)": [4.281306010311309, 1.713],
    "Fixed (2)": [8.359295345466505, 3.419],
    "ZkServe":   [23.32300875834452, 6.826018211521268],
}

# --------------------------------------------------
# Styling
# --------------------------------------------------

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.titlesize": 8,
    "axes.linewidth": 0.65,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "hatch.linewidth": 0.5,
})

colors = {
    "Fixed (1)": "#B9BDC2",
    "Fixed (2)": "#7399B5",
    "ZkServe":   "#C19A58",
}

hatches = {
    "Fixed (1)": "",
    "Fixed (2)": "//",
    "ZkServe":   "",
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
    (latency, "Mean latency (s)", "(a) Request latency"),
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
    ax.set_title(title, pad=4)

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
    )

# Axis formatting
axes[0].set_ylim(0, 18000)
axes[0].set_yticks([0, 5000, 10000, 15000])
axes[0].yaxis.set_major_formatter(
    StrMethodFormatter("{x:,.0f}")
)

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
    columnspacing=1.0,
    handlelength=1.5,
    handletextpad=0.4,
)

# --------------------------------------------------
# Layout and export
# --------------------------------------------------

fig.subplots_adjust(
    left=0.19,
    right=0.99,
    bottom=0.15,
    top=0.75,
    wspace=0.70,
)

fig.savefig(
    "dynamic_concurrency.pdf",
    bbox_inches="tight",
    pad_inches=0.02,
)

fig.savefig(
    "dynamic_concurrency.png",
    dpi=300,
    bbox_inches="tight",
    pad_inches=0.02,
)

plt.show()
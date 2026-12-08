import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from pathlib import Path

# --------------------------------------------------
# Plot configuration
# --------------------------------------------------
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.titlesize": 8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "axes.linewidth": 0.7,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

BLUE = "#7399B5"
GOLD = "#C19A58"

# Categorical x-axis positions
x = np.arange(3)
node_labels = ["1", "2", "4"]
node_counts = np.array([1, 2, 4])  # still used for speedup/efficiency calculations

# --------------------------------------------------
# DUMMY DATA — replace with measured results
# All measurements are in seconds.
# --------------------------------------------------
strong = {
    "EZKL (Partitioned)": [12480, 6780, 3300],
    "zkServe":            [6000, 3240, 1740],
}

weak = {
    "EZKL (Partitioned)": [2100, 2340, 2700],
    "zkServe":            [1080, 1140, 1260],
}

styles = {
    "EZKL (Partitioned)": {
        "color": BLUE,
        "marker": "s",
    },
    "zkServe": {
        "color": GOLD,
        "marker": "o",
    },
}

# --------------------------------------------------
# Create figure
# --------------------------------------------------
fig, axes = plt.subplots(
    1, 2,
    figsize=(3.5, 2.05),
)

panels = [
    (strong, "Makespan (min)", "(a) Strong scaling"),
    (weak, "Mean latency (min)", "(b) Weak scaling"),
]

for ax, (data, ylabel, title) in zip(axes, panels):

    for system, values in data.items():

        values = np.asarray(values, dtype=float) / 60
        style = styles[system]

        ax.plot(
            x,
            values,
            label=system,
            color=style["color"],
            marker=style["marker"],
            markersize=4.2,
            markerfacecolor="white",
            markeredgewidth=1.3,
            linewidth=1.6,
            zorder=3,
        )

    ax.set_ylabel(ylabel)
    ax.set_xticks(x)
    ax.set_xticklabels(node_labels)
    ax.set_xlim(-0.2, 2.2)
    ax.set_ylim(bottom=0)

    ax.yaxis.set_major_locator(MaxNLocator(nbins=4))

    ax.set_axisbelow(True)
    ax.grid(
        axis="y",
        linestyle=":",
        linewidth=0.6,
        alpha=0.65,
    )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.tick_params(
        axis="both",
        length=2.5,
        width=0.7,
        pad=2,
    )

    ax.text(
        0.5, -0.40,
        title,
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=8,
    )

# --------------------------------------------------
# Shared x-axis label and legend
# --------------------------------------------------
fig.supxlabel(
    "Number of prover nodes",
    fontsize=8,
    y=0.13,
)

handles, labels = axes[0].get_legend_handles_labels()

fig.legend(
    handles,
    labels,
    loc="upper center",
    bbox_to_anchor=(0.5, 1.0),
    ncol=2,
    frameon=False,
    handlelength=1.8,
    handletextpad=0.5,
    columnspacing=1.4,
)

fig.subplots_adjust(
    left=0.15,
    right=0.98,
    top=0.83,
    bottom=0.30,
    wspace=0.65,
)

# --------------------------------------------------
# Export
# --------------------------------------------------
output = Path("figures/evaluation/distributed_scaling.pdf")
output.parent.mkdir(parents=True, exist_ok=True)

fig.savefig(
    output,
    bbox_inches="tight",
    pad_inches=0.025,
)

fig.savefig(
    output.with_suffix(".png"),
    bbox_inches="tight",
    pad_inches=0.025,
    dpi=300,
)

# --------------------------------------------------
# Calculate results for paper
# --------------------------------------------------
print("\nStrong scaling")
print("-" * 45)

for system, values in strong.items():
    t = np.asarray(values, dtype=float)

    speedup = t[0] / t
    efficiency = speedup / node_counts * 100

    print(f"\n{system}")

    for n, s, e in zip(node_counts, speedup, efficiency):
        print(
            f"{n} node(s): "
            f"speedup={s:.2f}x, "
            f"efficiency={e:.1f}%"
        )

baseline = np.asarray(strong["EZKL (Partitioned)"])
zkserve = np.asarray(strong["zkServe"])

reduction = (1 - zkserve / baseline) * 100

print("\nMakespan reduction relative to EZKL:")
for n, r in zip(node_counts, reduction):
    print(f"{n} node(s): {r:.1f}%")

print("\nWeak scaling")
print("-" * 45)

for system, values in weak.items():
    t = np.asarray(values, dtype=float)

    latency_change = (t[-1] / t[0] - 1) * 100

    print(
        f"{system}: "
        f"latency change={latency_change:+.1f}%"
    )

print(f"\nSaved figure to {output}")

plt.show()
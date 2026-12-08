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

# --------------------------------------------------
# Categorical x-axis positions
# --------------------------------------------------
node_counts = np.array([1, 2, 4])
x = np.arange(len(node_counts))
node_labels = [str(n) for n in node_counts]

# --------------------------------------------------
# Measured results
# All values are in seconds.
# np.nan denotes measurements not yet available.
# --------------------------------------------------

# Fixed workload: 8 concurrent requests
# Prover nodes: 1, 2, 4
nodes = [1, 2, 4]

# Fixed workload: 8 concurrent requests
# Metric: makespan (seconds)
strong = {
    "EZKL (Partitioned)": [6726.92, 4445.27, 3276.561268],
    "zkServe":            [3213.14, 1913.14, 1525.613864],
}

# Proportional workload: 2, 4, 8 concurrent requests
# Metric: mean request latency (seconds)
weak = {
    "EZKL (Partitioned)": [2476.24, 2576.24, 2676.236872],
    "zkServe":            [917.87, 860.87, 940.869218125],
}

# --------------------------------------------------
# System styles
# --------------------------------------------------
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
# Figure
# --------------------------------------------------
fig, axes = plt.subplots(
    1, 2,
    figsize=(3.5, 2.30),
)

panels = [
    (strong, "Makespan (min)", "(a) Fixed workload"),
    (weak, "Mean latency (min)", "(b) Proportional workload"),
]

for ax, (data, ylabel, panel_title) in zip(axes, panels):

    for system, values in data.items():

        # Convert seconds to minutes
        values = np.asarray(values, dtype=float) / 60
        style = styles[system]

        ax.plot(
            x,
            values,
            label=system,
            color=style["color"],
            marker=style["marker"],
            markersize=4.5,
            markerfacecolor="white",
            markeredgewidth=1.3,
            linewidth=1.6,
            zorder=3,
        )

    # Axis labels and limits
    ax.set_ylabel(ylabel, labelpad=4)

    ax.set_xticks(x)
    ax.set_xticklabels(node_labels)

    ax.set_xlim(-0.2, len(x) - 0.8)
    ax.set_ylim(bottom=0)

    ax.yaxis.set_major_locator(
        MaxNLocator(nbins=4)
    )

    # Horizontal grid
    ax.set_axisbelow(True)
    ax.grid(
        axis="y",
        linestyle=":",
        linewidth=0.6,
        alpha=0.65,
    )

    # Remove unnecessary borders
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.tick_params(
        axis="both",
        length=2.5,
        width=0.7,
        pad=3,
    )

# --------------------------------------------------
# Shared x-axis label
# --------------------------------------------------
fig.supxlabel(
    "Number of prover nodes",
    fontsize=8,
    y=0.17,
)

# --------------------------------------------------
# Panel captions
# --------------------------------------------------
for ax, (_, _, panel_title) in zip(axes, panels):

    pos = ax.get_position()

    # Align captions beneath their respective panels
    ax.text(
        0.5, 0.055,
        panel_title,
        transform=fig.transFigure,
        ha="center",
        va="center",
        fontsize=8,
    )

# --------------------------------------------------
# Shared legend
# --------------------------------------------------
handles, labels = axes[0].get_legend_handles_labels()

fig.legend(
    handles,
    labels,
    loc="upper center",
    bbox_to_anchor=(0.5, 0.99),
    ncol=2,
    frameon=False,
    handlelength=2.0,
    handletextpad=0.5,
    columnspacing=1.5,
    borderaxespad=0.2,
)

# --------------------------------------------------
# Layout
# --------------------------------------------------
fig.subplots_adjust(
    left=0.15,
    right=0.98,
    top=0.84,
    bottom=0.31,
    wspace=0.55,
)

# Position panel captions after adjusting the layout
for ax in axes:
    pos = ax.get_position()

    ax.texts[-1].set_position(
        ((pos.x0 + pos.x1) / 2, 0.055)
    )

# --------------------------------------------------
# Export
# --------------------------------------------------
output = Path(
    "figures/evaluation/distributed_scaling.pdf"
)

output.parent.mkdir(
    parents=True,
    exist_ok=True,
)

fig.savefig(
    output,
    bbox_inches="tight",
    pad_inches=0.025,
)

fig.savefig(
    output.with_suffix(".png"),
    bbox_inches="tight",
    pad_inches=0.025,
    dpi=600,
)

# --------------------------------------------------
# Summary statistics for paper write-up
# --------------------------------------------------
def format_metric(value, fmt, suffix=""):
    if not np.isfinite(value):
        return "N/A"

    return f"{value:{fmt}}{suffix}"


# Strong scaling
print("\nFixed workload (strong scaling)")
print("-" * 45)

for system, values in strong.items():

    t = np.asarray(values, dtype=float)

    speedup = t[0] / t
    efficiency = speedup / node_counts * 100

    print(f"\n{system}")

    for n, time, s, e in zip(
        node_counts, t, speedup, efficiency
    ):
        print(
            f"{n} node(s): "
            f"makespan={format_metric(time / 60, '.2f', ' min')}, "
            f"speedup={format_metric(s, '.2f', 'x')}, "
            f"efficiency={format_metric(e, '.1f', '%')}"
        )

# Relative makespan reduction
baseline = np.asarray(
    strong["EZKL (Partitioned)"],
    dtype=float,
)

zkserve = np.asarray(
    strong["zkServe"],
    dtype=float,
)

reduction = (1 - zkserve / baseline) * 100

print("\nMakespan reduction relative to EZKL:")

for n, r in zip(node_counts, reduction):
    print(
        f"{n} node(s): "
        f"{format_metric(r, '.1f', '%')}"
    )

# Weak scaling
print("\nProportional workload (weak scaling)")
print("-" * 45)

for system, values in weak.items():

    t = np.asarray(values, dtype=float)

    latency_change = (t[-1] / t[0] - 1) * 100

    print(f"\n{system}")

    for n, time in zip(node_counts, t):
        print(
            f"{n} node(s): "
            f"mean latency="
            f"{format_metric(time / 60, '.2f', ' min')}"
        )

    print(
        f"Latency change (1 to 4 nodes): "
        f"{format_metric(latency_change, '+.1f', '%')}"
    )

print(f"\nSaved figure to {output}")

plt.show()


# strong = {
#     "EZKL (Partitioned)": [12480, 6780, 3300],
#     "zkServe":            [6000, 3240, 1740],
# }

# # Proportional workload: 2, 4, 8 concurrent requests
# weak = {
#     "EZKL (Partitioned)": [2100, 2340, 2700],
#     "zkServe":            [1080, 1140, 1260],
# }
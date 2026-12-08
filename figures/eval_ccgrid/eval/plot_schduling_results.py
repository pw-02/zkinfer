from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

# ---------------------------------------------------------
# Experimental results
# ---------------------------------------------------------

workloads = ["NanoGPT", "ResNet20", "Mixed"]
policies = ["RR-FIFO", "RR-LPT", "zkServe"]

latency_seconds = {
    "RR-FIFO": [1057.823785625, 3957.12964125, 2338.929374125],
    "RR-LPT":  [1068.937929125, 3817.707587,   2467.420711],
    "zkServe": [737.650893,     2568.254966125, 1257.341374625],
}

latency_minutes = {
    policy: np.array(values) / 60
    for policy, values in latency_seconds.items()
}

# ---------------------------------------------------------
# Style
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
    "axes.labelsize": 9,
    "axes.titlesize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "axes.linewidth": 0.8,
    "hatch.linewidth": 0.5,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# ---------------------------------------------------------
# Plot
# ---------------------------------------------------------

fig, ax = plt.subplots(figsize=(3.5, 1.85))

x = np.arange(len(workloads))
width = 0.24

for i, policy in enumerate(policies):
    ax.bar(
        x + (i - 1) * width,
        latency_minutes[policy],
        width=width,
        color=colors[policy],
        hatch=hatches[policy],
        edgecolor="#444444",
        linewidth=0.6,
        label=policy,
        zorder=3,
    )

ax.set_ylabel("Mean latency (min)")
ax.set_xticks(x)
ax.set_xticklabels(workloads)

ax.set_ylim(0, 80)
ax.set_yticks(np.arange(0, 81, 20))
ax.set_xlim(-0.55, len(workloads) - 0.45)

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
    length=3,
    width=0.7,
)

# Shared visual style with the other evaluation figures
ax.legend(
    loc="upper center",
    bbox_to_anchor=(0.5, 1.20),
    ncol=3,
    frameon=False,
    columnspacing=1.0,
    handlelength=1.4,
    handletextpad=0.4,
)

fig.subplots_adjust(
    left=0.15,
    right=0.98,
    bottom=0.15,
    top=0.79,
)

# ---------------------------------------------------------
# Save
# ---------------------------------------------------------

output = Path("scheduling_policy_latency.pdf")

fig.savefig(
    output,
    bbox_inches="tight",
    pad_inches=0.02,
)

plt.show()

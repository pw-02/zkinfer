import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

# --------------------------------------------------
# Data
# --------------------------------------------------

models = ["NanoGPT", "ResNet20"]

first_job_start = np.array([
    0.819447,
    1.472813,
])

all_jobs_ready = np.array([
    69.06499871984124,
    45.70059338212013,
])

pipeline_latency = np.array([
    921.686878,
    1851.032798,
])

# Estimated batch execution latency
batch_latency = (
    pipeline_latency
    + all_jobs_ready
    - first_job_start
)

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

BLUE = "#7399B5"
GOLD = "#C19A58"
EDGE = "#333333"

# --------------------------------------------------
# Figure
# --------------------------------------------------

fig, axes = plt.subplots(
    1, 2,
    figsize=(3.45, 1.85),
)

x = np.arange(len(models))
width = 0.32

panels = [
    (
        all_jobs_ready,
        first_job_start,
        "Time (s)",
        "(a) First proof job",
    ),
    (
        batch_latency,
        pipeline_latency,
        "Latency (s)",
        "(b) Request latency",
    ),
]

for ax, (batch, pipeline, ylabel, title) in zip(axes, panels):

    ax.bar(
        x - width / 2,
        batch,
        width=width,
        label="Batch (est.)",
        color=BLUE,
        edgecolor=EDGE,
        linewidth=0.5,
        hatch="//",
        zorder=3,
    )

    ax.bar(
        x + width / 2,
        pipeline,
        width=width,
        label="ZkServe",
        color=GOLD,
        edgecolor=EDGE,
        linewidth=0.5,
        zorder=3,
    )

    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.set_xlim(-0.5, len(models) - 0.5)
    ax.set_ylim(bottom=0)

    ax.set_ylabel(ylabel)
    ax.set_title(title, pad=4)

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

# --------------------------------------------------
# Axis formatting
# --------------------------------------------------

axes[0].set_ylim(0, 80)
axes[0].set_yticks([0, 20, 40, 60, 80])

axes[1].set_ylim(0, 2200)
axes[1].set_yticks([0, 500, 1000, 1500, 2000])

axes[1].yaxis.set_major_formatter(
    FuncFormatter(
        lambda v, _: f"{v / 1000:g}k"
        if v >= 1000 else f"{v:g}"
    )
)

# --------------------------------------------------
# Shared legend
# --------------------------------------------------

handles, labels = axes[0].get_legend_handles_labels()

fig.legend(
    handles,
    labels,
    loc="upper center",
    bbox_to_anchor=(0.5, 1.0),
    ncol=2,
    frameon=False,
    columnspacing=1.5,
    handlelength=1.5,
    handletextpad=0.4,
)

# --------------------------------------------------
# Layout and export
# --------------------------------------------------

fig.subplots_adjust(
    left=0.13,
    right=0.99,
    bottom=0.15,
    top=0.75,
    wspace=0.65,
)

fig.savefig(
    "pipelined_execution.pdf",
    bbox_inches="tight",
    pad_inches=0.02,
)

fig.savefig(
    "pipelined_execution.png",
    dpi=300,
    bbox_inches="tight",
    pad_inches=0.02,
)

plt.show()

# --------------------------------------------------
# Summary statistics
# --------------------------------------------------

for i, model in enumerate(models):

    start_reduction = 100 * (
        1 - first_job_start[i] / all_jobs_ready[i]
    )

    latency_reduction = 100 * (
        1 - pipeline_latency[i] / batch_latency[i]
    )

    print(f"\n{model}")
    print(f"Batch start (est.): {all_jobs_ready[i]:.2f} s")
    print(f"Pipeline start: {first_job_start[i]:.2f} s")
    print(f"Start delay reduction: {start_reduction:.2f}%")
    print(f"Batch latency (est.): {batch_latency[i]:.2f} s")
    print(f"Pipeline latency: {pipeline_latency[i]:.2f} s")
    print(f"Latency reduction: {latency_reduction:.2f}%")
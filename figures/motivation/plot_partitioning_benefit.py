import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, FixedLocator
from pathlib import Path

# Model, monolithic time, partitioned time, monolithic memory, partitioned memory
# data = [
#     ("TinyBERT",       4539.025,  2697.275264, 279.6,  54.59),
#     ("MobileNetV2",   25652.40,  21480.096852, 592.7,  50.27),
#     ("NanoGPT\n(4L)",  8527.58,   3372.340305, 564.97, 11.52),
#     ("NanoGPT\n(10L)",     None,  8066.13,     None,   12.01),
# ]
# Model, monolithic time, partitioned time, monolithic memory, partitioned memory
data = [
    ("TinyBERT",       4539.025,  3569.660475, 279.6,  51.605892),
    ("MobileNetV2",   25652.40,  21174.154709, 592.7,  41.449944),
    ("NanoGPT\n(4L)",  8527.58,   2873.073084, 564.97,  5.699955),
    ("NanoGPT\n(10L)",     None,  8066.13,       None, 12.01),
]
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Linux Libertine", "Libertine", "Times New Roman", "Times"],
    "font.size": 7.5,
    "axes.labelsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "axes.linewidth": .65,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "hatch.linewidth": .35,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

x = np.arange(len(data))
w = .34

styles = [
    (-w/2, "#DCEAF2", "//", "Monolithic"),
    ( w/2, "#F3E5CF", "xx", "Partitioned (serial)"),
]

fig, axes = plt.subplots(2, 1, figsize=(3.35, 2.45), sharex=True)
fig.subplots_adjust(left=.16, right=.985, bottom=.14, top=.87, hspace=.22)


def plot_panel(ax, mono, part, ylabel, log=False):
    bottom = 1 if log else 0

    if log:
        ax.set_yscale("log")
        ax.set_ylim(1, 1200)
        ax.yaxis.set_major_locator(FixedLocator([1, 10, 100, 1000]))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.minorticks_off()
    else:
        ax.set_ylim(0, 34000)
        ax.set_yticks([0, 10000, 20000, 30000])
        ax.yaxis.set_major_formatter(
            FuncFormatter(lambda v, _: f"{v/1000:g}K" if v else "0")
        )

    for vals, (offset, color, hatch, label) in zip([mono, part], styles):
        valid = np.array([v is not None for v in vals])
        xx = x[valid] + offset
        vv = np.array([v for v in vals if v is not None])

        ax.bar(
            xx, vv - bottom, w, bottom=bottom,
            color=color, edgecolor="#292929", linewidth=.65,
            hatch=hatch, label=label, zorder=3
        )

        # Numerical annotations
        for xi, v in zip(xx, vv):
            text = (
                (f"{v:.1f}" if v < 100 else f"{v:.0f}")
                if log else f" {v/1000:.1f}K"
            )

            ax.annotate(
                text, (xi, v), xytext=(0, 2.5),
                textcoords="offset points", ha="center",
                va="bottom", fontsize=7
            )

        # Failed runs
        for i, v in enumerate(vals):
            if v is None:
                ax.text(
                    x[i] + offset, .07, "OOM  ",
                    transform=ax.get_xaxis_transform(),
                    ha="center", va="bottom", fontsize=6.5,
                    fontweight="bold", color="#AB3C3C"
                )

    ax.set_ylabel(ylabel)
    ax.set_xlim(-.55, len(data) - .45)
    ax.grid(axis="y", which="major", linestyle="--",
            linewidth=.4, alpha=.4)
    ax.set_axisbelow(True)
    ax.tick_params(direction="in", length=2.5, width=.65)


# Latency and memory panels
plot_panel(
    axes[0], [d[1] for d in data], [d[2] for d in data],
    "Request latency (s)"
)

plot_panel(
    axes[1], [d[3] for d in data], [d[4] for d in data],
    "Peak memory (GiB)", log=True
)

# Shared model labels
axes[0].tick_params(axis="x", bottom=False, labelbottom=False)
axes[1].set_xticks(x, [d[0] for d in data])
fig.align_ylabels(axes)

# Shared legend
handles, labels = axes[0].get_legend_handles_labels()

fig.legend(
    handles, labels, loc="upper center",
    bbox_to_anchor=(.56, .99),
    ncol=2, frameon=False, columnspacing=1.2,
    handlelength=1.6, handletextpad=.6
)

# Export
output_dir = Path("figures/motivation")
output_dir.mkdir(parents=True, exist_ok=True)

fig.savefig(output_dir / "partitioning_benefits.pdf",
            bbox_inches="tight", pad_inches=.02)

fig.savefig(output_dir / "partitioning_benefits.png",
            dpi=300, bbox_inches="tight", pad_inches=.02)

plt.show()
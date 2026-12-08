
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter

# --------------------------------------------------
# Configuration
# --------------------------------------------------

RUNS = Path("experiments/runs")
OUTPUT = Path("figures")
OUTPUT.mkdir(parents=True, exist_ok=True)

FULL_WIDTH = 7.16
FIGURE_HEIGHT = 1.75

MODELS = {
    "NanoGPT": "nano_gpt_2_layers_32_embd",
    "ResNet20": "resnet20_cifar100",
}

COLORS = {
    "NanoGPT": "#7399B5",
    "ResNet20": "#C19A58",
}

LINESTYLES = {
    "NanoGPT": "-",
    "ResNet20": "--",
}

# Previously reported peak memory measurements.
# Attribute these to the partitioning study.
MONOLITHIC = [375.6, 524.8]
PARTITIONED = [27.8, 19.2]

# --------------------------------------------------
# Paper figure style
# --------------------------------------------------

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans"],
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.titlesize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "axes.linewidth": 0.7,
    "lines.linewidth": 1.5,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.dpi": 300,
})

# --------------------------------------------------
# Load warm profiling measurements
# --------------------------------------------------

def load_profiles(model):
    repetitions = []

    for rep in range(1, 4):
        pattern = f"*_{model}_p1_c1_fifo_warm_{rep}_*"
        runs = sorted(RUNS.glob(pattern))

        if len(runs) != 1:
            raise RuntimeError(
                f"Expected one run for {model}, "
                f"repetition {rep}; found {len(runs)}"
            )

        reports = list(
            runs[0].glob("requests/*/reports/job_report.csv")
        )

        if len(reports) != 1:
            raise RuntimeError(
                f"Expected one job report in {runs[0]}"
            )

        df = pd.read_csv(reports[0])

        df = df.loc[
            df["job_status"] == "COMPLETED",
            [
                "job_name",
                "setup_key",
                "job_runtime(s)",
                "max_process_memory(GB)",
            ],
        ].copy()

        df["repetition"] = rep
        repetitions.append(df)

    df = pd.concat(repetitions, ignore_index=True)

    grouped = df.groupby(
        ["job_name", "setup_key"]
    )

    # Ensure each partition appears in all three repetitions.
    counts = grouped["repetition"].nunique()

    if not counts.eq(3).all():
        raise RuntimeError(
            f"Inconsistent partition identities for {model}"
        )

    return grouped[
        ["job_runtime(s)", "max_process_memory(GB)"]
    ].mean().reset_index()


profiles = {
    label: load_profiles(model)
    for label, model in MODELS.items()
}

# --------------------------------------------------
# Plotting helpers
# --------------------------------------------------

def format_log_tick(value, _):
    return f"{value:g}"


def plot_ecdf(ax, values, label, color, linestyle):
    values = np.sort(np.asarray(values, dtype=float))

    if len(values) == 0 or not np.all(np.isfinite(values)):
        raise ValueError(f"Invalid measurements: {label}")

    if np.any(values <= 0):
        raise ValueError(
            f"Non-positive measurements: {label}"
        )

    probabilities = (
        np.arange(1, len(values) + 1) / len(values)
    )

    # Include the initial zero-probability point.
    x = np.r_[values[0], values]
    y = np.r_[0.0, probabilities]

    ax.step(
        x,
        y,
        where="post",
        label=label,
        color=color,
        linestyle=linestyle,
    )


def style_cdf(ax, xlabel):
    ax.set_xscale("log")
    ax.set_xlabel(xlabel, labelpad=2)
    ax.set_ylabel("CDF", labelpad=2)

    ax.set_ylim(0, 1.02)
    ax.set_yticks([0, 0.5, 1.0])

    ax.xaxis.set_major_formatter(
        FuncFormatter(format_log_tick)
    )

    ax.yaxis.set_major_formatter(
        FuncFormatter(format_log_tick)
    )

    ax.tick_params(
        axis="both",
        length=2.5,
        pad=2,
    )

    ax.grid(
        axis="both",
        which="major",
        linestyle="--",
        linewidth=0.5,
        alpha=0.3,
    )

    ax.set_axisbelow(True)


# --------------------------------------------------
# Create compact three-panel figure
# --------------------------------------------------

fig, axes = plt.subplots(
    1,
    3,
    figsize=(FULL_WIDTH, FIGURE_HEIGHT),
)

# --------------------------------------------------
# (a) Monolithic vs partitioned peak memory
# --------------------------------------------------

ax = axes[0]

x = np.arange(len(MODELS))
width = 0.33

bars_mono = ax.bar(
    x - width / 2,
    MONOLITHIC,
    width,
    label="Monolithic",
    color="#B9C9D3",
    edgecolor="#505050",
    linewidth=0.6,
    hatch="///",
    bottom=0,
)

bars_part = ax.bar(
    x + width / 2,
    PARTITIONED,
    width,
    label="Partitioned",
    color="#E0CBA7",
    edgecolor="#505050",
    linewidth=0.6,
    hatch="xx",
    bottom=0,
)

ax.set_yscale("log")
ax.set_ylim(1, 1100)
ax.set_yticks([1, 10, 100, 1000])

ax.yaxis.set_major_formatter(
    FuncFormatter(format_log_tick)
)

ax.set_ylabel("Peak memory (GiB)", labelpad=2)

ax.set_xticks(x)
ax.set_xticklabels(list(MODELS))

ax.grid(
    axis="y",
    which="major",
    linestyle="--",
    linewidth=0.5,
    alpha=0.3,
)

ax.set_axisbelow(True)

for bars in [bars_mono, bars_part]:
    for bar in bars:
        height = bar.get_height()

        ax.text(
            bar.get_x() + bar.get_width() / 2,
            height * 1.12,
            f"{height:.1f}",
            ha="center",
            va="bottom",
            fontsize=6.5,
        )

# Optional reference memory budget.
# ax.axhline(
#     64,
#     color="gray",
#     linestyle=":",
#     linewidth=0.8,
# )

ax.legend(
    loc="lower center",
    bbox_to_anchor=(0.5, 1.02),
    ncol=2,
    frameon=False,
    columnspacing=0.8,
    handlelength=1.5,
    borderaxespad=0.1,
)

# --------------------------------------------------
# (b) Proof-job execution time
# --------------------------------------------------

ax = axes[1]

for label, df in profiles.items():
    plot_ecdf(
        ax,
        df["job_runtime(s)"],
        label,
        COLORS[label],
        LINESTYLES[label],
    )

style_cdf(ax, "Job execution time (s)")

ax.set_xlim(1, 110)
ax.set_xticks([1, 10, 100])

# --------------------------------------------------
# (c) Proof-job peak memory
# --------------------------------------------------

ax = axes[2]

for label, df in profiles.items():
    plot_ecdf(
        ax,
        df["max_process_memory(GB)"],
        label,
        COLORS[label],
        LINESTYLES[label],
    )

style_cdf(ax, "Job peak memory (GiB)")

ax.set_xlim(0.05, 50)
ax.set_xticks([0.1, 1, 10])

# --------------------------------------------------
# Shared legend for CDF panels
# --------------------------------------------------

handles, labels = axes[1].get_legend_handles_labels()

fig.legend(
    handles,
    labels,
    loc="upper center",
    bbox_to_anchor=(0.685, 0.99),
    ncol=2,
    frameon=False,
    columnspacing=1.5,
    handlelength=2.5,
    borderaxespad=0.1,
)

# --------------------------------------------------
# Compact panel captions
# --------------------------------------------------

panel_labels = [
    "(a) Benefits of partitioning",
    "(b) Runtime heterogeneity",
    "(c) Memory heterogeneity",
]

for ax, label in zip(axes, panel_labels):

    ax.text(
        0.5,
        -0.46,
        label,
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=8,
    )

    ax.tick_params(
        axis="both",
        length=2.5,
        pad=2,
    )

    ax.xaxis.labelpad = 2
    ax.yaxis.labelpad = 2

fig.subplots_adjust(
    left=0.075,
    right=0.985,
    bottom=0.33,
    top=0.82,
    wspace=0.40,
)

# --------------------------------------------------
# Save publication-ready outputs
# --------------------------------------------------

for extension in ["pdf", "png", "svg"]:

    path = OUTPUT / f"resource_heterogeneity.{extension}"

    fig.savefig(
        path,
        bbox_inches="tight",
        pad_inches=0.02,
    )

    print(f"Saved: {path}")

# --------------------------------------------------
# Print statistics for the paper
# --------------------------------------------------

for label, df in profiles.items():

    print(f"\n{'=' * 45}")
    print(f"{label}: {len(df)} proof jobs")
    print(f"{'=' * 45}")

    for metric in [
        "job_runtime(s)",
        "max_process_memory(GB)",
    ]:

        values = df[metric]

        print(f"\n{metric}")
        print(f"  Min:     {values.min():.3f}")
        print(f"  Median:  {values.median():.3f}")
        print(f"  Mean:    {values.mean():.3f}")
        print(f"  P90:     {values.quantile(0.90):.3f}")
        print(f"  Max:     {values.max():.3f}")
        print(
            f"  Max/min: "
            f"{values.max() / values.min():.2f}x"
        )
        print(
            f"  Max/avg: "
            f"{values.max() / values.mean():.2f}x"
        )

    # Contribution of the longest approximately 10%
    # of proof jobs to cumulative execution time.
    runtime = df["job_runtime(s)"]
    top_count = int(np.ceil(len(runtime) * 0.10))

    top_share = (
        runtime.nlargest(top_count).sum()
        / runtime.sum()
    )

    print(
        f"\nLongest {top_count} jobs "
        f"({100 * top_count / len(runtime):.1f}% of jobs)"
    )

    print(
        f"  Share of cumulative execution time: "
        f"{100 * top_share:.2f}%"
    )

plt.show()

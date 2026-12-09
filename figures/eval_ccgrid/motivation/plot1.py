from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter, NullLocator

# --------------------------------------------------
# Configuration
# --------------------------------------------------

RUNS = Path("experiments/runs")
OUTPUT = Path("figures")
OUTPUT.mkdir(parents=True, exist_ok=True)

# Model identifier, profiling date, repetitions, job count
MODELS = {
    "NanoGPT":     ("nano_gpt_2_layers_32_embd", "2026-11-29", 3, 95),
    "ResNet20":    ("resnet20_cifar100", "2026-11-30", 3, 52),
    "MobileNetV1": ("mobilenetv1_cifar10", "2026-12-05", 1, 57),
}

COLORS = {
    "NanoGPT": "#7399B5",
    "ResNet20": "#C19A58",
    "MobileNetV1": "#648F79",
}

LINESTYLES = {
    "NanoGPT": "-",
    "ResNet20": "--",
    "MobileNetV1": "-.",
}

MONOLITHIC = np.array([375.60, 524.80, 260.84])
PARTITIONED = np.array([27.79, 18.27, 19.63])

TIME = "job_runtime(s)"
MEMORY = "max_process_memory(GB)"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.titlesize": 8,
    "axes.linewidth": 0.65,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "lines.linewidth": 1.5,
    "hatch.linewidth": 0.5,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.dpi": 300,
})

# --------------------------------------------------
# Load profiling measurements
# --------------------------------------------------

def load_profiles(label, model, date, reps, jobs):
    frames = []

    for rep in range(1, reps + 1):
        pattern = f"{date}_*_{model}_p1_c1_fifo_warm_{rep}_*"
        runs = sorted(RUNS.glob(pattern))

        if len(runs) != 1:
            raise RuntimeError(f"{label}, rep {rep}: found {len(runs)} runs")

        reports = list(runs[0].glob("requests/*/reports/job_report.csv"))
        if len(reports) != 1:
            raise RuntimeError(f"Expected one job report in {runs[0]}")

        df = pd.read_csv(reports[0])
        df = df.loc[df["job_status"] == "COMPLETED",
                    ["job_name", "setup_key", TIME, MEMORY]].copy()

        if len(df) != jobs:
            raise RuntimeError(f"{label}: expected {jobs} jobs, found {len(df)}")

        df["repetition"] = rep
        frames.append(df)

    grouped = pd.concat(frames).groupby(["job_name", "setup_key"])

    if not grouped["repetition"].nunique().eq(reps).all():
        raise RuntimeError(f"Inconsistent partition identities: {label}")

    return grouped[[TIME, MEMORY]].mean().reset_index()


profiles = {
    label: load_profiles(label, *config)
    for label, config in MODELS.items()
}

# --------------------------------------------------
# Plotting helpers
# --------------------------------------------------

formatter = FuncFormatter(lambda v, _: f"{v:g}")


def plot_ecdf(ax, values, label):
    values = np.sort(np.asarray(values, dtype=float))

    if not len(values) or not np.all(np.isfinite(values)) or np.any(values <= 0):
        raise ValueError(f"Invalid measurements: {label}")

    y = np.arange(1, len(values) + 1) / len(values)

    ax.step(np.r_[values[0], values], np.r_[0, y],
            where="post", label=label,
            color=COLORS[label], linestyle=LINESTYLES[label])


def style_axis(ax):
    ax.set_axisbelow(True)
    ax.grid(axis="y", linestyle=":", linewidth=0.5, alpha=0.5)
    ax.tick_params(direction="out", length=2.5, width=0.6, pad=2)


# --------------------------------------------------
# Figure
# --------------------------------------------------

fig, axes = plt.subplots(1, 3, figsize=(7.16, 1.85))

# (a) Peak memory comparison

ax = axes[0]
x = np.arange(len(MODELS))
width = 0.33

ax.bar(x - width / 2, MONOLITHIC - 1, width, bottom=1,
       label="Monolithic", color="#7399B5", hatch="//",
       edgecolor="#333333", linewidth=0.5, zorder=3)

ax.bar(x + width / 2, PARTITIONED - 1, width, bottom=1,
       label="Partitioned", color="#C19A58",
       edgecolor="#333333", linewidth=0.5, zorder=3)

ax.set_yscale("log")
ax.set_ylim(1, 1000)
ax.set_yticks([1, 10, 100, 1000])
ax.yaxis.set_major_formatter(formatter)
ax.yaxis.set_minor_locator(NullLocator())

ax.set_ylabel("Peak memory (GiB)", labelpad=2)
ax.set_xticks(x)
ax.set_xticklabels(["NanoGPT", "ResNet20", "MobileNetV1"])
ax.set_xlim(-0.5, len(MODELS) - 0.5)

style_axis(ax)

ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02),
          ncol=2, frameon=False, columnspacing=0.8,
          handlelength=1.4, handletextpad=0.4)

# (b) Runtime and (c) memory heterogeneity

panels = [
    (TIME, "Job execution time (s)", [1, 10, 100], (1, 110)),
    (MEMORY, "Job peak memory (GiB)", [0.1, 1, 10], (0.05, 50)),
]

for ax, (metric, xlabel, ticks, limits) in zip(axes[1:], panels):

    for label, df in profiles.items():
        plot_ecdf(ax, df[metric], label)

    minimum = min(df[metric].min() for df in profiles.values())
    maximum = max(df[metric].max() for df in profiles.values())

    ax.set_xscale("log")
    ax.set_xticks(ticks)
    ax.set_xlim(min(limits[0], minimum * 0.9),
                max(limits[1], maximum * 1.1))

    ax.set_ylim(0, 1.02)
    ax.set_yticks([0, 0.5, 1])
    ax.set_xlabel(xlabel, labelpad=2)
    ax.set_ylabel("CDF", labelpad=2)

    ax.xaxis.set_major_formatter(formatter)
    ax.yaxis.set_major_formatter(formatter)
    ax.xaxis.set_minor_locator(NullLocator())

    style_axis(ax)
    ax.grid(axis="x", linestyle=":", linewidth=0.5, alpha=0.4)

# --------------------------------------------------
# Legends and panel labels
# --------------------------------------------------

handles, labels = axes[1].get_legend_handles_labels()

fig.legend(handles, labels, loc="upper center",
           bbox_to_anchor=(0.685, 0.99), ncol=3,
           frameon=False, columnspacing=1.0,
           handlelength=2.0, handletextpad=0.4)

panel_labels = [
    "(a) Benefits of partitioning",
    "(b) Runtime heterogeneity",
    "(c) Memory heterogeneity",
]

for ax, label in zip(axes, panel_labels):
    ax.text(0.5, -0.46, label, transform=ax.transAxes,
            ha="center", va="top", fontsize=8)

fig.subplots_adjust(left=0.075, right=0.985, bottom=0.33,
                    top=0.82, wspace=0.40)

# --------------------------------------------------
# Save
# --------------------------------------------------

for ext in ["pdf", "png", "svg"]:
    path = OUTPUT / f"resource_heterogeneity.{ext}"
    fig.savefig(path, bbox_inches="tight", pad_inches=0.02)
    print(f"Saved: {path}")

# --------------------------------------------------
# Statistics for the paper
# --------------------------------------------------

for i, (label, df) in enumerate(profiles.items()):
    print(f"\n{label}: {len(df)} proof jobs")
    print(f"Memory reduction: {MONOLITHIC[i] / PARTITIONED[i]:.2f}x")

    for metric in [TIME, MEMORY]:
        v = df[metric]
        print(f"{metric}:")
        print(f"  Min={v.min():.3f}, Max={v.max():.3f}")
        print(f"  Mean={v.mean():.3f}, Median={v.median():.3f}")
        print(f"  P90={v.quantile(0.9):.3f}, Max/min={v.max()/v.min():.2f}x")

    runtime = df[TIME]
    n = int(np.ceil(len(runtime) * 0.1))
    share = runtime.nlargest(n).sum() / runtime.sum()

    print(f"Longest {n} jobs: {100 * share:.2f}% of execution time")

plt.show()
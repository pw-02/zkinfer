
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ==================================================
# Configuration
# ==================================================

RUNS = Path("experiments/runs")
OUTPUT = Path("figures")
OUTPUT.mkdir(parents=True, exist_ok=True)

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

COLUMN_WIDTH = 3.45
FIGURE_HEIGHT = 1.65

RUNTIME = "job_runtime(s)"
MEMORY = "max_process_memory(GB)"
IDENTITY = ["job_name", "setup_key"]

# ==================================================
# Publication style
# ==================================================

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
    "lines.linewidth": 1.4,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "savefig.dpi": 300,
})

# ==================================================
# Load profiling data
# ==================================================

def load_repetition(model, repetition):

    pattern = (
        f"*_{model}_p1_c1_fifo_warm_{repetition}_*"
    )

    runs = sorted(RUNS.glob(pattern))

    if len(runs) != 1:
        raise RuntimeError(
            f"Expected one run matching {pattern}, "
            f"found {len(runs)}"
        )

    reports = list(
        runs[0].glob(
            "requests/*/reports/job_report.csv"
        )
    )

    if len(reports) != 1:
        raise RuntimeError(
            f"Expected one job report in {runs[0]}"
        )

    df = pd.read_csv(reports[0])

    if not df["job_status"].eq("COMPLETED").all():
        raise RuntimeError(
            f"Incomplete jobs in {reports[0]}"
        )

    df = df[IDENTITY + [RUNTIME, MEMORY]].copy()

    if df[IDENTITY].isna().any().any():
        raise RuntimeError("Missing job identity")

    if df.duplicated(IDENTITY).any():
        raise RuntimeError("Duplicate job identity")

    values = df[[RUNTIME, MEMORY]].to_numpy(
        dtype=float
    )

    if not np.isfinite(values).all():
        raise RuntimeError("Invalid profiling values")

    if np.any(values <= 0):
        raise RuntimeError("Non-positive measurements")

    return df


# ==================================================
# Calculate prediction errors
# ==================================================

def calculate_errors(model):

    predicted = load_repetition(model, 1).rename(
        columns={
            RUNTIME: "predicted_runtime",
            MEMORY: "predicted_memory",
        }
    )

    comparisons = []

    for repetition in [2, 3]:

        observed = load_repetition(
            model, repetition
        ).rename(columns={
            RUNTIME: "observed_runtime",
            MEMORY: "observed_memory",
        })

        df = predicted.merge(
            observed,
            on=IDENTITY,
            how="outer",
            validate="one_to_one",
            indicator=True,
        )

        if not df["_merge"].eq("both").all():
            raise RuntimeError(
                f"Partition mismatch for {model}, "
                f"repetition {repetition}"
            )

        df = df.drop(columns="_merge")
        df["repetition"] = repetition

        # Absolute relative execution-time error (%).
        df["runtime_error_pct"] = (
            100
            * (
                df["observed_runtime"]
                - df["predicted_runtime"]
            ).abs()
            / df["predicted_runtime"]
        )

        # Signed memory error (GiB).
        # Positive values indicate underestimation.
        df["memory_error_gib"] = (
            df["observed_memory"]
            - df["predicted_memory"]
        )

        # Absolute memory error (GiB).
        df["memory_abs_error_gib"] = (
            df["memory_error_gib"].abs()
        )

        # Absolute relative memory error (%).
        df["memory_error_pct"] = (
            100
            * df["memory_abs_error_gib"]
            / df["predicted_memory"]
        )

        comparisons.append(df)

    return pd.concat(
        comparisons,
        ignore_index=True
    )


errors = {
    label: calculate_errors(model)
    for label, model in MODELS.items()
}

# ==================================================
# ECDF helper
# ==================================================

def plot_ecdf(ax, values, label, xmax):

    values = np.sort(
        np.asarray(values, dtype=float)
    )

    if len(values) == 0:
        raise ValueError("Empty measurements")

    if not np.isfinite(values).all():
        raise ValueError("Invalid measurements")

    probabilities = (
        np.arange(1, len(values) + 1)
        / len(values)
    )

    ax.step(
        np.r_[0, values, xmax],
        np.r_[0, probabilities, 1],
        where="post",
        color=COLORS[label],
        linestyle=LINESTYLES[label],
        label=label,
    )


# ==================================================
# Create compact two-panel figure
# ==================================================

fig, axes = plt.subplots(
    1,
    2,
    figsize=(COLUMN_WIDTH, FIGURE_HEIGHT),
    sharey=True,
)

panels = [
    {
        "metric": "runtime_error_pct",
        "title": "(a) Execution time",
    },
    {
        "metric": "memory_error_pct",
        "title": "(b) Peak memory",
    },
]

for ax, panel in zip(axes, panels):

    metric = panel["metric"]

    # Retain the complete error distribution.
    maximum = max(
        df[metric].max()
        for df in errors.values()
    )

    tick_step = 10 if maximum <= 30 else 25
    xmax = max(
        tick_step,
        np.ceil(maximum / tick_step) * tick_step
    )

    for label, df in errors.items():

        plot_ecdf(
            ax,
            df[metric],
            label,
            xmax,
        )

    ax.set_xlim(0, xmax)
    ax.set_ylim(0, 1.02)

    ax.set_xticks(
        np.arange(0, xmax + 1, tick_step)
    )

    ax.set_yticks([0, 0.5, 1.0])

    ax.set_xlabel(
        "Relative error (%)",
        labelpad=2,
    )

    ax.tick_params(
        axis="both",
        length=2.5,
        pad=2,
    )

    ax.grid(
        axis="both",
        linestyle="--",
        linewidth=0.5,
        alpha=0.3,
    )

    ax.set_axisbelow(True)

    # Compact panel captions.
    ax.text(
        0.5,
        -0.49,
        panel["title"],
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=8,
    )

axes[0].set_ylabel("CDF", labelpad=2)

# ==================================================
# Shared legend
# ==================================================

handles, labels = axes[0].get_legend_handles_labels()

fig.legend(
    handles,
    labels,
    loc="upper center",
    bbox_to_anchor=(0.5, 1.0),
    ncol=2,
    frameon=False,
    columnspacing=1.5,
    handlelength=2.2,
    borderaxespad=0.1,
)

fig.subplots_adjust(
    left=0.115,
    right=0.98,
    bottom=0.34,
    top=0.82,
    wspace=0.22,
)

# ==================================================
# Save figure
# ==================================================

for extension in ["pdf", "png", "svg"]:

    path = (
        OUTPUT
        / f"resource_predictability.{extension}"
    )

    fig.savefig(
        path,
        bbox_inches="tight",
        pad_inches=0.02,
    )

    print(f"Saved: {path}")

# ==================================================
# Save prediction errors
# ==================================================

combined = pd.concat([
    df.assign(model=label)
    for label, df in errors.items()
], ignore_index=True)

combined.to_csv(
    OUTPUT / "resource_prediction_errors.csv",
    index=False,
)

# ==================================================
# Statistics for accompanying prose
# ==================================================

for label, df in errors.items():

    print(f"\n{'=' * 45}")
    print(label)
    print(f"{'=' * 45}")
    print(f"Comparisons: {len(df)}")

    for metric, title in [
        ("runtime_error_pct", "Runtime error (%)"),
        ("memory_error_pct", "Memory error (%)"),
        ("memory_abs_error_gib", "Memory error (GiB)"),
    ]:

        values = df[metric]

        print(f"\n{title}")
        print(f"  Mean:   {values.mean():.3f}")
        print(f"  Median: {values.median():.3f}")
        print(f"  P90:    {values.quantile(0.90):.3f}")
        print(f"  P95:    {values.quantile(0.95):.3f}")
        print(f"  Max:    {values.max():.3f}")

    memory = df["memory_error_gib"]

    print("\nMemory underestimation")

    for threshold in [0.5, 1, 2, 4]:

        count = (memory > threshold).sum()
        share = 100 * count / len(memory)

        print(
            f"  > {threshold:.1f} GiB: "
            f"{count}/{len(memory)} "
            f"({share:.2f}%)"
        )

    print(
        f"  Within estimate + 1 GiB: "
        f"{100 * (memory <= 1).mean():.2f}%"
    )

    print(
        f"  Maximum underestimation: "
        f"{max(0, memory.max()):.3f} GiB"
    )

plt.show()

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch


# --------------------------------------------------
# Arguments
# --------------------------------------------------
parser = argparse.ArgumentParser()
parser.add_argument("--csv", required=True)
parser.add_argument(
    "--output",
    default="pipelined_execution.pdf",
)
args = parser.parse_args()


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
    "hatch.linewidth": 0.5,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

COLORS = {
    "batch": "#7399B5",
    "streaming": "#C19A58",
}

HATCHES = {
    "batch": "//",
    "streaming": "",
}

LABELS = {
    "batch": "Batch",
    "streaming": "zkServe",
}

MODES = ["batch", "streaming"]

MODEL_ORDER = ["GPT", "ResNet", "MobileNet"]


# --------------------------------------------------
# Load measured results
# --------------------------------------------------
df = pd.read_csv(args.csv)

models = [
    m for m in MODEL_ORDER
    if m in df["model"].unique()
]

if not models:
    raise ValueError("No supported workloads found")

for model in models:
    for mode in MODES:
        subset = df[
            (df["model"] == model)
            & (df["dispatch"] == mode)
        ]

        if subset.empty:
            raise ValueError(
                f"Missing results: {model}, {mode}"
            )

df["proof_delivery_latency_min"] = (
    df["proof_delivery_latency_s"] / 60
)


# --------------------------------------------------
# Figure
# --------------------------------------------------
fig, axes = plt.subplots(
    1, 2,
    figsize=(3.5, 1.95),
)

x = np.arange(len(models))
width = 0.32


def plot_panel(ax, metric, ylabel, panel_label):

    for i, mode in enumerate(MODES):

        subset = df[df["dispatch"] == mode]

        grouped = (
            subset.groupby("model")[metric]
            .agg(["mean", "std", "count"])
            .reindex(models)
        )

        means = grouped["mean"].to_numpy()
        stds = grouped["std"].fillna(0).to_numpy()

        offset = (i - 0.5) * width

        ax.bar(
            x + offset,
            means,
            width=width,
            color=COLORS[mode],
            hatch=HATCHES[mode],
            edgecolor="black",
            linewidth=0.6,
            zorder=3,
            yerr=stds if np.any(
                grouped["count"] > 1
            ) else None,
            error_kw={
                "elinewidth": 0.7,
                "capsize": 2,
                "capthick": 0.7,
            },
        )

    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.set_ylabel(ylabel)
    ax.set_ylim(bottom=0)

    ax.set_axisbelow(True)
    ax.grid(
        axis="y",
        linestyle=":",
        linewidth=0.6,
        alpha=0.7,
    )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.tick_params(
        axis="both",
        length=2.5,
        width=0.6,
        pad=2,
    )

    ax.text(
        0.5, -0.27,
        panel_label,
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=8,
    )


# --------------------------------------------------
# Panel (a): First job readiness
# --------------------------------------------------
plot_panel(
    axes[0],
    metric="first_job_ready_s",
    ylabel="Time (s)",
    panel_label="(a) First job readiness",
)


# --------------------------------------------------
# Panel (b): Request proof-delivery latency
# --------------------------------------------------
plot_panel(
    axes[1],
    metric="proof_delivery_latency_min",
    ylabel="Latency (min)",
    panel_label="(b) Proof delivery",
)


# --------------------------------------------------
# Shared legend
# --------------------------------------------------
handles = [
    Patch(
        facecolor=COLORS[mode],
        edgecolor="black",
        linewidth=0.6,
        hatch=HATCHES[mode],
        label=LABELS[mode],
    )
    for mode in MODES
]

fig.legend(
    handles=handles,
    loc="upper center",
    bbox_to_anchor=(0.5, 1.0),
    ncol=2,
    frameon=False,
    handlelength=1.7,
    handletextpad=0.5,
    columnspacing=1.5,
)


# --------------------------------------------------
# Layout and export
# --------------------------------------------------
fig.subplots_adjust(
    left=0.14,
    right=0.98,
    bottom=0.25,
    top=0.82,
    wspace=0.48,
)

output = Path(args.output)
output.parent.mkdir(parents=True, exist_ok=True)

fig.savefig(
    output,
    bbox_inches="tight",
    pad_inches=0.025,
    dpi=300,
)

print(f"Saved figure to {output}")


# --------------------------------------------------
# Print results for paper prose
# --------------------------------------------------
print("\nPipelined execution improvements")
print("-" * 55)

for model in models:

    batch = df[
        (df["model"] == model)
        & (df["dispatch"] == "batch")
    ]

    streaming = df[
        (df["model"] == model)
        & (df["dispatch"] == "streaming")
    ]

    b_ready = batch["first_job_ready_s"].mean()
    s_ready = streaming["first_job_ready_s"].mean()

    b_latency = batch[
        "proof_delivery_latency_s"
    ].mean()

    s_latency = streaming[
        "proof_delivery_latency_s"
    ].mean()

    ready_reduction = (
        100 * (1 - s_ready / b_ready)
    )

    latency_reduction = (
        100 * (1 - s_latency / b_latency)
    )

    print(f"\n{model}")
    print(
        f"  First job ready: "
        f"{b_ready:.2f} -> {s_ready:.2f} s"
    )
    print(
        f"  Readiness reduction: "
        f"{ready_reduction:.2f}%"
    )
    print(
        f"  Proof delivery: "
        f"{b_latency:.2f} -> {s_latency:.2f} s"
    )
    print(
        f"  Latency reduction: "
        f"{latency_reduction:.2f}%"
    )
    print(
        f"  Absolute saving: "
        f"{b_latency - s_latency:.2f} s"
    )

plt.show()

'''
RESULTS=$(ls -t experiments/config/ablations/execution_*/results.csv | head -1)

python plot_pipelined_execution.py \
    --csv "$RESULTS" \
    --output figures/eval_ccgrid/figures/pipelined_execution.pdf


'''

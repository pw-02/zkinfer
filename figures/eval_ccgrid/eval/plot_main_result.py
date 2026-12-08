#!/usr/bin/env python3
"""Four-node serving performance comparison.

Requires numpy and matplotlib.

Run:
    python plot_serving_performance.py --output figures

Each measurement is:
    (mean proof-delivery latency in seconds,
     proof-delivery makespan in seconds,
     completed requests)

None indicates an unmeasured configuration.
OOM, FAIL and TIMEOUT indicate observed unsuccessful configurations.
INFEAS denotes profiled memory infeasibility, not an observed OOM.
Lists of tuples represent repeated experiments.

Only compare matching four-prover, warm-cache experiments.
"""

from pathlib import Path
import argparse

import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator


# --------------------------------------------------
# Experimental configuration
# --------------------------------------------------

MODELS = [
    "NanoGPT",
    "ResNet20",
    "MobileNetV1",
]

SYSTEMS = [
    "EZKL",
    "EZKL (Partitioned)",
    "zkServe",
]

BURSTS = [1, 2, 4, 8]


# --------------------------------------------------
# Measured results
# All timings are in seconds.
# --------------------------------------------------

DATA = {
    'NanoGPT': {
        "EZKL": ["OOM"] * 4,

        'EZKL (Partitioned)': [
            (704.117844, 704.117844, 1),
            (913.766179, 1080.635843, 2),
            (1437.760220, 1798.530033, 4),
            (2676.236872, 3276.561268, 8),
        ],

        'zkServe': [
            (329.685832, 329.685832, 1),
            (423.537605, 502.711948, 2),
            (599.252285, 839.363314, 4),
            (940.869218125, 1525.613864, 8),
        ],
    },

    'ResNet20': {
        "EZKL": ["OOM"] * 4,

        'EZKL (Partitioned)': [
            (1033.2322, 1033.2322, 1),
            (1888.686536, 1939.772106, 2),
            (3584.4982775, 3733.283899, 4),
            (6981.25660975, 7275.294332, 8),
        ],

        'zkServe': [
            (437.470816, 437.470816, 1),
            (642.3678795, 820.182614, 2),
            None,
            None,
        ],
    },

    'MobileNetV1': {
       "EZKL": ["OOM"] * 4,

        'EZKL (Partitioned)': [
            (1370.745943, 1370.745943, 1),
            None,
            None,
            None,
        ],

        'zkServe': [
            None,
            None,
            None,
            None,
        ],
    },
}


# --------------------------------------------------
# Plot configuration
# --------------------------------------------------

GREY = "#858585"
BLUE = "#7399B5"
GOLD = "#C19A58"

STYLE = {
    "EZKL": {
        "color": GREY,
        "hatch": "///",
    },
    "EZKL (Partitioned)": {
        "color": BLUE,
        "hatch": "",
    },
    "zkServe": {
        "color": GOLD,
        "hatch": "",
    },
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.titlesize": 8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,

    "axes.linewidth": 0.7,
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,

    "axes.spines.top": False,
    "axes.spines.right": False,

    "pdf.fonttype": 42,
    "ps.fonttype": 42,

    "hatch.linewidth": 0.6,
    "savefig.dpi": 600,
})


# --------------------------------------------------
# Measurement processing
# --------------------------------------------------

def stats(cell, metric, burst):

    if cell is None:
        return np.nan, 0.0, "N/M"

    if isinstance(cell, str):

        valid_statuses = (
            "OOM",
            "FAIL",
            "TIMEOUT",
            "N/M",
            "INFEAS",
        )

        if cell not in valid_statuses:
            raise ValueError(f"Unknown status: {cell}")

        return np.nan, 0.0, cell

    trials = [cell] if isinstance(cell, tuple) else cell

    if not trials:
        raise ValueError(
            "Empty repetition list; use None instead."
        )

    values = []

    for trial in trials:

        if isinstance(trial, str) or trial is None:
            raise ValueError(
                "Mixed successful and failed trials must "
                "be reported separately."
            )

        latency, makespan, completed = trial

        if (
            not np.isfinite(
                [latency, makespan, completed]
            ).all()
            or makespan <= 0
            or latency < 0
            or latency > makespan
            or completed != burst
        ):
            raise ValueError(
                f"Invalid or incomplete trial: {trial}"
            )

        if metric == "latency":

            # Convert seconds to minutes
            value = latency / 60

        elif metric == "throughput":

            # Completed requests per hour
            value = 3600 * completed / makespan

        else:
            raise ValueError(f"Unknown metric: {metric}")

        values.append(value)

    mean = float(np.mean(values))

    std = (
        float(np.std(values, ddof=1))
        if len(values) > 1
        else 0.0
    )

    return mean, std, ""


# --------------------------------------------------
# Shared y-axis limits for each metric
# --------------------------------------------------

def get_upper_limit(metric):

    upper = 0.0

    for model in MODELS:
        for system in SYSTEMS:

            cells = DATA[model][system]

            if len(cells) != len(BURSTS):
                raise ValueError(
                    f"{model}/{system}: incorrect cell count"
                )

            for burst, cell in zip(BURSTS, cells):

                value, error, status = stats(
                    cell, metric, burst
                )

                if not status:
                    upper = max(upper, value + error)

    # Leave some headroom above the tallest bar
    return upper * 1.12 if upper > 0 else 1.0


# --------------------------------------------------
# Missing and unsuccessful configurations
# --------------------------------------------------

def annotate_status(ax, pos, status):

    if status == "N/M":

        # Unmeasured configurations are not failures
        ax.text(
            pos,
            0.025,
            "\u2013",
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="bottom",
            fontsize=8,
            color="#A0A0A0",
        )

    else:

        # Identify observed failures or profiled infeasibility
        ax.text(
            pos,
            0.025,
            status,
            transform=ax.get_xaxis_transform(),
            rotation=90,
            ha="center",
            va="bottom",
            fontsize=6.5,
            color="#555555",
        )


# --------------------------------------------------
# Main figure
# --------------------------------------------------

def plot():

    fig, axs = plt.subplots(
        2,
        len(MODELS),
        figsize=(7.16, 3.25),
        sharex=True,
        sharey="row",
        squeeze=False,
    )

    x = np.arange(len(BURSTS))

    group_width = 0.78
    bar_width = group_width / len(SYSTEMS)

    metrics = [
        ("latency", "Mean latency (min)"),
        ("throughput", "Throughput (req/h)"),
    ]

    upper_limits = {
        metric: get_upper_limit(metric)
        for metric, _ in metrics
    }

    for j, model in enumerate(MODELS):

        for i, (metric, ylabel) in enumerate(metrics):

            ax = axs[i, j]

            missing = []

            # --------------------------------------
            # Grouped bars
            # --------------------------------------

            for k, system in enumerate(SYSTEMS):

                cells = DATA[model][system]
                style = STYLE[system]

                offset = (
                    k - (len(SYSTEMS) - 1) / 2
                ) * bar_width

                positions = x + offset

                for pos, burst, cell in zip(
                    positions, BURSTS, cells
                ):

                    value, error, status = stats(
                        cell,
                        metric,
                        burst,
                    )

                    if status:

                        missing.append((pos, status))
                        continue

                    ax.bar(
                        pos,
                        value,
                        width=bar_width * 0.90,
                        color=style["color"],
                        hatch=style["hatch"],
                        edgecolor="#333333",
                        linewidth=0.45,
                        yerr=error if error > 0 else None,
                        error_kw={
                            "elinewidth": 0.7,
                            "capsize": 2,
                            "capthick": 0.7,
                            "ecolor": "#333333",
                        },
                        zorder=3,
                    )

            # --------------------------------------
            # Axis styling
            # --------------------------------------

            ax.set_axisbelow(True)

            ax.grid(
                axis="y",
                linestyle=":",
                linewidth=0.6,
                alpha=0.65,
            )

            ax.set_ylim(
                0,
                upper_limits[metric],
            )

            ax.set_xlim(
                -0.5,
                len(BURSTS) - 0.5,
            )

            ax.set_xticks(x)
            ax.set_xticklabels(BURSTS)

            ax.yaxis.set_major_locator(
                MaxNLocator(nbins=4)
            )

            ax.tick_params(
                axis="both",
                length=2.5,
                width=0.7,
                pad=3,
            )

            # --------------------------------------
            # Failed / unmeasured configurations
            # --------------------------------------

            for pos, status in missing:
                annotate_status(ax, pos, status)

            # --------------------------------------
            # Column headings
            # --------------------------------------

            if i == 0:

                ax.set_title(
                    model,
                    fontsize=8,
                    fontweight="medium",
                    pad=7,
                )

            # --------------------------------------
            # Row labels
            # --------------------------------------

            if j == 0:

                ax.set_ylabel(
                    ylabel,
                    labelpad=5,
                )

            else:

                ax.tick_params(
                    axis="y",
                    labelleft=False,
                    length=0,
                )

    # --------------------------------------------------
    # Shared legend
    # --------------------------------------------------

    handles = [
        Patch(
            facecolor=STYLE[system]["color"],
            hatch=STYLE[system]["hatch"],
            edgecolor="#333333",
            linewidth=0.45,
            label=system,
        )
        for system in SYSTEMS
    ]

    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.99),
        ncol=len(SYSTEMS),
        frameon=False,
        handlelength=1.6,
        handleheight=1.0,
        handletextpad=0.6,
        columnspacing=2.0,
        borderaxespad=0.2,
    )

    # --------------------------------------------------
    # Shared x-axis label
    # --------------------------------------------------

    fig.supxlabel(
        "Number of concurrent requests",
        fontsize=8,
        y=0.045,
    )

    # --------------------------------------------------
    # Layout
    # --------------------------------------------------

    fig.subplots_adjust(
        left=0.085,
        right=0.985,
        bottom=0.15,
        top=0.83,
        wspace=0.15,
        hspace=0.22,
    )

    return fig


# --------------------------------------------------
# Export
# --------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("figures"),
    )

    parser.add_argument(
        "--format",
        choices=["png", "pdf", "both"],
        default="both",
    )

    args = parser.parse_args()

    args.output.mkdir(
        parents=True,
        exist_ok=True,
    )

    fig = plot()

    extensions = (
        ["pdf", "png"]
        if args.format == "both"
        else [args.format]
    )

    for ext in extensions:

        path = (
            args.output
            / f"serving_performance.{ext}"
        )

        fig.savefig(
            path,
            dpi=600,
            facecolor="white",
        )

        print(f"Saved figure to {path}")

    plt.close(fig)


if __name__ == "__main__":
    main()
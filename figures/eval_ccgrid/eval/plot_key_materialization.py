from pathlib import Path
import csv
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator

# =========================================================
# Configuration
# =========================================================

ROOT = Path("experiments/runs")
OUT = Path("figures/eval_ccgrid/figures")
OUT.mkdir(parents=True, exist_ok=True)

RUNS = {
    "NanoGPT":
        "pk_loading_nano_gpt_2_layers_32_embd_20261207_205826_877863",

    "ResNet20":
        "pk_loading_resnet20_cifar100_20261208_064442_539089",

    "MobileNetV1":
        "pk_loading_mobilenetv1_cifar10_20261208_110208_542800",
}

MODELS = list(RUNS)
REPS = ["full", "reduced", "compact"]
REP_LABELS = ["Full", "Reduced", "Compact"]

REP_COLORS = ["#858585", "#C19A58", "#246D83"]
REP_HATCHES = ["///", "\\\\", ""]

STAGE_COLORS = {
    "Download": "#7399B5",
    "Deserialize": "#B9BDC2",
    "Reconstruct": "#C19A58",
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.titlesize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "axes.linewidth": 0.65,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "hatch.linewidth": 0.5,
    "savefig.dpi": 300,
})

# =========================================================
# Load measured results
# =========================================================

DATA = {}

for model, run in RUNS.items():

    path = ROOT / run / "model_statistics.csv"

    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))

    DATA[model] = {}

    for row in rows:

        if row["status"] != "completed":
            raise ValueError(f"Incomplete result: {path}")

        if row["completed_repeats"] != row["expected_repeats"]:
            raise ValueError(f"Incomplete repetitions: {path}")

        rep = row["representation"]
        DATA[model][rep] = row

    if set(DATA[model]) != set(REPS):
        raise ValueError(f"Missing representations: {path}")


def values(rep, field):
    return np.array([
        float(DATA[m][rep][field])
        for m in MODELS
    ])


def style(ax):
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#D9D9D9", linewidth=0.5)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.set_ylim(bottom=0)
    ax.tick_params(length=2.5, pad=2)


# =========================================================
# Figure
# =========================================================

fig, axes = plt.subplots(
    1, 2,
    figsize=(7.16, 2.15),
)

x = np.arange(len(MODELS))
w = 0.23

# ---------------------------------------------------------
# (a) Storage footprint
# ---------------------------------------------------------

ax = axes[0]

for j, rep in enumerate(REPS):

    pos = x + (j - 1) * w
    y = values(rep, "size_gib_mean")

    ax.bar(
        pos, y, width=w * 0.92,
        color=REP_COLORS[j],
        hatch=REP_HATCHES[j],
        edgecolor="#333333",
        linewidth=0.4,
        label=REP_LABELS[j],
    )

ax.set_xticks(x, MODELS)
ax.set_ylabel("Aggregate PK size (GiB)")
ax.set_title("(a) Storage footprint", pad=4)
style(ax)

ax.legend(
    loc="upper center",
    bbox_to_anchor=(0.5, 1.29),
    ncol=3,
    frameon=False,
    columnspacing=0.9,
    handlelength=1.3,
)

# ---------------------------------------------------------
# (b) Key acquisition
# ---------------------------------------------------------

ax = axes[1]

for j, rep in enumerate(REPS):

    pos = x + (j - 1) * w

    download = values(rep, "transfer_s_mean")

    deserialize = (
        values(rep, "deserialize_s_mean")
        + values(rep, "materialization_other_s_mean")
    )

    reconstruct = values(rep, "reconstruct_s_mean")

    total = values(rep, "loading_s_mean")
    std = values(rep, "loading_s_std")

    bottom = np.zeros(len(MODELS))

    for label, stage in [
        ("Download", download),
        ("Deserialize", deserialize),
        ("Reconstruct", reconstruct),
    ]:

        ax.bar(
            pos, stage,
            bottom=bottom,
            width=w * 0.92,
            color=STAGE_COLORS[label],
            hatch=REP_HATCHES[j],
            edgecolor="#333333",
            linewidth=0.4,
        )

        bottom += stage

    ax.errorbar(
        pos, total, yerr=std,
        fmt="none",
        ecolor="#333333",
        elinewidth=0.6,
        capsize=1.5,
        capthick=0.6,
    )

    for p, t in zip(pos, total):
        ax.annotate(
            REP_LABELS[j][0],
            (p, t),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=6,
        )

ax.set_xticks(x, MODELS)
ax.set_ylabel("Cumulative acquisition (s)")
ax.set_title("(b) Key acquisition time", pad=4)
style(ax)
ax.set_ylim(top=ax.get_ylim()[1] * 1.12)

handles = [
    Patch(
        facecolor=color,
        edgecolor="#333333",
        linewidth=0.4,
        label=label,
    )
    for label, color in STAGE_COLORS.items()
]

ax.legend(
    handles=handles,
    loc="upper center",
    bbox_to_anchor=(0.5, 1.29),
    ncol=3,
    frameon=False,
    columnspacing=0.9,
    handlelength=1.3,
)

fig.subplots_adjust(
    left=0.09,
    right=0.99,
    bottom=0.16,
    top=0.73,
    wspace=0.32,
)

for ext in ["pdf", "png"]:
    path = OUT / f"key_materialization.{ext}"
    fig.savefig(path, dpi=300, facecolor="white")
    print(f"Saved {path}")

plt.close(fig)

# =========================================================
# Summary statistics
# =========================================================

for model in MODELS:

    full = DATA[model]["full"]
    compact = DATA[model]["compact"]

    fs = float(full["size_gib_mean"])
    cs = float(compact["size_gib_mean"])

    ft = float(full["loading_s_mean"])
    ct = float(compact["loading_s_mean"])

    print(
        f"{model}: "
        f"storage reduction={fs/cs:.2f}x, "
        f"storage savings={100*(1-cs/fs):.1f}%, "
        f"acquisition reduction={100*(1-ct/ft):.1f}%"
    )
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

# --------------------------------------------------
# Data
# --------------------------------------------------

models = ["GPT", "ResNet", "MobileNet"]
representations = ["Full", "Partial", "Minimal"]

# Aggregate proving-key storage (GiB)
storage = {
    "Full":    [74.682382, 180.426055, 130.784909],
    "Partial": [25.936271,  71.035422,  50.034898],
    "Minimal": [10.196018,  27.433851,  20.261449],
}

# Cumulative transfer time (seconds)
transfer = {
    "Full":    [268.162525, 554.283077, 407.745335],
    "Partial": [105.709665, 228.934320, 169.028415],
    "Minimal": [ 51.642843,  99.475904,  77.719502],
}

# Deserialization time (seconds)
deserialize = {
    "Full":    [62.203375, 150.422859, 106.773610],
    "Partial": [27.795075,  73.406406,  51.043061],
    "Minimal": [12.965618,  33.832257,  25.499865],
}

# Other materialization overhead (seconds)
other = {
    "Full":    [0.229318, 0.129921, 0.141438],
    "Partial": [0.220029, 0.129863, 0.140975],
    "Minimal": [0.208112, 0.122711, 0.132818],
}

# Polynomial reconstruction time (seconds)
reconstruct = {
    "Full":    [  0.000000,   0.000000,   0.000000],
    "Partial": [119.593201, 271.662428, 190.362372],
    "Minimal": [167.376419, 401.447263, 273.056966],
}

# Measured total loading time (seconds)
loading = {
    "Full":    [330.595218, 704.835857, 514.660384],
    "Partial": [253.317970, 574.133018, 410.574823],
    "Minimal": [232.192993, 534.878135, 376.409151],
}

# Standard deviation over three repetitions
loading_std = {
    "Full":    [1.298576, 2.086221, 2.167311],
    "Partial": [1.207029, 3.116986, 0.223167],
    "Minimal": [2.139758, 1.616901, 1.410092],
}

# Combine negligible miscellaneous materialization
# overhead with deserialization.
deserialize = {
    rep: np.array(deserialize[rep]) + np.array(other[rep])
    for rep in representations
}

# Check that the stacked components sum to the
# measured cumulative loading time.
for rep in representations:
    total = (
        np.array(transfer[rep])
        + deserialize[rep]
        + np.array(reconstruct[rep])
    )

    assert np.allclose(
        total, loading[rep], atol=1e-4
    ), f"Loading time mismatch for {rep}"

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

# Same palette as the other evaluation figures.
rep_colors = {
    "Full":    "#B9BDC2",
    "Partial": "#7399B5",
    "Minimal": "#C19A58",
}

# Distinguish representations in both panels.
rep_hatches = {
    "Full":    "//",
    "Partial": "\\\\",
    "Minimal": "",
}

# Loading-stage colours.
stage_colors = {
    "Transfer":      "#7399B5",
    "Deserialize":   "#B9BDC2",
    "Reconstruct":   "#C19A58",
}

abbreviations = {
    "Full": "F",
    "Partial": "P",
    "Minimal": "M",
}

# --------------------------------------------------
# Figure
# --------------------------------------------------

fig, axes = plt.subplots(
    1, 2,
    figsize=(7.16, 2.0),
)

x = np.arange(len(models))
width = 0.24

# --------------------------------------------------
# Common axis styling
# --------------------------------------------------

def style_axis(ax):

    ax.set_xticks(x)
    ax.set_xticklabels(models)

    ax.set_xlim(-0.5, len(models) - 0.5)
    ax.set_ylim(bottom=0)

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
        pad=2,
    )


# --------------------------------------------------
# (a) Aggregate key storage
# --------------------------------------------------

ax = axes[0]

for i, rep in enumerate(representations):

    offset = (i - 1) * width

    ax.bar(
        x + offset,
        storage[rep],
        width=width * 0.94,
        label=rep,
        color=rep_colors[rep],
        hatch=rep_hatches[rep],
        edgecolor="#333333",
        linewidth=0.5,
        zorder=3,
    )

ax.set_ylabel("Aggregate PK size (GiB)")
ax.set_title("(a) Key storage", pad=4)

style_axis(ax)

ax.set_ylim(0, 200)
ax.set_yticks([0, 40, 80, 120, 160, 200])

ax.legend(
    loc="lower center",
    bbox_to_anchor=(0.5, 1.12),
    ncol=3,
    frameon=False,
    columnspacing=1.0,
    handlelength=1.4,
    handletextpad=0.4,
)

# --------------------------------------------------
# (b) Cumulative key loading time
# --------------------------------------------------

ax = axes[1]

for i, rep in enumerate(representations):

    positions = x + (i - 1) * width
    bottom = np.zeros(len(models))

    stages = [
        ("Transfer", np.array(transfer[rep])),
        ("Deserialize", deserialize[rep]),
        ("Reconstruct", np.array(reconstruct[rep])),
    ]

    for stage, values in stages:

        ax.bar(
            positions,
            values,
            bottom=bottom,
            width=width * 0.94,
            color=stage_colors[stage],
            hatch=rep_hatches[rep],
            edgecolor="#333333",
            linewidth=0.5,
            zorder=3,
        )

        bottom += values

    # Error bars for total loading time.
    total = np.array(loading[rep])
    std = np.array(loading_std[rep])

    ax.errorbar(
        positions,
        total,
        yerr=std,
        fmt="none",
        ecolor="#333333",
        elinewidth=0.6,
        capsize=1.5,
        capthick=0.6,
        zorder=4,
    )

    # Identify the representation above each stack.
    for xpos, ypos, error in zip(positions, total, std):

        ax.annotate(
            abbreviations[rep],
            xy=(xpos, ypos + error),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=7,
        )

ax.set_ylabel("Cumulative loading time (s)")
ax.set_title("(b) Key loading", pad=4)

style_axis(ax)

ax.set_ylim(0, 800)
ax.set_yticks([0, 200, 400, 600, 800])

# Stage legend, independent of representation hatching.
stage_handles = [
    Patch(
        facecolor=color,
        edgecolor="#333333",
        linewidth=0.5,
        label=stage,
    )
    for stage, color in stage_colors.items()
]

ax.legend(
    handles=stage_handles,
    loc="lower center",
    bbox_to_anchor=(0.5, 1.12),
    ncol=3,
    frameon=False,
    columnspacing=1.0,
    handlelength=1.4,
    handletextpad=0.4,
)

# --------------------------------------------------
# Layout and export
# --------------------------------------------------

fig.subplots_adjust(
    left=0.085,
    right=0.99,
    bottom=0.14,
    top=0.76,
    wspace=0.32,
)

fig.savefig(
    "key_materialization.pdf",
    bbox_inches="tight",
    pad_inches=0.02,
)

fig.savefig(
    "key_materialization.png",
    dpi=300,
    bbox_inches="tight",
    pad_inches=0.02,
)

plt.show()

# --------------------------------------------------
# Summary statistics
# --------------------------------------------------

for i, model in enumerate(models):

    storage_saving = 100 * (
        1 - storage["Minimal"][i] / storage["Full"][i]
    )

    loading_saving = 100 * (
        1 - loading["Minimal"][i] / loading["Full"][i]
    )

    print(
        f"{model}: "
        f"Storage reduction = {storage_saving:.1f}%, "
        f"Loading reduction = {loading_saving:.1f}%"
    )

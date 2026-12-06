
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results/final"
FIGURES = RESULTS / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)

metrics = pd.read_csv(RESULTS / "final_metrics.csv")
paired = pd.read_csv(RESULTS / "paired_statistical_tests.csv")
quality = pd.read_csv(RESULTS / "quality_semantic_summary.csv")
failures = pd.read_csv(RESULTS / "all_failure_cases.csv")

MODELS = {
    "llava-onevision-qwen2-7b": "LLaVA",
    "qwen2.5-vl-7b": "Qwen",
}

COLORS = {
    "LLaVA": "#3973AC",
    "Qwen": "#E68A32",
}

CORRUPTIONS = {
    "gaussian_noise": "Gaussian Noise",
    "motion_blur": "Motion Blur",
    "low_light": "Low Light",
    "jpeg_compression": "JPEG Compression",
}

METHODS = {
    "opencv_nlm": "NLM",
    "gamma": "Gamma",
    "clahe": "CLAHE",
    "zero_dce": "Zero-DCE",
    "restormer": "Restormer",
    "sharpening": "Sharpening",
}

method_order = list(METHODS)

plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "figure.facecolor": "white",
    "axes.spines.top": False,
    "axes.spines.right": False,
})

def save(fig, filename):
    path = FIGURES / filename
    fig.savefig(
        path,
        dpi=300,
        bbox_inches="tight",
        pad_inches=0.4,
        facecolor="white"
    )
    plt.close(fig)
    print("Saved:", path)


# FIGURE 1: CORRUPTION ACCURACY
# ================================================

fig, axes = plt.subplots(
    2, 2, figsize=(12, 9),
    sharey=True,
    layout="constrained"
)

for ax, (corruption, title) in zip(
    axes.flat, CORRUPTIONS.items()
):
    for model, label in MODELS.items():

        clean = metrics[
            (metrics.model == model)
            & (metrics.condition == "clean")
        ].iloc[0]

        data = metrics[
            (metrics.model == model)
            & (metrics.condition == "corrupted")
            & (metrics.corruption == corruption)
        ].sort_values("severity")

        y = [clean.accuracy * 100] + (
            data.accuracy * 100
        ).tolist()

        ax.plot(
            range(4), y,
            marker="o",
            linewidth=2.3,
            color=COLORS[label],
            label=label
        )

    ax.set_title(title)
    ax.set_xticks(range(4))
    ax.set_xticklabels(["Clean", "S1", "S3", "S5"])
    ax.set_ylim(65, 100)
    ax.set_ylabel("Accuracy (%)")
    ax.grid(alpha=0.2)
    ax.legend()

fig.suptitle(
    "VLM Robustness Under Visual Degradation",
    fontsize=18,
    fontweight="bold"
)

save(fig, "01_corruption_accuracy.png")


# FIGURE 2: HALLUCINATION VS RECOGNITION
# ================================================

fig, axes = plt.subplots(
    2, 2, figsize=(13, 10),
    sharey=True
)

for ax, (corruption, title) in zip(
    axes.flat, CORRUPTIONS.items()
):
    for model, label in MODELS.items():

        clean = metrics[
            (metrics.model == model)
            & (metrics.condition == "clean")
        ].iloc[0]

        data = metrics[
            (metrics.model == model)
            & (metrics.condition == "corrupted")
            & (metrics.corruption == corruption)
        ].sort_values("severity")

        fn = [
            clean.recognition_failure_rate * 100
        ] + (
            data.recognition_failure_rate * 100
        ).tolist()

        fp = [
            clean.hallucination_rate * 100
        ] + (
            data.hallucination_rate * 100
        ).tolist()

        ax.plot(
            range(4), fn,
            marker="o",
            linewidth=2.2,
            color=COLORS[label],
            label=f"{label}: Recognition failure"
        )

        ax.plot(
            range(4), fp,
            marker="s",
            linestyle="--",
            linewidth=1.8,
            color=COLORS[label],
            label=f"{label}: Hallucination"
        )

    ax.set_title(title)
    ax.set_xticks(range(4))
    ax.set_xticklabels(["Clean", "S1", "S3", "S5"])
    ax.set_ylabel("Error rate (%)")
    ax.set_ylim(0, 55)
    ax.grid(alpha=0.2)

handles, labels = axes[0, 0].get_legend_handles_labels()

fig.legend(
    handles, labels,
    loc="lower center",
    bbox_to_anchor=(0.5, 0.025),
    ncol=2
)

fig.suptitle(
    "Recognition Failure Dominates Object Hallucination",
    fontsize=18,
    fontweight="bold"
)

fig.subplots_adjust(
    left=0.10,
    right=0.97,
    top=0.88,
    bottom=0.15,
    hspace=0.30,
    wspace=0.25
)

save(fig, "02_hallucination_vs_recognition.png")


# FIGURE 3: RESTORATION HEATMAP
# ================================================

restoration = paired[
    paired.comparison == "corrupted_vs_restored"
].copy()

fig, axes = plt.subplots(
    1, 2,
    figsize=(14, 7),
    layout="constrained"
)

limit = max(abs(restoration.accuracy_change * 100))

norm = TwoSlopeNorm(
    vmin=-limit,
    vcenter=0,
    vmax=limit
)

for ax, (model, label) in zip(
    axes, MODELS.items()
):
    data = restoration[
        restoration.model == model
    ]

    matrix = data.pivot(
        index="restoration_method",
        columns="severity",
        values="accuracy_change"
    ).reindex(
        index=method_order,
        columns=[1, 3, 5]
    ) * 100

    im = ax.imshow(
        matrix,
        cmap="RdYlGn",
        norm=norm,
        aspect="auto"
    )

    ax.set_title(label, fontweight="bold")
    ax.set_xticks(range(3))
    ax.set_xticklabels(["S1", "S3", "S5"])
    ax.set_yticks(range(len(method_order)))
    ax.set_yticklabels([METHODS[m] for m in method_order])

    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):

            value = matrix.iloc[i, j]

            color = (
                "white"
                if abs(value) > limit * 0.65
                else "black"
            )

            ax.text(
                j, i,
                f"{value:+.2f}",
                ha="center",
                va="center",
                color=color,
                fontweight="bold"
            )

fig.colorbar(
    im,
    ax=axes.tolist(),
    label="Accuracy change (percentage points)",
    shrink=0.80,
    pad=0.04
)

fig.suptitle(
    "Effect of Image Restoration on VLM Accuracy",
    fontsize=18,
    fontweight="bold"
)

save(fig, "03_restoration_improvement_heatmap.png")


# FIGURE 4: BOOTSTRAP CONFIDENCE INTERVALS
# ================================================

data = restoration[
    restoration.severity == 5
]

fig, ax = plt.subplots(
    figsize=(12, 7),
    layout="constrained"
)

positions = np.arange(len(method_order))

for i, (model, label) in enumerate(MODELS.items()):

    subset = data[
        data.model == model
    ].set_index(
        "restoration_method"
    ).reindex(method_order)

    effect = subset.accuracy_change.to_numpy() * 100
    low = subset.bootstrap_ci_low.to_numpy() * 100
    high = subset.bootstrap_ci_high.to_numpy() * 100

    y = positions + (-0.14 if i == 0 else 0.14)

    ax.hlines(
        y, low, high,
        color=COLORS[label],
        linewidth=2.3
    )

    ax.scatter(
        effect, y,
        color=COLORS[label],
        s=55,
        label=label,
        zorder=3
    )

ax.axvline(0, linestyle="--", color="gray")
ax.set_yticks(positions)
ax.set_yticklabels([METHODS[m] for m in method_order])
ax.invert_yaxis()

ax.set_xlabel("Accuracy change (percentage points)")

ax.set_title(
    "Restoration Effect at Severity 5\n"
    "Image-Level Bootstrap 95% Confidence Intervals",
    fontweight="bold"
)

ax.legend(loc="upper right")
ax.grid(axis="x", alpha=0.2)

save(fig, "04_restoration_confidence_intervals.png")


# FIGURE 5: RESTORMER RECOVERY
# ================================================

fig, axes = plt.subplots(
    1, 2,
    figsize=(13, 6),
    sharey=True
)

for ax, (model, label) in zip(
    axes, MODELS.items()
):

    subset = restoration[
        (restoration.model == model)
        & (restoration.restoration_method == "restormer")
    ].sort_values("severity")

    x = np.arange(3)
    width = 0.35

    before = subset.accuracy_before * 100
    after = subset.accuracy_after * 100

    b1 = ax.bar(
        x - width / 2,
        before, width,
        label="Corrupted",
        color="#A0A0A0"
    )

    b2 = ax.bar(
        x + width / 2,
        after, width,
        label="Restormer",
        color=COLORS[label]
    )

    ax.bar_label(b1, fmt="%.1f", padding=3)
    ax.bar_label(b2, fmt="%.1f", padding=3)

    ax.set_title(label)
    ax.set_xticks(x)
    ax.set_xticklabels(["S1", "S3", "S5"])
    ax.set_ylim(0, 105)
    ax.set_ylabel("Accuracy (%)")

    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.10),
        ncol=2
    )

fig.suptitle(
    "Restormer Improves VLM Accuracy Under Motion Blur",
    fontsize=17,
    fontweight="bold"
)

fig.subplots_adjust(
    left=0.10,
    right=0.97,
    top=0.82,
    bottom=0.22,
    wspace=0.20
)

save(fig, "05_restormer_recovery.png")


# FIGURE 6: FAILURE AND RECOVERY PATTERNS
# ================================================

counts = failures.category.value_counts()

labels = [
    name.replace("_", " ").title()
    for name in counts.index
]

fig, ax = plt.subplots(
    figsize=(14, 7),
    layout="constrained"
)

bars = ax.barh(
    labels,
    counts.values,
    color="#3973AC"
)

ax.bar_label(bars, padding=6)

ax.invert_yaxis()
ax.set_xlim(0, counts.max() * 1.15)

ax.set_xlabel("Question-condition occurrences")

ax.set_title(
    "Observed Failure and Recovery Patterns\n"
    "Restricted to questions answered correctly on clean images",
    fontweight="bold"
)

save(fig, "06_failure_recovery_patterns.png")


# FIGURE 7: PIXEL QUALITY VS VLM PERFORMANCE
# ================================================

quality_s5 = quality[quality.severity == 5]

fig, axes = plt.subplots(
    1, 2,
    figsize=(15, 7),
    layout="constrained"
)

for ax, metric in zip(axes, ["psnr", "ssim"]):

    for model, label in MODELS.items():

        subset = quality_s5[
            quality_s5.model == model
        ]

        ax.scatter(
            subset[f"{metric}_improvement"],
            subset.accuracy_change * 100,
            color=COLORS[label],
            s=85,
            label=label
        )

        for _, row in subset.iterrows():

            if row.restoration_method == "restormer":

                ax.annotate(
                    f"Restormer ({label})",
                    (
                        row[f"{metric}_improvement"],
                        row.accuracy_change * 100
                    ),
                    xytext=(12, 5),
                    textcoords="offset points",
                    fontsize=9
                )

    ax.axhline(0, linestyle="--", color="gray")
    ax.axvline(0, linestyle="--", color="gray")

    ax.set_xlabel(
        f"Mean {metric.upper()} change"
        + (" (dB)" if metric == "psnr" else "")
    )

    ax.set_ylabel("Accuracy change (percentage points)")
    ax.set_ylim(-1.5, 10)

    if metric == "psnr":
        ax.set_xlim(-1.5, 7.0)
    else:
        ax.set_xlim(-0.10, 0.32)

    ax.grid(alpha=0.2)
    ax.legend(loc="lower right")

fig.suptitle(
    "Pixel-Level Fidelity vs. VLM Performance at Severity 5",
    fontsize=17,
    fontweight="bold"
)

save(fig, "07_quality_vs_semantic_performance.png")

print("\nALL FINAL QUANTITATIVE FIGURES GENERATED")

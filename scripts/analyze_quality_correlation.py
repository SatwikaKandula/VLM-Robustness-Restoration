
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.stats import spearmanr

from paired_analysis import (
    complete,
    questions,
    expected,
    ROOT
)

RESULTS = ROOT / "results/final"

FIGURES = RESULTS / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)


# 1. Load image quality measurements

quality = pd.read_csv(
    RESULTS / "final_image_quality.csv"
)

quality["image_id"] = quality["image_id"].astype(int)

quality["severity"] = (
    quality["severity"]
    .astype(str)
    .str.replace("s", "", regex=False)
)

quality["psnr_improvement"] = (
    quality["psnr"] - quality["input_psnr"]
)

quality["ssim_improvement"] = (
    quality["ssim"] - quality["input_ssim"]
)

assert len(quality) == 5400

quality_keys = [
    "image_id",
    "corruption",
    "severity",
    "restoration_method"
]

assert not quality.duplicated(quality_keys).any()

print("\nImage quality measurements:", len(quality))


# 2. Calculate per-image VLM accuracy changes

rows = []

for key in sorted(complete):

    model, condition, corruption, severity, method = key

    if condition != "restored":
        continue

    corrupted_key = (
        model,
        "corrupted",
        corruption,
        severity,
        ""
    )

    before = complete[corrupted_key]
    after = complete[key]

    frame = pd.DataFrame({
        "image_id": questions["image_id"].astype(int).to_numpy(),
        "before_correct": (before == expected).astype(int),
        "after_correct": (after == expected).astype(int),
    })

    image_metrics = (
        frame.groupby("image_id")
        .agg(
            accuracy_before=("before_correct", "mean"),
            accuracy_after=("after_correct", "mean"),
            question_count=("before_correct", "size")
        )
        .reset_index()
    )

    image_metrics["accuracy_change"] = (
        image_metrics["accuracy_after"]
        - image_metrics["accuracy_before"]
    )

    image_metrics["model"] = model
    image_metrics["corruption"] = corruption
    image_metrics["severity"] = severity
    image_metrics["restoration_method"] = method

    rows.append(image_metrics)

vlm = pd.concat(rows, ignore_index=True)

print("Image-level VLM comparisons:", len(vlm))

assert len(vlm) == 10800


# 3. Merge quality and semantic performance

merged = vlm.merge(
    quality,
    on=quality_keys,
    how="left",
    validate="many_to_one",
    indicator=True
)

assert (merged["_merge"] == "both").all()

merged = merged.drop(columns="_merge")

merged.to_csv(
    RESULTS / "image_quality_vlm_comparison.csv",
    index=False
)

print("Matched image-level comparisons:", len(merged))


# 4. Spearman correlation

def correlation(x, y):

    x = np.asarray(x)
    y = np.asarray(y)

    valid = np.isfinite(x) & np.isfinite(y)

    x = x[valid]
    y = y[valid]

    if (
        len(x) < 3
        or len(np.unique(x)) < 2
        or len(np.unique(y)) < 2
    ):
        return np.nan, np.nan

    result = spearmanr(x, y)

    return result.statistic, result.pvalue


correlation_rows = []

for model, model_data in merged.groupby("model"):

    # Overall descriptive correlations
    subsets = [("overall", "all", "all", model_data)]

    # Individual experimental conditions
    for (method, severity), data in model_data.groupby(
        ["restoration_method", "severity"]
    ):

        subsets.append(
            ("condition", method, severity, data)
        )

    for scope, method, severity, data in subsets:

        psnr_rho, psnr_p = correlation(
            data["psnr_improvement"],
            data["accuracy_change"]
        )

        ssim_rho, ssim_p = correlation(
            data["ssim_improvement"],
            data["accuracy_change"]
        )

        correlation_rows.append({
            "model": model,
            "scope": scope,
            "restoration_method": method,
            "severity": severity,
            "n": len(data),
            "psnr_spearman_rho": psnr_rho,
            "psnr_nominal_p": psnr_p,
            "ssim_spearman_rho": ssim_rho,
            "ssim_nominal_p": ssim_p,
        })

correlations = pd.DataFrame(correlation_rows)

correlations.to_csv(
    RESULTS / "quality_correlations.csv",
    index=False
)

print("\nOVERALL DESCRIPTIVE CORRELATIONS\n")

print(
    correlations[
        correlations["scope"] == "overall"
    ].to_string(index=False)
)


# 5. Summarize restoration conditions

summary_rows = []

group_columns = [
    "model",
    "corruption",
    "severity",
    "restoration_method"
]

for key, data in merged.groupby(group_columns):

    weights = data["question_count"]

    summary_rows.append({
        **dict(zip(group_columns, key)),

        "image_count": len(data),

        "input_psnr": data["input_psnr"].mean(),
        "restored_psnr": data["psnr"].mean(),

        "input_ssim": data["input_ssim"].mean(),
        "restored_ssim": data["ssim"].mean(),

        "psnr_improvement":
            data["psnr_improvement"].mean(),

        "ssim_improvement":
            data["ssim_improvement"].mean(),

        "accuracy_before": np.average(
            data["accuracy_before"],
            weights=weights
        ),

        "accuracy_after": np.average(
            data["accuracy_after"],
            weights=weights
        ),

        "accuracy_change": np.average(
            data["accuracy_change"],
            weights=weights
        ),
    })

summary = pd.DataFrame(summary_rows)

summary.to_csv(
    RESULTS / "quality_semantic_summary.csv",
    index=False
)

print("\nRESTORATION SUMMARY — SEVERITY 5\n")

print(
    summary.loc[
        summary["severity"] == "5",
        [
            "model",
            "restoration_method",
            "psnr_improvement",
            "ssim_improvement",
            "accuracy_change"
        ]
    ].round(4).to_string(index=False)
)


# 6. Identify contradictory quality changes

contradictions = summary[
    (summary["psnr_improvement"] < 0)
    & (summary["ssim_improvement"] < 0)
    & (summary["accuracy_change"] > 0)
]

print("\nLOWER PIXEL FIDELITY BUT HIGHER VLM ACCURACY\n")

print(
    contradictions[
        [
            "model",
            "restoration_method",
            "severity",
            "psnr_improvement",
            "ssim_improvement",
            "accuracy_change"
        ]
    ].round(4).to_string(index=False)
)

contradictions.to_csv(
    RESULTS / "quality_semantic_contradictions.csv",
    index=False
)


# 7. Generate quality-performance scatter plots

for metric in ["psnr", "ssim"]:

    fig, ax = plt.subplots(figsize=(11, 7))

    for model, data in summary.groupby("model"):

        label = (
            "LLaVA"
            if "llava" in model
            else "Qwen"
        )

        ax.scatter(
            data[f"{metric}_improvement"],
            data["accuracy_change"] * 100,
            label=label,
            s=85,
            alpha=0.8
        )

        # Label severe-corruption conditions
        for _, row in data.iterrows():

            if row["severity"] == "5":

                ax.annotate(
                    row["restoration_method"],
                    (
                        row[f"{metric}_improvement"],
                        row["accuracy_change"] * 100
                    ),
                    xytext=(5, 5),
                    textcoords="offset points",
                    fontsize=8
                )

    ax.axhline(0, linestyle="--", color="gray")
    ax.axvline(0, linestyle="--", color="gray")

    ax.set_xlabel(
        f"Mean {metric.upper()} Improvement"
        + (" (dB)" if metric == "psnr" else "")
    )

    ax.set_ylabel(
        "VLM Accuracy Change (percentage points)"
    )

    ax.set_title(
        f"{metric.upper()} Improvement vs. VLM Performance"
    )

    ax.legend()
    ax.grid(alpha=0.2)

    fig.tight_layout()

    output = FIGURES / f"{metric}_vs_vlm_accuracy.png"

    fig.savefig(output, dpi=250)
    plt.close(fig)

    print("Saved:", output)

print("\nQUALITY CORRELATION ANALYSIS COMPLETED")

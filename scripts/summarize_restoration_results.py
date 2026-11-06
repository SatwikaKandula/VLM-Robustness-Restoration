from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
PLOTS = RESULTS / "visualizations"
PLOTS.mkdir(parents=True, exist_ok=True)

files = {
    "restormer": "restormer_metrics.csv",
    "sharpening": "sharpening_metrics.csv",
    "zero_dce": "zero_dce_metrics.csv",
    "gamma": "gamma_metrics.csv",
    "clahe": "clahe_metrics.csv",
}

frames = []

for method, filename in files.items():
    path = RESULTS / filename
    if not path.exists():
        raise FileNotFoundError(path)

    df = pd.read_csv(path)
    df["restoration_method"] = method
    frames.append(df)

# Combine all per-image results
combined = pd.concat(frames, ignore_index=True)
combined.to_csv(RESULTS / "all_restoration_metrics.csv", index=False)

# Calculate averages and improvements over corrupted input
summary = (
    combined.groupby(
        ["corruption", "severity", "restoration_method"],
        as_index=False
    )
    .agg(
        input_psnr=("input_psnr", "mean"),
        input_ssim=("input_ssim", "mean"),
        restored_psnr=("psnr", "mean"),
        restored_ssim=("ssim", "mean"),
        image_count=("image_id", "count"),
    )
)

summary["psnr_improvement"] = (
    summary["restored_psnr"] - summary["input_psnr"]
)
summary["ssim_improvement"] = (
    summary["restored_ssim"] - summary["input_ssim"]
)

summary = summary.round(4)
summary.to_csv(RESULTS / "restoration_summary.csv", index=False)

severity_order = ["s1", "s3", "s5"]

method_labels = {
    "restormer": "Restormer",
    "sharpening": "Sharpening",
    "zero_dce": "Zero-DCE",
    "gamma": "Gamma",
    "clahe": "CLAHE",
}

# Generate separate plots for each corruption and metric
for corruption in ["motion_blur", "low_light"]:
    subset = summary[summary["corruption"] == corruption].copy()

    if subset.empty:
        continue

    for metric, input_column, output_column, ylabel in [
        ("psnr", "input_psnr", "restored_psnr", "PSNR (dB)"),
        ("ssim", "input_ssim", "restored_ssim", "SSIM"),
    ]:
        plt.figure(figsize=(9, 5))

        # One corrupted-input baseline per severity
        baseline = (
            subset.groupby("severity")[input_column]
            .first()
            .reindex(severity_order)
        )

        plt.plot(
            severity_order,
            baseline.values,
            marker="o",
            linestyle="--",
            label="Corrupted input"
        )

        for method in subset["restoration_method"].unique():
            method_data = (
                subset[subset["restoration_method"] == method]
                .set_index("severity")
                .reindex(severity_order)
            )

            plt.plot(
                severity_order,
                method_data[output_column].values,
                marker="o",
                label=method_labels.get(method, method)
            )

        plt.xlabel("Corruption severity")
        plt.ylabel(ylabel)
        plt.title(f"{corruption.replace('_', ' ').title()} — {ylabel}")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()

        output_path = PLOTS / f"{corruption}_{metric}.png"
        plt.savefig(output_path, dpi=200)
        plt.close()

        print(f"Saved plot: {output_path}")

print("\n========== RESULTS SUMMARY ==========")
print(f"Combined per-image CSV: {RESULTS / 'all_restoration_metrics.csv'}")
print(f"Summary CSV: {RESULTS / 'restoration_summary.csv'}")
print(f"Plots directory: {PLOTS}")
print(f"Total per-image records: {len(combined)}")

print("\nAverage results by corruption, severity, and method:")
print(summary.to_string(index=False))


import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

INPUT_FILE = Path("results/failure_threshold_sensitivity.csv")
OUTPUT_DIR = Path("results/figures")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(INPUT_FILE)

measures = [
    "predictive_variance",
    "predictive_entropy",
    "expected_entropy",
    "mutual_information"
]

labels = {
    "predictive_variance": "Predictive Variance",
    "predictive_entropy": "Predictive Entropy",
    "expected_entropy": "Expected Entropy",
    "mutual_information": "Mutual Information"
}

thresholds = sorted(df["dice_threshold"].unique())

fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

for measure in measures:

    subset = df[df["uncertainty_measure"] == measure].sort_values(
        "dice_threshold"
    )

    if len(subset) != len(thresholds):
        raise ValueError(f"Missing threshold data for {measure}")

    axes[0].plot(
        subset["dice_threshold"],
        subset["auroc"],
        marker="o",
        linewidth=2,
        markersize=6,
        label=labels[measure]
    )

    axes[1].plot(
        subset["dice_threshold"],
        subset["average_precision"],
        marker="o",
        linewidth=2,
        markersize=6,
        label=labels[measure]
    )

axes[0].set_title("AUROC Across Failure Thresholds")
axes[0].set_xlabel("Dice Failure Threshold")
axes[0].set_ylabel("AUROC")
axes[0].set_xticks(thresholds)
axes[0].set_ylim(0.45, 0.85)
axes[0].grid(alpha=0.3)

axes[1].set_title("Average Precision Across Failure Thresholds")
axes[1].set_xlabel("Dice Failure Threshold")
axes[1].set_ylabel("Average Precision")
axes[1].set_xticks(thresholds)
axes[1].set_ylim(0, 0.50)
axes[1].grid(alpha=0.3)

handles, legend_labels = axes[0].get_legend_handles_labels()

fig.legend(
    handles,
    legend_labels,
    loc="lower center",
    ncol=2,
    frameon=False
)

fig.suptitle(
    "Uncertainty-Based Failure Ranking Across Dice Thresholds",
    fontsize=15
)

fig.tight_layout(rect=[0, 0.17, 1, 0.93])

output_file = OUTPUT_DIR / "uncertainty_comparison.png"

fig.savefig(
    output_file,
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

print("Figure generated successfully:")
print(output_file)
print("Resolution: 300 DPI")

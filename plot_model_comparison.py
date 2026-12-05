
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

INPUT_FILE = Path("results/internal_metric_bootstrap_ci.csv")
OUTPUT_DIR = Path("results/figures")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(INPUT_FILE)

metrics = ["dice", "iou", "precision", "recall"]

models = ["Baseline", "Augmentation", "MC Dropout"]

titles = {
    "dice": "Dice Score",
    "iou": "Intersection over Union",
    "precision": "Precision",
    "recall": "Recall"
}

positions = np.arange(len(models))
offsets = [-0.18, 0.0, 0.18]

fig, axes = plt.subplots(2, 2, figsize=(12, 9))

for ax, metric in zip(axes.flat, metrics):

    metric_data = df[df["metric"] == metric]

    for model, offset in zip(models, offsets):

        row = metric_data[metric_data["model"] == model]

        if len(row) != 1:
            raise ValueError(
                f"Expected one row for {model} / {metric}"
            )

        mean = row["mean"].iloc[0]
        lower = row["ci_lower"].iloc[0]
        upper = row["ci_upper"].iloc[0]

        ax.errorbar(
            positions[models.index(model)] + offset,
            mean,
            yerr=[[mean - lower], [upper - mean]],
            fmt="o",
            capsize=5,
            markersize=7,
            label=model
        )

    ax.set_title(titles[metric], fontsize=13)
    ax.set_xticks(positions)
    ax.set_xticklabels(models)
    ax.set_ylabel("Score")
    ax.set_ylim(0.70, 1.00)
    ax.grid(axis="y", alpha=0.3)

handles, labels = axes[0, 0].get_legend_handles_labels()

fig.legend(
    handles,
    labels,
    loc="upper center",
    ncol=3,
    frameon=False
)

fig.suptitle(
    "Internal Test Performance with 95% Bootstrap Confidence Intervals",
    fontsize=15,
    y=0.98
)

fig.tight_layout(rect=[0, 0, 1, 0.92])

output_file = OUTPUT_DIR / "model_performance_comparison.png"

fig.savefig(
    output_file,
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

print("Figure generated successfully:")
print(output_file)
print("Resolution: 300 DPI")

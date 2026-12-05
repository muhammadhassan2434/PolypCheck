
import json
from pathlib import Path

import numpy as np
import pandas as pd


# --------------------------------------------------
# Configuration
# --------------------------------------------------

RESULT_FILES = {
    "Baseline": "results/internal_test_results_baseline.json",
    "Augmentation": "results/internal_test_results_augmentation.json",
    "MC Dropout": "results/uncertainty_results_mc_dropout.json",
}

METRICS = ["dice", "iou", "precision", "recall"]

EXPECTED_IMAGES = 150
N_BOOTSTRAP = 2000
RANDOM_SEED = 42
CONFIDENCE_LEVEL = 95

RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)


# --------------------------------------------------
# Load and validate evaluation results
# --------------------------------------------------

model_data = {}

for model_name, file_path in RESULT_FILES.items():

    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"Missing result file: {path}")

    with open(path, "r", encoding="utf-8") as file:
        data = json.load(file)

    if "per_image_results" not in data:
        raise ValueError(
            f"{model_name}: Missing per_image_results."
        )

    if "summary" not in data:
        raise ValueError(
            f"{model_name}: Missing summary."
        )

    image_results = data["per_image_results"]

    if len(image_results) != EXPECTED_IMAGES:
        raise ValueError(
            f"{model_name}: Expected {EXPECTED_IMAGES} images, "
            f"found {len(image_results)}."
        )

    filenames_in_results = [
        item["filename"] for item in image_results
    ]

    if len(set(filenames_in_results)) != len(filenames_in_results):
        raise ValueError(
            f"{model_name}: Duplicate filenames found."
        )

    for metric in METRICS:
        if metric not in data["summary"]:
            raise ValueError(
                f"{model_name}: Missing summary metric '{metric}'."
            )

    model_data[model_name] = {
        "images": {
            item["filename"]: item
            for item in image_results
        },
        "summary": data["summary"],
    }


# --------------------------------------------------
# Verify identical test images
# --------------------------------------------------

image_sets = [
    set(data["images"].keys())
    for data in model_data.values()
]

if not all(images == image_sets[0] for images in image_sets):
    raise ValueError(
        "The models do not share identical test images."
    )

filenames = sorted(image_sets[0])
n_images = len(filenames)

print("Test images:", n_images)
print("Same images across all models: YES")


# --------------------------------------------------
# Prepare and validate metric arrays
# --------------------------------------------------

values = {}

for model_name, model_results in model_data.items():

    image_data = model_results["images"]
    saved_summary = model_results["summary"]

    values[model_name] = {}

    for metric in METRICS:

        try:
            array = np.array(
                [image_data[name][metric] for name in filenames],
                dtype=float
            )
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(
                f"Invalid or missing {metric} values "
                f"for {model_name}."
            ) from error

        if not np.isfinite(array).all():
            raise ValueError(
                f"Non-finite values in {model_name} / {metric}."
            )

        if np.any((array < 0) | (array > 1)):
            raise ValueError(
                f"{model_name} / {metric}: "
                "Values must be between 0 and 1."
            )

        values[model_name][metric] = array

        original_mean = float(array.mean())
        saved_mean = float(saved_summary[metric])

        if not np.isfinite(saved_mean) or not 0 <= saved_mean <= 1:
            raise ValueError(
                f"Invalid saved summary for {model_name} / {metric}."
            )

        if not np.isclose(original_mean, saved_mean, atol=1e-5):
            print(
                f"WARNING: {model_name} {metric} mean "
                f"({original_mean:.6f}) differs from saved "
                f"summary ({saved_mean:.6f})"
            )


# --------------------------------------------------
# Paired bootstrap configuration
# --------------------------------------------------

rng = np.random.default_rng(RANDOM_SEED)

bootstrap_indices = rng.integers(
    0,
    n_images,
    size=(N_BOOTSTRAP, n_images)
)

lower_percentile = (100 - CONFIDENCE_LEVEL) / 2
upper_percentile = 100 - lower_percentile

model_rows = []
comparison_rows = []

model_names = list(RESULT_FILES.keys())


# --------------------------------------------------
# Model metric confidence intervals
# --------------------------------------------------

print("\n=== MODEL METRIC CONFIDENCE INTERVALS ===")

for metric in METRICS:

    print(f"\nMetric: {metric.upper()}")

    for model_name in model_names:

        array = values[model_name][metric]

        bootstrap_means = array[bootstrap_indices].mean(axis=1)

        lower, upper = np.percentile(
            bootstrap_means,
            [lower_percentile, upper_percentile]
        )

        mean = float(array.mean())

        model_rows.append({
            "model": model_name,
            "metric": metric,
            "mean": mean,
            "ci_lower": float(lower),
            "ci_upper": float(upper),
            "bootstrap_samples": N_BOOTSTRAP,
            "seed": RANDOM_SEED,
            "confidence_level": CONFIDENCE_LEVEL,
        })

        print(
            f"{model_name:15s} "
            f"Mean: {mean:.4f} "
            f"{CONFIDENCE_LEVEL}% CI: "
            f"({lower:.4f}, {upper:.4f})"
        )


# --------------------------------------------------
# Paired model comparisons
# --------------------------------------------------

comparisons = [
    ("Augmentation", "Baseline"),
    ("MC Dropout", "Baseline"),
    ("Augmentation", "MC Dropout"),
]

print("\n=== PAIRED MODEL COMPARISONS ===")
print("Difference = First model - Second model")

for metric in METRICS:

    print(f"\nMetric: {metric.upper()}")

    for first, second in comparisons:

        paired_difference = (
            values[first][metric] -
            values[second][metric]
        )

        bootstrap_differences = paired_difference[
            bootstrap_indices
        ].mean(axis=1)

        lower, upper = np.percentile(
            bootstrap_differences,
            [lower_percentile, upper_percentile]
        )

        mean_difference = float(paired_difference.mean())

        comparison_rows.append({
            "comparison": f"{first} - {second}",
            "metric": metric,
            "mean_difference": mean_difference,
            "ci_lower": float(lower),
            "ci_upper": float(upper),
            "bootstrap_samples": N_BOOTSTRAP,
            "seed": RANDOM_SEED,
            "confidence_level": CONFIDENCE_LEVEL,
        })

        print(
            f"{first} - {second}: "
            f"{mean_difference:+.4f} "
            f"{CONFIDENCE_LEVEL}% CI: "
            f"({lower:+.4f}, {upper:+.4f})"
        )


# --------------------------------------------------
# Save results
# --------------------------------------------------

model_output = RESULTS_DIR / "internal_metric_bootstrap_ci.csv"
comparison_output = RESULTS_DIR / "paired_model_comparisons.csv"

pd.DataFrame(model_rows).to_csv(
    model_output,
    index=False
)

pd.DataFrame(comparison_rows).to_csv(
    comparison_output,
    index=False
)

print("\n=== ANALYSIS COMPLETED ===")
print("Model confidence intervals:", model_output)
print("Paired comparisons:", comparison_output)
print("Bootstrap samples:", N_BOOTSTRAP)
print("Random seed:", RANDOM_SEED)
print("Confidence level:", CONFIDENCE_LEVEL)

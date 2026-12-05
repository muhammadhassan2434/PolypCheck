
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score


# --------------------------------------------------
# Configuration
# --------------------------------------------------

INPUT_FILE = Path("results/uncertainty_results_mc_dropout.json")

OUTPUT_FILE = Path("results/failure_threshold_sensitivity.csv")

UNCERTAINTY_METRICS = [
    "predictive_variance",
    "predictive_entropy",
    "expected_entropy",
    "mutual_information",
]

FAILURE_THRESHOLDS = [0.50, 0.60, 0.70, 0.80]

EXPECTED_IMAGES = 150


# --------------------------------------------------
# Load results
# --------------------------------------------------

if not INPUT_FILE.exists():
    raise FileNotFoundError(
        f"Evaluation results not found: {INPUT_FILE}"
    )

with open(INPUT_FILE, "r", encoding="utf-8") as file:
    results = json.load(file)

if "per_image_results" not in results:
    raise ValueError("Missing per_image_results in input JSON.")

df = pd.DataFrame(results["per_image_results"])

if len(df) != EXPECTED_IMAGES:
    raise ValueError(
        f"Expected {EXPECTED_IMAGES} images, found {len(df)}."
    )

if "filename" not in df.columns:
    raise ValueError("Missing filename column.")

if df["filename"].duplicated().any():
    raise ValueError("Duplicate image filenames found.")

if "dice" not in df.columns or "uncertainty" not in df.columns:
    raise ValueError(
        "Required columns 'dice' and 'uncertainty' are missing."
    )


# --------------------------------------------------
# Validate Dice scores
# --------------------------------------------------

df["dice"] = pd.to_numeric(df["dice"], errors="coerce")

if not np.isfinite(df["dice"]).all():
    raise ValueError("Dice contains missing or non-finite values.")

if not df["dice"].between(0, 1).all():
    raise ValueError("Dice values must be between 0 and 1.")


# --------------------------------------------------
# Extract uncertainty measures
# --------------------------------------------------

for metric in UNCERTAINTY_METRICS:

    try:
        df[metric] = df["uncertainty"].apply(
            lambda item: item[metric]
        )
    except (KeyError, TypeError) as error:
        raise ValueError(
            f"Missing uncertainty measure: {metric}"
        ) from error

    df[metric] = pd.to_numeric(
        df[metric],
        errors="coerce"
    )

    if not np.isfinite(df[metric]).all():
        raise ValueError(
            f"{metric} contains missing or non-finite values."
        )

    if (df[metric] < 0).any():
        raise ValueError(
            f"{metric} contains negative uncertainty values."
        )


# --------------------------------------------------
# Failure threshold sensitivity analysis
# --------------------------------------------------

rows = []

print("=== FAILURE THRESHOLD SENSITIVITY ===")
print("Total images:", len(df))

for threshold in FAILURE_THRESHOLDS:

    y = (df["dice"] < threshold).astype(int)

    poor_count = int(y.sum())
    total_count = len(y)
    prevalence = float(y.mean())

    print(f"\nDice threshold: < {threshold:.2f}")
    print(f"Poor cases: {poor_count}/{total_count}")
    print(f"Prevalence: {prevalence:.4f}")

    if poor_count == 0 or poor_count == total_count:
        print(
            "AUROC/AP unavailable: "
            "only one class is present."
        )
        continue

    for metric in UNCERTAINTY_METRICS:

        scores = df[metric]

        auc = float(roc_auc_score(y, scores))
        ap = float(average_precision_score(y, scores))

        rows.append({
            "dice_threshold": threshold,
            "uncertainty_measure": metric,
            "total_images": total_count,
            "poor_cases": poor_count,
            "non_poor_cases": total_count - poor_count,
            "prevalence": prevalence,
            "auroc": auc,
            "average_precision": ap,
        })

        print(
            f"{metric:22s} "
            f"AUROC: {auc:.4f} "
            f"AP: {ap:.4f}"
        )


# --------------------------------------------------
# Save analysis
# --------------------------------------------------

if not rows:
    raise RuntimeError(
        "No valid threshold results were generated."
    )

OUTPUT_FILE.parent.mkdir(
    parents=True,
    exist_ok=True
)

output_df = pd.DataFrame(rows)

output_df.to_csv(
    OUTPUT_FILE,
    index=False
)

print("\n=== ANALYSIS COMPLETED ===")
print("Output:", OUTPUT_FILE)
print("Thresholds:", FAILURE_THRESHOLDS)
print("Uncertainty measures:", len(UNCERTAINTY_METRICS))
print("Total analysis rows:", len(output_df))

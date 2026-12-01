
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from scipy.stats import pearsonr, spearmanr
from tqdm import tqdm

from src.polyp.loaders import create_dataloaders
from src.polyp.model import build_model


ROOT = Path(__file__).resolve().parents[2]


def enable_dropout_only(model):
    """
    Enable dropout layers while keeping BatchNorm and other layers
    in evaluation mode.
    """
    model.eval()

    for module in model.modules():
        if isinstance(module, (nn.Dropout, nn.Dropout2d, nn.Dropout3d)):
            module.train()


def calculate_uncertainty(logits_samples):
    """
    Calculate predictive statistics from repeated stochastic logits.

    Args:
        logits_samples: Tensor with shape [passes, batch, 1, height, width].

    Returns:
        Mean probability, predictive variance, predictive entropy,
        expected entropy, and mutual information.
    """
    probabilities = torch.sigmoid(logits_samples)

    mean_probability = probabilities.mean(dim=0)
    predictive_variance = probabilities.var(dim=0, unbiased=False)

    epsilon = 1e-7

    predictive_entropy = -(
        mean_probability * torch.log(mean_probability + epsilon)
        + (1 - mean_probability)
        * torch.log(1 - mean_probability + epsilon)
    )

    sample_entropy = -(
        probabilities * torch.log(probabilities + epsilon)
        + (1 - probabilities) * torch.log(1 - probabilities + epsilon)
    )

    expected_entropy = sample_entropy.mean(dim=0)
    mutual_information = predictive_entropy - expected_entropy

    return {
        "mean_probability": mean_probability,
        "predictive_variance": predictive_variance,
        "predictive_entropy": predictive_entropy,
        "expected_entropy": expected_entropy,
        "mutual_information": mutual_information.clamp(min=0.0),
    }


def calculate_image_metrics(prediction, target, smooth=1e-6):
    prediction = prediction.flatten().float()
    target = target.flatten().float()

    tp = (prediction * target).sum().item()
    fp = (prediction * (1 - target)).sum().item()
    fn = ((1 - prediction) * target).sum().item()

    return {
        "dice": (2 * tp + smooth) / (2 * tp + fp + fn + smooth),
        "iou": (tp + smooth) / (tp + fp + fn + smooth),
        "precision": (tp + smooth) / (tp + fp + smooth),
        "recall": (tp + smooth) / (tp + fn + smooth),
    }


def safe_correlation(x, y, method="spearman"):
    """
    Return a correlation coefficient and p-value.
    Return None values when correlation cannot be calculated.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)

    valid = np.isfinite(x) & np.isfinite(y)
    x = x[valid]
    y = y[valid]

    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return {"coefficient": None, "p_value": None}

    if method == "spearman":
        result = spearmanr(x, y)
    else:
        result = pearsonr(x, y)

    return {
        "coefficient": float(result.statistic),
        "p_value": float(result.pvalue),
    }
def safe_mean(values):
    """
    Calculate a mean while safely handling an empty list.
    """
    values = [value for value in values if value is not None]

    if not values:
        return None

    return float(np.mean(values))



def evaluate_with_mc_dropout(
    model,
    test_loader,
    device,
    threshold,
    num_samples,
):
    image_results = []

    metric_names = ["dice", "iou", "precision", "recall"]

    uncertainty_names = [
        "predictive_variance",
        "predictive_entropy",
        "expected_entropy",
        "mutual_information",
    ]

    enable_dropout_only(model)

    with torch.inference_mode():
        for images, masks, filenames in tqdm(
            test_loader,
            desc=f"MC Dropout evaluation ({num_samples} passes)",
        ):
            images = images.to(device)
            masks = masks.to(device)

            logits_samples = []

            for _ in range(num_samples):
                logits = model(images)
                logits_samples.append(logits)

            logits_samples = torch.stack(logits_samples, dim=0)

            uncertainty = calculate_uncertainty(logits_samples)

            mean_probability = uncertainty["mean_probability"]
            predictions = (mean_probability >= threshold).float()

            for index, filename in enumerate(filenames):
                image_prediction = predictions[index]
                image_target = masks[index]

                metrics = calculate_image_metrics(
                    image_prediction,
                    image_target,
                )

                image_error = (image_prediction != image_target).float()

                image_uncertainty = {
                    name: uncertainty[name][index]
                    for name in uncertainty_names
                }

                uncertainty_summary = {
                    name: float(values.mean().item())
                    for name, values in image_uncertainty.items()
                }

                error_mask = image_error.bool()
                correct_mask = ~error_mask

                variance_map = image_uncertainty["predictive_variance"]

                mean_error_uncertainty = (
                    float(variance_map[error_mask].mean().item())
                    if error_mask.any()
                    else None
                )

                mean_correct_uncertainty = (
                    float(variance_map[correct_mask].mean().item())
                    if correct_mask.any()
                    else None
                )

                image_results.append({
                    "filename": filename,
                    **metrics,
                    "segmentation_error_rate": float(
                        image_error.mean().item()
                    ),
                    "uncertainty": uncertainty_summary,
                    "mean_variance_on_error_pixels": mean_error_uncertainty,
                    "mean_variance_on_correct_pixels": mean_correct_uncertainty,
                })

    if not image_results:
        raise ValueError("The test dataset contains no images.")

    summary = {}

    for metric in metric_names:
        summary[metric] = float(
            np.mean([item[metric] for item in image_results])
        )

    summary["mean_uncertainty"] = {
        name: float(
            np.mean([
                item["uncertainty"][name]
                for item in image_results
            ])
        )
        for name in uncertainty_names
    }

    summary["mean_variance_on_error_pixels"] = safe_mean([
        item["mean_variance_on_error_pixels"]
        for item in image_results
    ])

    summary["mean_variance_on_correct_pixels"] = safe_mean([
        item["mean_variance_on_correct_pixels"]
        for item in image_results
    ])

    error_rates = [
        item["segmentation_error_rate"]
        for item in image_results
    ]

    correlation_results = {}

    for name in uncertainty_names:
        uncertainty_values = [
            item["uncertainty"][name]
            for item in image_results
        ]

        correlation_results[name] = {
            "spearman": safe_correlation(
                uncertainty_values,
                error_rates,
                method="spearman",
            ),
            "pearson": safe_correlation(
                uncertainty_values,
                error_rates,
                method="pearson",
            ),
        }

    return {
        "number_of_images": len(image_results),
        "averaging": "macro per-image",
        "summary": summary,
        "uncertainty_error_correlations": correlation_results,
        "per_image_results": image_results,
    }

def main():
    parser = argparse.ArgumentParser(
        description="Evaluate MC Dropout uncertainty for PolypCheck."
    )

    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Path to the MC Dropout checkpoint.",
    )

    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Optional experiment configuration YAML.",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional output JSON path.",
    )

    args = parser.parse_args()

    checkpoint_path = args.checkpoint
    if not checkpoint_path.is_absolute():
        checkpoint_path = ROOT / checkpoint_path

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
        )

    experiment_name = checkpoint_path.stem.replace("_best", "")

    config_path = args.config
    if config_path is None:
        config_path = ROOT / "configs" / f"{experiment_name}.yaml"
    elif not config_path.is_absolute():
        config_path = ROOT / config_path

    if not config_path.exists():
        raise FileNotFoundError(f"Config not found: {config_path}")

    output_path = args.output
    if output_path is None:
        output_path = ROOT / "results" / (
            f"uncertainty_results_{experiment_name}.json"
        )
    elif not output_path.is_absolute():
        output_path = ROOT / output_path

        torch.manual_seed(42)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
        torch.set_num_threads(4)
    print(f"Evaluation device: {device}")
    print(f"Experiment: {experiment_name}")
    print(f"Checkpoint: {checkpoint_path}")

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False,
    )

    experiment_config = checkpoint["config"]

    dropout_probability = experiment_config["model"].get(
        "dropout_probability", 0.0
    )

    if dropout_probability <= 0.0:
        raise ValueError(
            "This evaluator requires a checkpoint trained with dropout."
        )

    threshold = experiment_config["evaluation"]["threshold"]
    num_samples = experiment_config["evaluation"]["mc_dropout"][
        "num_samples"
    ]

    if num_samples < 2:
        raise ValueError("MC Dropout requires at least two samples.")

    _, _, test_loader = create_dataloaders(config_path)

    model = build_model(
        pretrained=False,
        dropout_probability=dropout_probability,
    ).to(device)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    results = evaluate_with_mc_dropout(
        model=model,
        test_loader=test_loader,
        device=device,
        threshold=threshold,
        num_samples=num_samples,
    )

    return float(np.mean(values))

    results["experiment"] = experiment_name
    results["evaluation_device"] = str(device)
    results["checkpoint_epoch"] = checkpoint["epoch"]
    results["threshold"] = threshold
    results["mc_dropout_samples"] = num_samples

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=4)

    print("\n=== MC Dropout Evaluation Results ===")
    print(f"Images evaluated: {results['number_of_images']}")
    print(f"MC samples per image: {num_samples}")

    print("\nSegmentation metrics:")
    for metric in ["dice", "iou", "precision", "recall"]:
        print(f"{metric.capitalize()}: {results['summary'][metric]:.4f}")

    print("\nUncertainty-error correlations (Spearman):")
    for name, values in results["uncertainty_error_correlations"].items():
        coefficient = values["spearman"]["coefficient"]
        print(f"{name}: {coefficient}")

    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()



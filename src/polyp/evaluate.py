
import argparse
import json
from pathlib import Path

import torch
from tqdm import tqdm

from src.polyp.loaders import create_dataloaders
from src.polyp.model import build_model


ROOT = Path(__file__).resolve().parents[2]


def calculate_image_metrics(logits, targets, threshold=0.5, smooth=1e-6):
    probabilities = torch.sigmoid(logits)
    predictions = (probabilities >= threshold).float()

    predictions = predictions.flatten()
    targets = targets.float().flatten()

    tp = (predictions * targets).sum().item()
    fp = (predictions * (1 - targets)).sum().item()
    fn = ((1 - predictions) * targets).sum().item()

    return {
        "dice": (2 * tp + smooth) / (2 * tp + fp + fn + smooth),
        "iou": (tp + smooth) / (tp + fp + fn + smooth),
        "precision": (tp + smooth) / (tp + fp + smooth),
        "recall": (tp + smooth) / (tp + fn + smooth),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate a PolypCheck model checkpoint."
    )

    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Path to the model checkpoint.",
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
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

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
            f"internal_test_results_{experiment_name}.json"
        )
    elif not output_path.is_absolute():
        output_path = ROOT / output_path

    torch.manual_seed(42)
    torch.set_num_threads(4)

    device = torch.device("cpu")
    print(f"Evaluation device: {device}")
    print(f"Experiment: {experiment_name}")
    print(f"Checkpoint: {checkpoint_path}")

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False,
    )

    experiment_config = checkpoint["config"]

    threshold = experiment_config["evaluation"]["threshold"]
    dropout_probability = experiment_config["model"].get(
      "dropout_probability", 0.0
    )

    _, _, test_loader = create_dataloaders(config_path)

    model = build_model(
      pretrained=False,
      dropout_probability=dropout_probability,
    ).to(device)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    image_results = []

    with torch.inference_mode():
        for images, masks, filenames in tqdm(
            test_loader,
            desc="Evaluating internal test set",
        ):
            images = images.to(device)
            masks = masks.to(device)

            logits = model(images)

            for index, filename in enumerate(filenames):
                metrics = calculate_image_metrics(
                    logits[index],
                    masks[index],
                    threshold=threshold,
                )

                image_results.append({
                    "filename": filename,
                    **metrics,
                })

    metric_names = ["dice", "iou", "precision", "recall"]

    summary = {
        metric: sum(item[metric] for item in image_results)
        / len(image_results)
        for metric in metric_names
    }

    results = {
        "experiment": experiment_name,
        "evaluation_device": str(device),
        "checkpoint_epoch": checkpoint["epoch"],
        "threshold": threshold,
        "number_of_images": len(image_results),
        "averaging": "macro per-image",
        "summary": summary,
        "per_image_results": image_results,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=4)

    print("\n=== Internal Test Results ===")
    print(f"Images evaluated: {len(image_results)}")

    for metric, value in summary.items():
        print(f"{metric.capitalize()}: {value:.4f}")

    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()

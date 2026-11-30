
import json
from pathlib import Path

import torch
import yaml
from tqdm import tqdm

from src.polyp.loaders import create_dataloaders
from src.polyp.model import build_model


ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT_PATH = ROOT / "results" / "checkpoints" / "baseline_best.pth"
OUTPUT_PATH = ROOT / "results" / "internal_test_results_local.json"


def calculate_image_metrics(logits, targets, threshold=0.5, smooth=1e-6):
    probabilities = torch.sigmoid(logits)
    predictions = (probabilities >= threshold).float()

    predictions = predictions.flatten()
    targets = targets.float().flatten()

    tp = (predictions * targets).sum().item()
    fp = (predictions * (1 - targets)).sum().item()
    fn = ((1 - predictions) * targets).sum().item()

    dice = (2 * tp + smooth) / (2 * tp + fp + fn + smooth)
    iou = (tp + smooth) / (tp + fp + fn + smooth)
    precision = (tp + smooth) / (tp + fp + smooth)
    recall = (tp + smooth) / (tp + fn + smooth)

    return {
        "dice": dice,
        "iou": iou,
        "precision": precision,
        "recall": recall,
    }


def main():
    torch.manual_seed(42)
    torch.set_num_threads(4)

    device = torch.device("cpu")
    print(f"Evaluation device: {device}")

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=device,
        weights_only=False,
    )

    config = checkpoint["config"]
    threshold = config["evaluation"]["threshold"]

    _, _, test_loader = create_dataloaders()

    model = build_model(pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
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
        "experiment": "baseline",
        "evaluation_device": "cpu",
        "checkpoint_epoch": checkpoint["epoch"],
        "threshold": threshold,
        "number_of_images": len(image_results),
        "averaging": "macro per-image",
        "summary": summary,
        "per_image_results": image_results,
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_PATH, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=4)

    print("\n=== Internal Test Results ===")
    print(f"Images evaluated: {len(image_results)}")

    for metric, value in summary.items():
        print(f"{metric.capitalize()}: {value:.4f}")

    print(f"\nResults saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()

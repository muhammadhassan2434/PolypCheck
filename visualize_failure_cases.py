
import json
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

from src.polyp.data import (
    KvasirDataset,
    IMAGENET_MEAN,
    IMAGENET_STD,
)
from src.polyp.model import build_model


ROOT = Path(__file__).resolve().parent

CHECKPOINT_PATH = ROOT / "results/checkpoints/mc_dropout_best.pth"
RESULTS_PATH = ROOT / "results/uncertainty_results_mc_dropout.json"
CONFIG_PATH = ROOT / "configs/mc_dropout.yaml"

IMAGE_DIR = ROOT / "data/raw/kvasir-seg/images"
MASK_DIR = ROOT / "data/raw/kvasir-seg/masks"

OUTPUT_DIR = ROOT / "results/figures"

NUM_CASES = 6


def calculate_uncertainty(logits_samples):
    probabilities = torch.sigmoid(logits_samples)

    mean_probability = probabilities.mean(dim=0)
    predictive_variance = probabilities.var(
        dim=0, unbiased=False
    )

    epsilon = 1e-7

    predictive_entropy = -(
        mean_probability * torch.log(mean_probability + epsilon)
        + (1 - mean_probability)
        * torch.log(1 - mean_probability + epsilon)
    )

    sample_entropy = -(
        probabilities * torch.log(probabilities + epsilon)
        + (1 - probabilities)
        * torch.log(1 - probabilities + epsilon)
    )

    expected_entropy = sample_entropy.mean(dim=0)

    mutual_information = (
        predictive_entropy - expected_entropy
    ).clamp(min=0.0)

    return {
        "mean_probability": mean_probability,
        "predictive_variance": predictive_variance,
        "predictive_entropy": predictive_entropy,
        "expected_entropy": expected_entropy,
        "mutual_information": mutual_information,
    }


def calculate_dice(prediction, target):
    prediction = prediction.astype(bool)
    target = target.astype(bool)

    intersection = np.logical_and(
        prediction, target
    ).sum()

    return float(
        (2 * intersection + 1e-6)
        / (prediction.sum() + target.sum() + 1e-6)
    )


def restore_image(image_tensor):
    image = image_tensor.cpu().numpy().transpose(1, 2, 0)

    image = (
        image * IMAGENET_STD + IMAGENET_MEAN
    )

    return np.clip(image, 0, 1)


def main():
    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(CHECKPOINT_PATH)

    if not RESULTS_PATH.exists():
        raise FileNotFoundError(RESULTS_PATH)

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location="cpu",
        weights_only=False,
    )

    config = checkpoint["config"]

    dropout_probability = config["model"]["dropout_probability"]
    threshold = config["evaluation"]["threshold"]
    num_samples = config["evaluation"]["mc_dropout"]["num_samples"]
    image_size = config["data"]["image_size"]

    if num_samples != 30:
        raise ValueError(
            f"Expected 30 MC passes, found {num_samples}"
        )

    with open(RESULTS_PATH, "r", encoding="utf-8") as file:
        saved_results = json.load(file)

    worst_cases = sorted(
        saved_results["per_image_results"],
        key=lambda item: item["dice"],
    )[:NUM_CASES]

    filenames = [
        item["filename"] for item in worst_cases
    ]

    original_metrics = {
        item["filename"]: item
        for item in worst_cases
    }

    dataset = KvasirDataset(
        image_dir=IMAGE_DIR,
        mask_dir=MASK_DIR,
        filenames=filenames,
        image_size=image_size,
        augment=False,
    )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    if device.type == "cpu":
        torch.set_num_threads(4)

    torch.manual_seed(42)

    if device.type == "cuda":
        torch.cuda.manual_seed_all(42)

    print("Device:", device)
    print("Checkpoint epoch:", checkpoint["epoch"])
    print("Dropout probability:", dropout_probability)
    print("MC passes:", num_samples)
    print("Threshold:", threshold)

    model = build_model(
        pretrained=False,
        dropout_probability=dropout_probability,
    ).to(device)

    model.load_state_dict(checkpoint["model_state_dict"])

    model.eval()

    for module in model.modules():
        if isinstance(
            module,
            (nn.Dropout, nn.Dropout2d, nn.Dropout3d),
        ):
            module.train()

    visual_data = []

    with torch.inference_mode():
        for index in range(len(dataset)):
            image_tensor, mask_tensor, filename = dataset[index]

            image_batch = image_tensor.unsqueeze(0).to(device)

            logits_samples = []

            for _ in range(num_samples):
                logits_samples.append(model(image_batch))

            logits_samples = torch.stack(
                logits_samples, dim=0
            )

            uncertainty = calculate_uncertainty(
                logits_samples
            )

            probability = (
                uncertainty["mean_probability"][0, 0]
                .cpu().numpy()
            )

            prediction = probability >= threshold

            target = (
                mask_tensor[0].cpu().numpy() >= 0.5
            )

            error = prediction != target

            false_positive = prediction & ~target
            false_negative = ~prediction & target

            original = restore_image(image_tensor)

            variance_map = (
                uncertainty["predictive_variance"][0, 0]
                .cpu().numpy()
            )

            entropy_map = (
                uncertainty["expected_entropy"][0, 0]
                .cpu().numpy()
            )

            mi_map = (
                uncertainty["mutual_information"][0, 0]
                .cpu().numpy()
            )

            dice_rerun = calculate_dice(
                prediction, target
            )

            saved = original_metrics[filename]

            visual_data.append({
                "filename": filename,
                "original": original,
                "target": target,
                "prediction": prediction,
                "error": error,
                "false_positive": false_positive,
                "false_negative": false_negative,
                "variance": variance_map,
                "expected_entropy": entropy_map,
                "mutual_information": mi_map,
                "dice_original_json": saved["dice"],
                "dice_visual_rerun": dice_rerun,
                "uncertainty_summary": saved["uncertainty"],
            })

            print(
                f"{index + 1}/6 | {filename} | "
                f"Original JSON Dice: {saved['dice']:.4f} | "
                f"New MC Dice: {dice_rerun:.4f}"
            )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(
        NUM_CASES,
        6,
        figsize=(19, 19),
    )

    column_titles = [
        "Original image",
        "Ground truth",
        "Prediction",
        "FP / FN errors",
        "Predictive variance",
        "Expected entropy",
    ]

    for col, title in enumerate(column_titles):
        axes[0, col].set_title(
            title,
            fontsize=11,
            fontweight="bold",
        )

    variance_images = []
    entropy_images = []

    for row, item in enumerate(visual_data):
        axes[row, 0].imshow(item["original"])
        axes[row, 1].imshow(
            item["target"], cmap="gray", vmin=0, vmax=1
        )
        axes[row, 2].imshow(
            item["prediction"], cmap="gray", vmin=0, vmax=1
        )

        error_overlay = np.zeros(
            (*item["target"].shape, 3),
            dtype=np.float32,
        )

        # False positives: red
        error_overlay[item["false_positive"]] = [1, 0, 0]

        # False negatives: blue
        error_overlay[item["false_negative"]] = [0, 0.4, 1]

        axes[row, 3].imshow(item["original"])
        axes[row, 3].imshow(
            error_overlay,
            alpha=0.65,
        )

        variance_images.append(
            axes[row, 4].imshow(
                item["variance"],
                cmap="magma",
                vmin=0,
                vmax=0.25,
            )
        )

        entropy_images.append(
            axes[row, 5].imshow(
                item["expected_entropy"],
                cmap="magma",
                vmin=0,
                vmax=np.log(2),
            )
        )

        axes[row, 0].set_ylabel(
            f"Case {row + 1}\n"
            f"JSON Dice: {item['dice_original_json']:.3f}\n"
            f"Rerun Dice: {item['dice_visual_rerun']:.3f}",
            fontsize=9,
        )

        for ax in axes[row]:
            ax.set_xticks([])
            ax.set_yticks([])

    fig.colorbar(
        variance_images[-1],
        ax=axes[:, 4].tolist(),
        fraction=0.035,
        pad=0.02,
        label="Predictive variance",
    )

    fig.colorbar(
        entropy_images[-1],
        ax=axes[:, 5].tolist(),
        fraction=0.035,
        pad=0.02,
        label="Expected entropy (nats)",
    )

    fig.suptitle(
        "PolypCheck: Six Worst Internal Test Cases\n"
        "MC Dropout (30 passes), threshold = 0.5",
        fontsize=15,
        fontweight="bold",
    )

    plt.subplots_adjust(
        left=0.12,
        right=0.95,
        top=0.93,
        bottom=0.03,
        wspace=0.12,
        hspace=0.18,
    )

    figure_path = (
        OUTPUT_DIR / "failure_cases_mc_dropout.png"
    )

    fig.savefig(
        figure_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    arrays = {}
    metadata = []

    for index, item in enumerate(visual_data, start=1):
        prefix = f"case_{index}_"

        for key in [
            "original",
            "target",
            "prediction",
            "error",
            "variance",
            "expected_entropy",
            "mutual_information",
        ]:
            arrays[prefix + key] = item[key]

        metadata.append({
            "filename": item["filename"],
            "original_json_dice": item["dice_original_json"],
            "visual_rerun_dice": item["dice_visual_rerun"],
            "uncertainty_summary": item["uncertainty_summary"],
        })

    np.savez_compressed(
        OUTPUT_DIR / "failure_case_maps.npz",
        **arrays,
    )

    with open(
        OUTPUT_DIR / "failure_case_metadata.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(metadata, file, indent=4)

    print("\nVISUALIZATION COMPLETE")
    print("Figure:", figure_path)
    print("Pixel maps:", OUTPUT_DIR / "failure_case_maps.npz")
    print("Metadata:", OUTPUT_DIR / "failure_case_metadata.json")


if __name__ == "__main__":
    main()

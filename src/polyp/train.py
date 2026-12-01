
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.optim as optim
import yaml
from tqdm import tqdm

from src.polyp.loaders import create_dataloaders
from src.polyp.model import build_model
from src.polyp.losses import DiceBCELoss
from src.polyp.metrics import calculate_metrics


ROOT = Path(__file__).resolve().parents[2]
CONFIG_FILE = ROOT / "configs" / "baseline.yaml"


def load_config(config_path):
    with open(config_path, "r", encoding="utf-8") as file:
        return yaml.safe_load(file)

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_one_epoch(model, loader, loss_function, optimizer, device, max_batches=None):
    model.train()

    total_loss = 0.0
    total_dice = 0.0
    total_iou = 0.0
    total_samples = 0

    progress = tqdm(loader, desc="Training")

    for batch_index, (images, masks, _) in enumerate(progress):
        if max_batches is not None and batch_index >= max_batches:
            break

        images = images.to(device)
        masks = masks.to(device)

        optimizer.zero_grad(set_to_none=True)

        logits = model(images)
        loss = loss_function(logits, masks)

        loss.backward()
        optimizer.step()

        batch_size = images.size(0)
        metrics = calculate_metrics(logits.detach(), masks)

        total_loss += loss.item() * batch_size
        total_dice += metrics["dice"] * batch_size
        total_iou += metrics["iou"] * batch_size
        total_samples += batch_size

        progress.set_postfix(loss=f"{loss.item():.4f}")

    return {
        "loss": total_loss / total_samples,
        "dice": total_dice / total_samples,
        "iou": total_iou / total_samples,
    }


def validate_one_epoch(model, loader, loss_function, device, max_batches=None):
    model.eval()

    total_loss = 0.0
    total_dice = 0.0
    total_iou = 0.0
    total_samples = 0

    with torch.inference_mode():
        progress = tqdm(loader, desc="Validation")

        for batch_index, (images, masks, _) in enumerate(progress):
            if max_batches is not None and batch_index >= max_batches:
                break

            images = images.to(device)
            masks = masks.to(device)

            logits = model(images)
            loss = loss_function(logits, masks)

            batch_size = images.size(0)
            metrics = calculate_metrics(logits, masks)

            total_loss += loss.item() * batch_size
            total_dice += metrics["dice"] * batch_size
            total_iou += metrics["iou"] * batch_size
            total_samples += batch_size

    return {
        "loss": total_loss / total_samples,
        "dice": total_dice / total_samples,
        "iou": total_iou / total_samples,
    }


def main(smoke_test=False, config_path=CONFIG_FILE):
    config = load_config(config_path)

    seed = config["seed"]
    set_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training device: {device}")

    if device.type == "cpu" and not smoke_test:
        raise RuntimeError(
            "Full training on CPU is disabled. Use Kaggle or Colab GPU."
        )

    train_loader, validation_loader, _ = create_dataloaders(config_path)

    dropout_probability = config["model"].get("dropout_probability", 0.0)

    model = build_model(
      pretrained=True,
      dropout_probability=dropout_probability,
    ).to(device)
    loss_function = DiceBCELoss()

    optimizer = optim.AdamW(
        model.parameters(),
        lr=config["training"]["learning_rate"],
        weight_decay=config["training"]["weight_decay"],
    )

    scheduler_config = config["training"]["scheduler"]

    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=scheduler_config["factor"],
        patience=scheduler_config["patience"],
    )

    checkpoint_dir = ROOT / "results" / "checkpoints"
    checkpoint_path = checkpoint_dir / f'{config["experiment_name"]}_best.pth'
    history_file = ROOT / "results" / f'{config["experiment_name"]}_history.json'

    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    best_val_dice = -1.0
    epochs_without_improvement = 0
    history = []

    epochs = 1 if smoke_test else config["training"]["epochs"]
    max_batches = 2 if smoke_test else None

    for epoch in range(epochs):
        print(f"\nEpoch {epoch + 1}/{epochs}")

        train_metrics = train_one_epoch(
            model, train_loader, loss_function, optimizer, device, max_batches
        )

        val_metrics = validate_one_epoch(
            model, validation_loader, loss_function, device, max_batches
        )

        scheduler.step(val_metrics["dice"])

        current_lr = optimizer.param_groups[0]["lr"]

        epoch_results = {
            "epoch": epoch + 1,
            "learning_rate": current_lr,
            "train": train_metrics,
            "validation": val_metrics,
        }

        history.append(epoch_results)

        print(f"Train metrics: {train_metrics}")
        print(f"Validation metrics: {val_metrics}")

        if not smoke_test and val_metrics["dice"] > best_val_dice:
            best_val_dice = val_metrics["dice"]
            epochs_without_improvement = 0

            torch.save(
                {
                    "epoch": epoch + 1,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "best_val_dice": best_val_dice,
                    "config": config,
                },
                checkpoint_path,
            )

            print("Best model checkpoint saved.")

        elif not smoke_test:
            epochs_without_improvement += 1

        if not smoke_test:
            with open(history_file, "w", encoding="utf-8") as file:
                json.dump(history, file, indent=4)

        if not smoke_test and epochs_without_improvement >= config["training"]["early_stopping_patience"]:
            print("Early stopping triggered.")
            break

    if smoke_test:
        print("\nSmoke test completed. No checkpoint or history saved.")
    else:
        print("\nTraining completed.")
        print(f"Best validation Dice: {best_val_dice:.4f}")
        print(f"Checkpoint: {checkpoint_path}")
        print(f"History: {history_file}")



if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run one epoch with only two batches for pipeline verification.",
    )

    parser.add_argument(
        "--config",
        type=Path,
        default=CONFIG_FILE,
        help="Path to the experiment configuration YAML file.",
    )

    args = parser.parse_args()

    main(
        smoke_test=args.smoke_test,
        config_path=args.config,
    )

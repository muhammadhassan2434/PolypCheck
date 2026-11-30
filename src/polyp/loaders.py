
import json
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader

from src.polyp.data import KvasirDataset


ROOT = Path(__file__).resolve().parents[2]

IMAGE_DIR = ROOT / "data" / "raw" / "kvasir-seg" / "images"
MASK_DIR = ROOT / "data" / "raw" / "kvasir-seg" / "masks"
SPLIT_FILE = ROOT / "splits" / "kvasir_split.json"
CONFIG_FILE = ROOT / "configs" / "baseline.yaml"


def create_dataloaders(config_path=None):
    if config_path is None:
        config_path = CONFIG_FILE

    with open(config_path, encoding="utf-8") as file:
        config = yaml.safe_load(file)

    with open(SPLIT_FILE, encoding="utf-8") as file:
        splits = json.load(file)

    batch_size = config["data"]["batch_size"]
    num_workers = config["data"]["num_workers"]
    seed = config["seed"]

    train_dataset = KvasirDataset(
        IMAGE_DIR,
        MASK_DIR,
        splits["train"],
        augment=config["data"].get("augmentation", False),
    )

    validation_dataset = KvasirDataset(
        IMAGE_DIR, MASK_DIR, splits["validation"]
    )

    test_dataset = KvasirDataset(
        IMAGE_DIR, MASK_DIR, splits["test"]
    )

    generator = torch.Generator()
    generator.manual_seed(seed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        generator=generator,
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )

    return train_loader, validation_loader, test_loader


if __name__ == "__main__":
    train_loader, validation_loader, test_loader = create_dataloaders()

    print("=== DataLoader Summary ===")
    print(f"Training batches:   {len(train_loader)}")
    print(f"Validation batches: {len(validation_loader)}")
    print(f"Test batches:       {len(test_loader)}")

    images, masks, filenames = next(iter(train_loader))

    print("\n=== First Training Batch ===")
    print("Images shape:", images.shape)
    print("Masks shape:", masks.shape)
    print("Image dtype:", images.dtype)
    print("Mask dtype:", masks.dtype)
    print("Filenames:", filenames[:3])

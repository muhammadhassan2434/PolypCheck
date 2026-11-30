
import json
from pathlib import Path

import torch

from src.polyp.data import KvasirDataset


ROOT = Path(__file__).resolve().parents[1]


def test_kvasir_dataset_pipeline():
    split_file = ROOT / "splits" / "kvasir_split.json"

    with open(split_file, encoding="utf-8") as file:
        splits = json.load(file)

    image_dir = ROOT / "data" / "raw" / "kvasir-seg" / "images"
    mask_dir = ROOT / "data" / "raw" / "kvasir-seg" / "masks"

    dataset = KvasirDataset(
        image_dir=image_dir,
        mask_dir=mask_dir,
        filenames=splits["train"][:5],
    )

    assert len(dataset) == 5

    image, mask, filename = dataset[0]

    assert image.shape == (3, 256, 256)
    assert mask.shape == (1, 256, 256)

    assert image.dtype == torch.float32
    assert mask.dtype == torch.float32

    assert torch.isfinite(image).all()
    assert torch.isfinite(mask).all()

    assert mask.min().item() == 0.0
    assert mask.max().item() == 1.0

    assert set(torch.unique(mask).tolist()).issubset({0.0, 1.0})

    assert filename in splits["train"]



def test_kvasir_dataset_with_augmentation():
    split_file = ROOT / "splits" / "kvasir_split.json"

    with open(split_file, encoding="utf-8") as file:
        splits = json.load(file)

    image_dir = ROOT / "data" / "raw" / "kvasir-seg" / "images"
    mask_dir = ROOT / "data" / "raw" / "kvasir-seg" / "masks"

    dataset = KvasirDataset(
        image_dir=image_dir,
        mask_dir=mask_dir,
        filenames=splits["train"][:5],
        augment=True,
    )

    assert len(dataset) == 5
    assert dataset.transform is not None

    for index in range(len(dataset)):
        image, mask, filename = dataset[index]

        assert image.shape == (3, 256, 256)
        assert mask.shape == (1, 256, 256)

        assert image.dtype == torch.float32
        assert mask.dtype == torch.float32

        assert torch.isfinite(image).all()
        assert torch.isfinite(mask).all()

        assert set(torch.unique(mask).tolist()).issubset({0.0, 1.0})

        assert filename in splits["train"]


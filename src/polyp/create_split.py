
import json
import random
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]

IMAGE_DIR = ROOT / "data" / "raw" / "kvasir-seg" / "images"
MASK_DIR = ROOT / "data" / "raw" / "kvasir-seg" / "masks"

OUTPUT_FILE = ROOT / "splits" / "kvasir_split.json"

SEED = 42


def main():
    image_files = sorted(
        path.name for path in IMAGE_DIR.glob("*.jpg")
    )

    mask_files = {
        path.name for path in MASK_DIR.glob("*.jpg")
    }

    if len(image_files) != 1000:
        raise ValueError(
            f"Expected 1000 images, found {len(image_files)}"
        )

    missing_masks = [
        name for name in image_files if name not in mask_files
    ]

    if missing_masks:
        raise ValueError(
            f"{len(missing_masks)} images have no matching masks"
        )

    random.Random(SEED).shuffle(image_files)

    train = image_files[:700]
    validation = image_files[700:850]
    test = image_files[850:]

    # Verify that the splits do not overlap.
    assert len(set(train) & set(validation)) == 0
    assert len(set(train) & set(test)) == 0
    assert len(set(validation) & set(test)) == 0

    split_data = {
        "dataset": "Kvasir-SEG",
        "seed": SEED,
        "split_ratio": {
            "train": 0.70,
            "validation": 0.15,
            "test": 0.15,
        },
        "mask_threshold": 128,
        "mask_positive_rule": "pixel_value >= 128",
        "train": train,
        "validation": validation,
        "test": test,
    }

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
        json.dump(split_data, file, indent=4)

    print("=== Dataset Split Created ===")
    print(f"Training images:   {len(train)}")
    print(f"Validation images: {len(validation)}")
    print(f"Test images:       {len(test)}")
    print(f"Random seed:       {SEED}")
    print(f"Output:            {OUTPUT_FILE}")

    print("\nSplit overlap: 0")
    print("All images have matching masks.")


if __name__ == "__main__":
    main()

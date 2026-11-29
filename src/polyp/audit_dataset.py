
from pathlib import Path
from collections import Counter

import cv2
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_DIR = PROJECT_ROOT / "data" / "raw" / "kvasir-seg"

IMAGE_DIR = DATASET_DIR / "images"
MASK_DIR = DATASET_DIR / "masks"

VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


def get_files(directory):
    return sorted(
        file for file in directory.iterdir()
        if file.is_file() and file.suffix.lower() in VALID_EXTENSIONS
    )


def main():
    print("=== Kvasir-SEG Dataset Audit ===\n")

    if not IMAGE_DIR.exists() or not MASK_DIR.exists():
        print("ERROR: Images or masks directory not found.")
        return

    images = get_files(IMAGE_DIR)
    masks = get_files(MASK_DIR)

    print(f"Images found: {len(images)}")
    print(f"Masks found:  {len(masks)}")

    image_map = {file.stem: file for file in images}
    mask_map = {file.stem: file for file in masks}

    image_names = set(image_map)
    mask_names = set(mask_map)

    missing_masks = sorted(image_names - mask_names)
    missing_images = sorted(mask_names - image_names)

    print(f"\nImages without masks: {len(missing_masks)}")
    print(f"Masks without images: {len(missing_images)}")

    if missing_masks:
        print("Examples:", missing_masks[:5])

    if missing_images:
        print("Examples:", missing_images[:5])

    matched_names = sorted(image_names & mask_names)

    unreadable_images = []
    unreadable_masks = []
    dimension_mismatches = []

    image_dimensions = Counter()
    mask_dimensions = Counter()
    mask_value_counts = Counter()
    mask_value_files = Counter()

    for name in matched_names:
        image_path = image_map[name]
        mask_path = mask_map[name]

        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

        if image is None:
            unreadable_images.append(image_path.name)
            continue

        if mask is None:
            unreadable_masks.append(mask_path.name)
            continue

        image_height, image_width = image.shape[:2]
        mask_height, mask_width = mask.shape[:2]

        image_dimensions[(image_width, image_height)] += 1
        mask_dimensions[(mask_width, mask_height)] += 1

        if (image_height, image_width) != (mask_height, mask_width):
            dimension_mismatches.append(
                (name, image.shape, mask.shape)
            )

        unique_values = np.unique(mask)

        for value in unique_values:
            mask_value_files[int(value)] += 1

        mask_value_counts[len(unique_values)] += 1

    print("\n=== File Integrity ===")
    print(f"Unreadable images: {len(unreadable_images)}")
    print(f"Unreadable masks:  {len(unreadable_masks)}")

    print("\n=== Dimensions ===")
    print("Most common image dimensions (width, height):")
    for dimensions, count in image_dimensions.most_common(10):
        print(f"  {dimensions}: {count} files")

    print("\nMost common mask dimensions (width, height):")
    for dimensions, count in mask_dimensions.most_common(10):
        print(f"  {dimensions}: {count} files")

    print(f"\nDimension mismatches: {len(dimension_mismatches)}")

    if dimension_mismatches:
        print("Examples:")
        for item in dimension_mismatches[:5]:
            print(" ", item)

    print("\n=== Mask Pixel Values ===")
    print("Number of distinct pixel values found across masks:",
          len(mask_value_files))

    print("Pixel values and number of masks containing each value:")
    for value, count in sorted(mask_value_files.items()):
        print(f"  {value}: {count} masks")

    print("\nNumber of unique values per mask:")
    for unique_count, file_count in sorted(mask_value_counts.items()):
        print(f"  {unique_count} unique values: {file_count} masks")

    print("\n=== Audit Complete ===")


if __name__ == "__main__":
    main()

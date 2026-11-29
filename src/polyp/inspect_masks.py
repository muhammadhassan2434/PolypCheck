
from pathlib import Path
from collections import Counter

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
MASK_DIR = ROOT / "data" / "raw" / "kvasir-seg" / "masks"

pixel_counts = Counter()
extensions = Counter()

total_pixels = 0
mask_count = 0

for path in sorted(MASK_DIR.iterdir()):
    if not path.is_file():
        continue

    extensions[path.suffix.lower()] += 1

    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)

    if mask is None:
        continue

    mask_count += 1
    values, counts = np.unique(mask, return_counts=True)

    for value, count in zip(values, counts):
        pixel_counts[int(value)] += int(count)

    total_pixels += mask.size

print("=== Mask Pixel Inspection ===")
print(f"Masks inspected: {mask_count}")
print(f"Total pixels: {total_pixels:,}")

print("\nFile extensions:")
for extension, count in extensions.items():
    print(f"{extension}: {count}")

print("\nPixel value distribution:")
for value, count in sorted(pixel_counts.items()):
    percentage = count / total_pixels * 100
    print(f"{value:3}: {count:15,} pixels ({percentage:.4f}%)")

background = sum(
    count for value, count in pixel_counts.items() if value <= 8
)

foreground = sum(
    count for value, count in pixel_counts.items() if value >= 246
)

print("\n=== Binary Threshold Check ===")
print(f"Near-background pixels (0-8): {background:,}")
print(f"Near-foreground pixels (246-255): {foreground:,}")
print(f"Total classified pixels: {background + foreground:,}")
print(f"Other pixels: {total_pixels - background - foreground:,}")

print("\nForeground percentage:")
print(f"{foreground / total_pixels * 100:.4f}%")

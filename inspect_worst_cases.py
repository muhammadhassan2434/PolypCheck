
import json
from pathlib import Path

file_path = Path("results/uncertainty_results_mc_dropout.json")

with open(file_path, "r", encoding="utf-8") as f:
    data = json.load(f)

results = data["per_image_results"]

results = sorted(results, key=lambda x: x["dice"])

print("SIX WORST SEGMENTATION CASES")
print("=" * 75)

for i, item in enumerate(results[:6], start=1):
    print(f"\nExample {i}")
    print("Filename:", item["filename"])
    print("Dice:", item["dice"])
    print("IoU:", item["iou"])
    print("Precision:", item["precision"])
    print("Recall:", item["recall"])
    print("Uncertainty:", item["uncertainty"])


import json
from pathlib import Path

project = Path(".")
result_file = project / "results/uncertainty_results_mc_dropout.json"
split_file = project / "splits/kvasir_split.json"

with open(result_file, "r", encoding="utf-8") as f:
    data = json.load(f)

with open(split_file, "r", encoding="utf-8") as f:
    split = json.load(f)

images = sorted((project / "data/raw/kvasir-seg/images").glob("*"))
masks = sorted((project / "data/raw/kvasir-seg/masks").glob("*"))

image_names = {p.name for p in images}
mask_names = {p.name for p in masks}

print("RAW IMAGE COUNT:", len(images))
print("RAW MASK COUNT:", len(masks))

print("\nSIX WORST CASE FILE CHECK")
print("=" * 65)

for item in sorted(
    data["per_image_results"],
    key=lambda x: x["dice"]
)[:6]:

    filename = item["filename"]
    mask_filename = Path(filename).stem + ".jpg"

    print("\n", filename)
    print("Image exists:", filename in image_names)
    print("Mask exists:", mask_filename in mask_names)

import csv
import json
import random
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]

ANNOTATION_PATH = PROJECT_ROOT / "data/raw/annotations/instances_val2017.json"
MANIFEST_PATH = PROJECT_ROOT / "data/subset/selected_images.csv"
IMAGE_DIR = PROJECT_ROOT / "data/subset/images"
OUTPUT_DIR = PROJECT_ROOT / "results/visualizations"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MIN_AREA_RATIO = 0.01
RANDOM_SEED = 42

# Load annotations
with open(ANNOTATION_PATH, "r") as f:
    coco = json.load(f)

images_by_id = {img["id"]: img for img in coco["images"]}
annotations_by_image = defaultdict(list)

for ann in coco["annotations"]:
    annotations_by_image[ann["image_id"]].append(ann)

category_names = {
    cat["id"]: cat["name"] for cat in coco["categories"]
}

# Load selected images
with open(MANIFEST_PATH, newline="") as f:
    selected = list(csv.DictReader(f))

print("===== SUBSET VALIDATION =====")
print("Manifest rows:", len(selected))

ids = [int(row["image_id"]) for row in selected]
print("Unique image IDs:", len(set(ids)))

assert len(selected) == 300, "Expected 300 images"
assert len(set(ids)) == 300, "Duplicate image IDs"

missing = []
unreadable = []
invalid_selection = []
sizes = {"small": 0, "medium": 0, "large": 0}

for row in selected:
    image_id = int(row["image_id"])
    info = images_by_id[image_id]
    path = IMAGE_DIR / row["file_name"]

    assert row["file_name"] == info["file_name"]

    if not path.exists():
        missing.append(row["file_name"])
        continue

    try:
        with Image.open(path) as img:
            img.verify()
    except Exception:
        unreadable.append(row["file_name"])
        continue

    total_area = info["width"] * info["height"]
    valid_categories = set()
    valid_instances = 0

    for ann in annotations_by_image[image_id]:
        if ann.get("iscrowd", 0):
            continue

        _, _, w, h = ann["bbox"]
        ratio = (w * h) / total_area

        if ratio < 0.01:
            sizes["small"] += 1
        elif ratio < 0.05:
            sizes["medium"] += 1
        else:
            sizes["large"] += 1

        if ratio >= MIN_AREA_RATIO:
            valid_categories.add(ann["category_id"])
            valid_instances += 1

    if len(valid_categories) < 2 or valid_instances < 2:
        invalid_selection.append(image_id)

print("Missing image files:", len(missing))
print("Unreadable images:", len(unreadable))
print("Images failing selection rules:", len(invalid_selection))

print("\n===== BOUNDING BOX SIZE DISTRIBUTION =====")
for size, count in sizes.items():
    print(f"{size}: {count}")

assert not missing
assert not unreadable
assert not invalid_selection

# Create a contact sheet of 9 images
rng = random.Random(RANDOM_SEED)
sample = rng.sample(selected, 9)

fig, axes = plt.subplots(3, 3, figsize=(15, 13))

for ax, row in zip(axes.flat, sample):
    image_id = int(row["image_id"])
    path = IMAGE_DIR / row["file_name"]

    with Image.open(path) as img:
        image = img.convert("RGB")

    ax.imshow(image)

    names = row["categories"].split("|")
    ax.set_title(
        f"Image {image_id}\n" + ", ".join(names[:4]),
        fontsize=9
    )
    ax.axis("off")

plt.tight_layout()

output_path = OUTPUT_DIR / "subset_contact_sheet.png"
plt.savefig(output_path, dpi=150, bbox_inches="tight")
plt.show()

print("\nValidation passed!")
print("Contact sheet saved to:", output_path)


import csv
import json
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

# -------------------------------
# Configuration
# -------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

ANNOTATION_PATH = (
    PROJECT_ROOT / "data" / "raw"
    / "annotations" / "instances_val2017.json"
)

IMAGE_DIR = PROJECT_ROOT / "data" / "raw" / "val2017"

SUBSET_DIR = PROJECT_ROOT / "data" / "subset"
SUBSET_IMAGE_DIR = SUBSET_DIR / "images"

SUBSET_SIZE = 300
MIN_CATEGORIES = 2
MIN_AREA_RATIO = 0.01
RANDOM_SEED = 42

# -------------------------------
# Load COCO data
# -------------------------------

with open(ANNOTATION_PATH, "r") as file:
    coco = json.load(file)

category_map = {
    category["id"]: category["name"]
    for category in coco["categories"]
}

annotations_by_image = defaultdict(list)

for ann in coco["annotations"]:
    annotations_by_image[ann["image_id"]].append(ann)

# -------------------------------
# Identify eligible images
# -------------------------------

eligible_images = []

for image in coco["images"]:
    image_id = image["id"]
    image_area = image["width"] * image["height"]

    valid_categories = set()
    valid_instances = 0

    for ann in annotations_by_image[image_id]:
        _, _, width, height = ann["bbox"]

        area_ratio = (width * height) / image_area

        if area_ratio >= MIN_AREA_RATIO and not ann.get("iscrowd", 0):
            valid_categories.add(ann["category_id"])
            valid_instances += 1

    if (
        len(valid_categories) >= MIN_CATEGORIES
        and valid_instances >= 2
    ):
        eligible_images.append({
            "id": image_id,
            "file_name": image["file_name"],
            "categories": valid_categories,
            "valid_instances": valid_instances,
        })

print("Eligible images:", len(eligible_images))

if len(eligible_images) < SUBSET_SIZE:
    raise ValueError("Not enough eligible images.")

# -------------------------------
# Select category-diverse images
# -------------------------------

rng = random.Random(RANDOM_SEED)
rng.shuffle(eligible_images)

selected = []
category_counts = Counter()

remaining = eligible_images.copy()

while len(selected) < SUBSET_SIZE:

    # Prioritize currently underrepresented categories
    def diversity_score(image):
        return sum(
            1 / (1 + category_counts[category_id])
            for category_id in image["categories"]
        )

    best_image = max(remaining, key=diversity_score)

    selected.append(best_image)
    remaining.remove(best_image)

    category_counts.update(best_image["categories"])

# -------------------------------
# Copy selected images
# -------------------------------

SUBSET_IMAGE_DIR.mkdir(parents=True, exist_ok=True)

for image in selected:
    source = IMAGE_DIR / image["file_name"]
    destination = SUBSET_IMAGE_DIR / image["file_name"]

    shutil.copy2(source, destination)

# -------------------------------
# Save selected image manifest
# -------------------------------

manifest_path = SUBSET_DIR / "selected_images.csv"

with open(manifest_path, "w", newline="") as file:
    writer = csv.writer(file)

    writer.writerow([
        "image_id",
        "file_name",
        "num_categories",
        "num_valid_instances",
        "categories"
    ])

    for image in sorted(selected, key=lambda item: item["id"]):
        names = sorted(
            category_map[category_id]
            for category_id in image["categories"]
        )

        writer.writerow([
            image["id"],
            image["file_name"],
            len(image["categories"]),
            image["valid_instances"],
            "|".join(names)
        ])

print("\n===== SUBSET SUMMARY =====")
print("Selected images:", len(selected))
print("Distinct categories:", len(category_counts))
print("Images copied to:", SUBSET_IMAGE_DIR)
print("Manifest saved to:", manifest_path)

print("\n===== TOP 10 SELECTED CATEGORIES =====")

for category_id, count in category_counts.most_common(10):
    print(category_map[category_id], ":", count)

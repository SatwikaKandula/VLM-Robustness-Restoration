
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

ANNOTATION_PATH = (
    PROJECT_ROOT / "data/raw/annotations/instances_val2017.json"
)
MANIFEST_PATH = PROJECT_ROOT / "data/subset/selected_images.csv"

MIN_AREA_RATIO = 0.01

# Load COCO annotations
with open(ANNOTATION_PATH, "r") as f:
    coco = json.load(f)

images_by_id = {
    image["id"]: image for image in coco["images"]
}

annotations_by_image = defaultdict(list)

for ann in coco["annotations"]:
    annotations_by_image[ann["image_id"]].append(ann)

with open(MANIFEST_PATH, newline="") as f:
    selected = list(csv.DictReader(f))

qualifying_counts = Counter()
all_annotated_counts = Counter()
fewer_than_three = []

for row in selected:
    image_id = int(row["image_id"])
    image_info = images_by_id[image_id]
    image_area = image_info["width"] * image_info["height"]

    all_categories = set()
    qualifying_categories = set()

    for ann in annotations_by_image[image_id]:
        category_id = ann["category_id"]
        all_categories.add(category_id)

        if ann.get("iscrowd", 0):
            continue

        _, _, width, height = ann["bbox"]
        area_ratio = (width * height) / image_area

        if area_ratio >= MIN_AREA_RATIO:
            qualifying_categories.add(category_id)

    all_annotated_counts[len(all_categories)] += 1
    qualifying_counts[len(qualifying_categories)] += 1

    if len(qualifying_categories) < 3:
        fewer_than_three.append(image_id)

print("===== QUESTION ELIGIBILITY =====")
print("Total selected images:", len(selected))

print("\nQualifying category counts:")
for count, frequency in sorted(qualifying_counts.items()):
    print(f"{count} categories: {frequency} images")

print("\nImages with 3+ qualifying categories:",
      sum(n for k, n in qualifying_counts.items() if k >= 3))

print("Images with fewer than 3 qualifying categories:",
      len(fewer_than_three))

print("\nFirst 10 image IDs with fewer than 3:")
print(fewer_than_three[:10])

print("\nAll annotated category count distribution:")
for count, frequency in sorted(all_annotated_counts.items()):
    print(f"{count} categories: {frequency} images")

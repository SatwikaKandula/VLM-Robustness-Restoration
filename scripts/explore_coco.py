
import json
from pathlib import Path
from collections import Counter, defaultdict

# Find project root automatically
PROJECT_ROOT = Path(__file__).resolve().parents[1]

ANNOTATION_PATH = (
    PROJECT_ROOT / "data" / "raw" /
    "annotations" / "instances_val2017.json"
)

IMAGE_DIR = PROJECT_ROOT / "data" / "raw" / "val2017"

# Step 1: Load COCO annotations
with open(ANNOTATION_PATH, "r") as file:
    coco = json.load(file)

images = coco["images"]
annotations = coco["annotations"]
categories = coco["categories"]

print("===== COCO DATASET SUMMARY =====")
print("Total images:", len(images))
print("Total annotations:", len(annotations))
print("Total categories:", len(categories))

# Step 2: Map category IDs to category names
category_map = {
    category["id"]: category["name"]
    for category in categories
}

print("\n===== FIRST 10 CATEGORIES =====")
for category in categories[:10]:
    print(category["id"], ":", category["name"])

# Step 3: Count how often each category is annotated
category_counts = Counter(
    annotation["category_id"]
    for annotation in annotations
)

print("\n===== TOP 10 ANNOTATED CATEGORIES =====")
for category_id, count in category_counts.most_common(10):
    print(category_map[category_id], ":", count)

# Step 4: Group annotations by image ID
image_annotations = defaultdict(list)

for annotation in annotations:
    image_annotations[annotation["image_id"]].append(annotation)

# Step 5: Examine the first image
sample_image = images[0]
image_id = sample_image["id"]

objects = sorted({
    category_map[annotation["category_id"]]
    for annotation in image_annotations[image_id]
})

print("\n===== SAMPLE IMAGE =====")
print("Image ID:", image_id)
print("Filename:", sample_image["file_name"])
print("Objects annotated:", objects)

image_path = IMAGE_DIR / sample_image["file_name"]
print("Image file exists:", image_path.exists())

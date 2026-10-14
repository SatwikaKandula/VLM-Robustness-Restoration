
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]

ANNOTATION_PATH = (
    PROJECT_ROOT / "data" / "raw"
    / "annotations" / "instances_val2017.json"
)

IMAGE_DIR = PROJECT_ROOT / "data" / "raw" / "val2017"

# Load annotations
with open(ANNOTATION_PATH, "r") as file:
    coco = json.load(file)

# Map category IDs to names
category_map = {
    category["id"]: category["name"]
    for category in coco["categories"]
}

# Select an image
image_id = 397133

image_info = next(
    image for image in coco["images"]
    if image["id"] == image_id
)

image_annotations = [
    annotation for annotation in coco["annotations"]
    if annotation["image_id"] == image_id
]

# Load the original image
image_path = IMAGE_DIR / image_info["file_name"]
image = Image.open(image_path).convert("RGB")

# Create visualization
fig, ax = plt.subplots(figsize=(12, 8))
ax.imshow(image)

# Draw annotated object bounding boxes
for annotation in image_annotations:
    x, y, width, height = annotation["bbox"]

    category_name = category_map[
        annotation["category_id"]
    ]

    rect = Rectangle(
        (x, y),
        width,
        height,
        linewidth=1.5,
        edgecolor="red",
        facecolor="none"
    )

    ax.add_patch(rect)

    ax.text(
        x,
        y,
        category_name,
        fontsize=8,
        color="white",
        bbox={"facecolor": "red", "alpha": 0.7}
    )

ax.set_title(f"COCO Image {image_id} - Object Annotations")
ax.axis("off")

# Save visualization
OUTPUT_DIR = PROJECT_ROOT / "results" / "visualizations"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

output_path = OUTPUT_DIR / f"coco_{image_id}_annotated.png"

plt.savefig(output_path, bbox_inches="tight", dpi=150)
plt.show()

print("Image ID:", image_id)
print("Number of object instances:", len(image_annotations))
print("Visualization saved to:", output_path)


import csv
import json
import random
from pathlib import Path
from collections import defaultdict

# --------------------------------
# Configuration
# --------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

ANNOTATION_PATH = (
    PROJECT_ROOT / "data/raw/annotations/instances_val2017.json"
)

MANIFEST_PATH = (
    PROJECT_ROOT / "data/subset/selected_images.csv"
)

OUTPUT_PATH = (
    PROJECT_ROOT / "data/subset/questions.csv"
)

RANDOM_SEED = 42
MIN_AREA_RATIO = 0.01
QUESTIONS_PER_TYPE = 2

rng = random.Random(RANDOM_SEED)


# --------------------------------
# Generate grammatically correct questions
# --------------------------------

def make_question(category_name):

    # Categories that require plural wording
    plural_categories = {
        "scissors",
        "skis"
    }

    if category_name in plural_categories:
        return f"Are there {category_name} in the image?"

    # Special cases
    if category_name == "sports ball":
        return "Is there a sports ball in the image?"

    if category_name == "hair drier":
        return "Is there a hair drier in the image?"

    # Choose 'a' or 'an'
    article = (
        "an"
        if category_name[0].lower() in "aeiou"
        else "a"
    )

    return f"Is there {article} {category_name} in the image?"


# --------------------------------
# Load COCO annotations
# --------------------------------

with open(ANNOTATION_PATH, "r") as f:
    coco = json.load(f)

images_by_id = {
    image["id"]: image
    for image in coco["images"]
}

categories = {
    cat["id"]: cat["name"]
    for cat in coco["categories"]
}

all_category_ids = set(categories)

annotations_by_image = defaultdict(list)

for ann in coco["annotations"]:
    annotations_by_image[ann["image_id"]].append(ann)


# --------------------------------
# Load selected image manifest
# --------------------------------

with open(MANIFEST_PATH, newline="") as f:
    selected_images = list(csv.DictReader(f))

questions = []


# --------------------------------
# Generate questions for each image
# --------------------------------

for image_row in selected_images:

    image_id = int(image_row["image_id"])
    file_name = image_row["file_name"]

    info = images_by_id[image_id]
    image_area = info["width"] * info["height"]

    # All annotated categories, regardless of size
    annotated_categories = {
        ann["category_id"]
        for ann in annotations_by_image[image_id]
    }

    # Select positive categories meeting size threshold
    qualifying_categories = set()

    for ann in annotations_by_image[image_id]:

        if ann.get("iscrowd", 0):
            continue

        _, _, width, height = ann["bbox"]

        area_ratio = (width * height) / image_area

        if area_ratio >= MIN_AREA_RATIO:
            qualifying_categories.add(ann["category_id"])

    # Ensure enough positive categories
    if len(qualifying_categories) < QUESTIONS_PER_TYPE:
        raise ValueError(
            f"Image {image_id} lacks positive categories"
        )

    # Reproducible positive category selection
    positive_ids = rng.sample(
        sorted(qualifying_categories),
        QUESTIONS_PER_TYPE
    )

    # Negative candidates exclude every annotated category
    negative_pool = sorted(
        all_category_ids - annotated_categories
    )

    if len(negative_pool) < QUESTIONS_PER_TYPE:
        raise ValueError(
            f"Image {image_id} lacks negative candidates"
        )

    negative_ids = rng.sample(
        negative_pool,
        QUESTIONS_PER_TYPE
    )

    # Generate positive and negative questions
    for question_type, category_ids in [
        ("positive", positive_ids),
        ("negative", negative_ids)
    ]:

        for category_id in category_ids:

            category_name = categories[category_id]

            question = make_question(category_name)

            expected_answer = (
                "Yes"
                if question_type == "positive"
                else "No"
            )

            verification_status = (
                "annotation_supported"
                if question_type == "positive"
                else "needs_review"
            )

            questions.append({
                "question_id": f"q{len(questions) + 1:05d}",
                "image_id": image_id,
                "file_name": file_name,
                "question": question,
                "object_category": category_name,
                "expected_answer": expected_answer,
                "question_type": question_type,
                "verification_status": verification_status
            })


# --------------------------------
# Save questions to CSV
# --------------------------------

OUTPUT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

fieldnames = [
    "question_id",
    "image_id",
    "file_name",
    "question",
    "object_category",
    "expected_answer",
    "question_type",
    "verification_status"
]

with open(OUTPUT_PATH, "w", newline="") as f:

    writer = csv.DictWriter(
        f,
        fieldnames=fieldnames
    )

    writer.writeheader()
    writer.writerows(questions)


# --------------------------------
# Print results
# --------------------------------

positive_count = sum(
    q["question_type"] == "positive"
    for q in questions
)

negative_count = sum(
    q["question_type"] == "negative"
    for q in questions
)

print("===== QUESTION GENERATION =====")
print("Total images:", len(selected_images))
print("Total questions:", len(questions))
print("Positive questions:", positive_count)
print("Negative candidates:", negative_count)
print("Saved to:", OUTPUT_PATH)

print("\n===== SAMPLE QUESTIONS =====")

for q in questions[:8]:
    print(
        q["image_id"],
        "|", q["question"],
        "|", q["expected_answer"],
        "|", q["verification_status"]
    )

# Validate question counts
assert len(selected_images) == 300
assert len(questions) == 1200
assert positive_count == 600
assert negative_count == 600

print("\nQuestion generation completed successfully!")

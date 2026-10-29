import csv
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

QUESTIONS_PATH = (
    PROJECT_ROOT / "data/subset/questions.csv"
)

REVIEW_PATH = (
    PROJECT_ROOT / "data/subset/negative_question_review.csv"
)

with open(QUESTIONS_PATH, newline="") as file:
    questions = list(csv.DictReader(file))

negative_questions = [
    q for q in questions
    if q["question_type"] == "negative"
]

fieldnames = [
    "question_id",
    "image_id",
    "file_name",
    "object_category",
    "question",
    "review_status",
    "reviewer_notes"
]
# Avoid overwriting existing manual reviews
if REVIEW_PATH.exists():
    raise FileExistsError(
        f"Review file already exists: {REVIEW_PATH}. "
        "Preserving existing review decisions."
    )
with open(REVIEW_PATH, "w", newline="") as file:
    writer = csv.DictWriter(file, fieldnames=fieldnames)
    writer.writeheader()

    for q in negative_questions:
        writer.writerow({
            "question_id": q["question_id"],
            "image_id": q["image_id"],
            "file_name": q["file_name"],
            "object_category": q["object_category"],
            "question": q["question"],
            "review_status": "pending",
            "reviewer_notes": ""
        })
print("===== NEGATIVE QUESTION REVIEW =====")
print("Total negative questions:", len(negative_questions))
print("Review file:", REVIEW_PATH)
print("Initial review status: pending")

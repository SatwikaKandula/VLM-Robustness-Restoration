import csv
import os
import tempfile
from pathlib import Path
import streamlit as st
from PIL import Image

# -----------------------------------
# Paths and configuration
# -----------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

REVIEW_PATH = (
    PROJECT_ROOT / "data/subset/negative_question_review.csv"
)

IMAGE_DIR = PROJECT_ROOT / "data/subset/images"

STATUS_OPTIONS = [
    "pending",
    "confirmed_absent",
    "present",
    "uncertain",
]

STATUS_LABELS = {
    "pending": "Pending",
    "confirmed_absent": "Confirmed Absent",
    "present": "Present",
    "uncertain": "Uncertain",
}

st.set_page_config(
    page_title="COCO Question Review",
    layout="wide",
)

# -----------------------------------
# Read existing reviews
# -----------------------------------

def load_reviews():
    with open(REVIEW_PATH, newline="") as file:
        reader = csv.DictReader(file)
        rows = list(reader)
        columns = reader.fieldnames

    if not columns or len(rows) != 600:
        raise ValueError("Expected 600 review questions.")

    ids = [row["question_id"] for row in rows]

    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate question IDs detected.")

    for row in rows:
        if row["review_status"] not in STATUS_OPTIONS:
            raise ValueError("Unknown review status.")

    return rows, columns


# -----------------------------------
# Save reviews safely
# -----------------------------------

def save_review(question_id, status, notes):
    rows, columns = load_reviews()

    for row in rows:
        if row["question_id"] == question_id:
            row["review_status"] = status
            row["reviewer_notes"] = notes.strip()
            break
    else:
        raise ValueError("Question ID not found.")

    temp_path = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            newline="",
            dir=REVIEW_PATH.parent,
            suffix=".tmp",
            delete=False,
        ) as file:
            temp_path = file.name
            writer = csv.DictWriter(
                file,
                fieldnames=columns
            )
            writer.writeheader()
            writer.writerows(rows)

        os.replace(temp_path, REVIEW_PATH)

    finally:
        if temp_path and os.path.exists(temp_path):
            os.unlink(temp_path)


# -----------------------------------
# Navigation
# -----------------------------------

reviews, columns = load_reviews()

if "current_index" not in st.session_state:
    st.session_state.current_index = next(
        (
            i for i, row in enumerate(reviews)
            if row["review_status"] == "pending"
        ),
        0,
    )

index = st.session_state.current_index
current = reviews[index]

# -----------------------------------
# Heading and progress
# -----------------------------------

st.title("COCO Negative Question Review")

st.write(
    "Review whether the queried object is actually "
    "absent from the original COCO image."
)

completed = sum(
    row["review_status"] != "pending"
    for row in reviews
)

st.progress(completed / len(reviews))

st.write(
    f"**Reviewed: {completed}/{len(reviews)}**"
)

st.divider()

st.subheader(
    f"Question {index + 1} of {len(reviews)}"
)

st.write(f"**Image ID:** {current['image_id']}")
st.write(f"**Question ID:** {current['question_id']}")

# -----------------------------------
# Image and question
# -----------------------------------

left, right = st.columns([3, 2])

with left:
    image_path = IMAGE_DIR / current["file_name"]

    if image_path.exists():
        with Image.open(image_path) as img:
            st.image(
                img.copy(),
                caption=current["file_name"],
                width="stretch",
            )
    else:
        st.error(f"Missing image: {image_path}")

with right:
    st.markdown("### Question")
    st.info(current["question"])

    st.markdown("### Is this object visible?")

    question_id = current["question_id"]

    status = st.radio(
        "Select review decision",
        STATUS_OPTIONS,
        index=STATUS_OPTIONS.index(
            current["review_status"]
        ),
        format_func=lambda value: STATUS_LABELS[value],
        key=f"status_{question_id}",
    )

    notes = st.text_area(
        "Reviewer notes (optional)",
        value=current["reviewer_notes"],
        key=f"notes_{question_id}",
    )

# -----------------------------------
# Save and navigate
# -----------------------------------

def save_current():
    qid = current["question_id"]

    save_review(
        qid,
        st.session_state[f"status_{qid}"],
        st.session_state[f"notes_{qid}"],
    )


def go_previous():
    save_current()
    st.session_state.current_index = max(
        0, st.session_state.current_index - 1
    )


def go_next():
    save_current()
    st.session_state.current_index = min(
        len(reviews) - 1,
        st.session_state.current_index + 1,
    )


def go_pending():
    save_current()

    updated, _ = load_reviews()

    start = st.session_state.current_index

    order = (
        list(range(start + 1, len(updated)))
        + list(range(0, start + 1))
    )

    for i in order:
        if updated[i]["review_status"] == "pending":
            st.session_state.current_index = i
            return

    st.session_state.review_message = (
        "No pending questions remain."
    )


st.divider()

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.button(
        "Previous",
        on_click=go_previous,
        disabled=index == 0,
        width="stretch",
    )

with col2:
    st.button(
        "Save",
        on_click=save_current,
        width="stretch",
    )

with col3:
    st.button(
        "Save & Next",
        on_click=go_next,
        width="stretch",
    )

with col4:
    st.button(
        "Next Pending",
        on_click=go_pending,
        width="stretch",
    )

if st.session_state.get("review_message"):
    st.success(st.session_state.review_message)
    del st.session_state.review_message

st.caption(
    "Review decisions are saved to "
    "data/subset/negative_question_review.csv"
)


import csv
from pathlib import Path
from collections import Counter

import pandas as pd

# Reuse the validated predictions from paired_analysis.py
from paired_analysis import complete, questions, qids, ROOT

RESULTS = ROOT / "results/final"

rows = []

patterns = {
    ("Yes", "Yes", "No", "Yes"):
        "recognition_recovered",

    ("No", "No", "Yes", "No"):
        "hallucination_corrected",

    ("Yes", "Yes", "No", "No"):
        "persistent_recognition_failure",

    ("No", "No", "No", "Yes"):
        "restoration_induced_hallucination",

    ("Yes", "Yes", "Yes", "No"):
        "restoration_induced_recognition_failure",

    ("No", "No", "Yes", "Yes"):
        "persistent_hallucination",
}

question_lookup = questions.set_index("question_id")

for key in sorted(complete):

    model, condition, corruption, severity, method = key

    if condition != "restored":
        continue

    clean_key = (
        model, "clean", "", "", ""
    )

    corrupted_key = (
        model, "corrupted",
        corruption, severity, ""
    )

    clean = complete[clean_key]
    corrupted = complete[corrupted_key]
    restored = complete[key]

    for i, qid in enumerate(qids):

        q = question_lookup.loc[qid]

        expected = q["expected_answer"]

        pattern = (
            expected,
            clean[i],
            corrupted[i],
            restored[i]
        )

        category = patterns.get(pattern)

        if category is None:
            continue

        filename = q["file_name"]

        rows.append({
            "category": category,
            "model": model,
            "corruption": corruption,
            "severity": severity,
            "restoration_method": method,

            "question_id": qid,
            "image_id": q["image_id"],
            "file_name": filename,
            "question": q["question"],
            "object_category": q["object_category"],

            "ground_truth": expected,
            "clean_answer": clean[i],
            "corrupted_answer": corrupted[i],
            "restored_answer": restored[i],

            "clean_path":
                f"data/subset/images/{filename}",

            "corrupted_path":
                f"data/corrupted/{corruption}/"
                f"s{severity}/{filename}",

            "restored_path":
                f"data/restored/{method}/{corruption}/"
                f"s{severity}/{filename}",
        })

df = pd.DataFrame(rows)

df.to_csv(
    RESULTS / "all_failure_cases.csv",
    index=False
)

print("\nFAILURE CASE COUNTS\n")

print(df["category"].value_counts().to_string())

# Select representative severe-corruption examples.
# Prefer distinct images within each category.

selected = []

for category in sorted(df["category"].unique()):

    subset = df[
        (df["category"] == category)
        & (df["severity"] == "5")
    ]

    if subset.empty:
        subset = df[df["category"] == category]

    subset = subset.sort_values([
        "restoration_method",
        "model",
        "question_id"
    ])

    subset = subset.drop_duplicates("image_id")

    selected.append(subset.head(5))

examples = pd.concat(selected, ignore_index=True)

examples.to_csv(
    RESULTS / "selected_failure_cases.csv",
    index=False
)

print("\nSELECTED EXAMPLES\n")

for _, row in examples.iterrows():

    print(
        f"{row['category']} | "
        f"{row['model']} | "
        f"{row['restoration_method']} | "
        f"S{row['severity']} | "
        f"Image: {row['image_id']}"
    )

    print("Question:", row["question"])

    print(
        f"Ground truth: {row['ground_truth']} | "
        f"Clean: {row['clean_answer']} | "
        f"Corrupted: {row['corrupted_answer']} | "
        f"Restored: {row['restored_answer']}"
    )

    print()

print("Saved all_failure_cases.csv")
print("Saved selected_failure_cases.csv")

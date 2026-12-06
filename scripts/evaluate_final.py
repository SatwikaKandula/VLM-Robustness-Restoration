
import csv
from pathlib import Path
from collections import defaultdict, Counter

ROOT = Path(__file__).resolve().parents[1]

QUESTIONS_CSV = ROOT / "data/subset/questions.csv"
REVIEW_CSV = ROOT / "data/subset/negative_question_review.csv"

OUTPUT_DIRS = [
    ROOT / "outputs",
    ROOT / "final_experiment_outputs",
]

RESULTS_DIR = ROOT / "results/final"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def safe_div(a, b):
    return a / b if b else 0.0


# 1. Load questions and manual verification
with QUESTIONS_CSV.open() as f:
    questions = {
        r["question_id"]: r
        for r in csv.DictReader(f)
    }

with REVIEW_CSV.open() as f:
    for r in csv.DictReader(f):
        if r["question_id"] in questions:
            questions[r["question_id"]]["verification_status"] = (
                r["review_status"]
            )

valid_questions = {
    qid: q
    for qid, q in questions.items()
    if q["question_type"] == "positive"
    or (
        q["question_type"] == "negative"
        and q["verification_status"] == "confirmed_absent"
    )
}

print("Total questions:", len(questions))
print("Valid questions:", len(valid_questions))
print("Excluded questions:", len(questions) - len(valid_questions))

print(
    "Ground truth distribution:",
    Counter(q["expected_answer"] for q in valid_questions.values())
)


# 2. Load predictions
groups = defaultdict(dict)
conflicts = set()

for folder in OUTPUT_DIRS:

    if not folder.exists():
        continue

    for path in sorted(folder.glob("*predictions.csv")):

        # Combined file duplicates individual LLaVA files
        if path.name == "llava7b_all_predictions.csv":
            continue

        with path.open() as f:

            for p in csv.DictReader(f):

                qid = p["question_id"]

                if qid not in valid_questions:
                    continue

                key = (
                    p["model"].strip(),
                    p["condition"].strip(),
                    p["corruption"].strip(),
                    p["severity"].strip(),
                    p["restoration_method"].strip(),
                )

                prediction = p["parsed_answer"].strip().capitalize()

                if prediction not in ("Yes", "No"):
                    prediction = "Unknown"

                if (
                    qid in groups[key]
                    and groups[key][qid] != prediction
                ):
                    conflicts.add(key)

                groups[key][qid] = prediction


# 3. Calculate final metrics
rows = []

for key, predictions in sorted(groups.items()):

    # Exclude incomplete or conflicting experiments
    if set(predictions) != set(valid_questions) or key in conflicts:

        print(
            "SKIPPED:",
            key,
            f"{len(predictions)}/{len(valid_questions)}",
            "Conflicting predictions" if key in conflicts else ""
        )

        continue

    tp = tn = fp = fn = 0
    unknown_positive = unknown_negative = 0

    for qid, predicted in predictions.items():

        expected = valid_questions[qid]["expected_answer"]

        if predicted == "Unknown":

            if expected == "Yes":
                unknown_positive += 1
            else:
                unknown_negative += 1

        elif expected == "Yes" and predicted == "Yes":
            tp += 1

        elif expected == "Yes" and predicted == "No":
            fn += 1

        elif expected == "No" and predicted == "Yes":
            fp += 1

        elif expected == "No" and predicted == "No":
            tn += 1

    n_pos = tp + fn + unknown_positive
    n_neg = tn + fp + unknown_negative
    n = n_pos + n_neg

    precision = safe_div(tp, tp + fp)
    recall = safe_div(tp, n_pos)

    row = {
        "model": key[0],
        "condition": key[1],
        "corruption": key[2],
        "severity": key[3],
        "restoration_method": key[4],

        "n": n,
        "n_positive": n_pos,
        "n_negative": n_neg,

        "accuracy": safe_div(tp + tn, n),

        "precision": precision,
        "recall": recall,
        "f1": safe_div(
            2 * precision * recall,
            precision + recall
        ),

        "yes_ratio": safe_div(tp + fp, n),

        "hallucination_rate": safe_div(fp, n_neg),

        "recognition_failure_rate": safe_div(fn, n_pos),

        "unknown_rate": safe_div(
            unknown_positive + unknown_negative, n
        ),

        "TP": tp,
        "TN": tn,
        "FP": fp,
        "FN": fn,

        "unknown_positive": unknown_positive,
        "unknown_negative": unknown_negative,
    }

    rows.append(row)

    print(
        " / ".join(v for v in key if v),
        f"| Accuracy: {row['accuracy']:.2%}",
        f"| Hallucination: {row['hallucination_rate']:.2%}",
        f"| Recognition failure: {row['recognition_failure_rate']:.2%}",
    )


# 4. Save final results
if not rows:
    raise RuntimeError("No complete experiments found.")

output = RESULTS_DIR / "final_metrics.csv"

with output.open("w", newline="") as f:

    writer = csv.DictWriter(
        f,
        fieldnames=list(rows[0].keys())
    )

    writer.writeheader()
    writer.writerows(rows)

print("\nCompleted experimental conditions:", len(rows))
print("Results saved to:", output)

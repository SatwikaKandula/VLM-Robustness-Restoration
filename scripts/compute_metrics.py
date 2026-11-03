import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
QUESTIONS_CSV = ROOT / "data" / "subset" / "questions.csv"
RESULTS_DIR = ROOT / "results"
EXCLUDE_STATUS = {"uncertain", "present"}  # unverified negatives are left out

preds_path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "outputs" / "llava7b_clean_predictions.csv"

with open(QUESTIONS_CSV) as f:
    questions = {r["question_id"]: r for r in csv.DictReader(f)}

REVIEW_CSV = ROOT / "data" / "subset" / "negative_question_review.csv"
with open(REVIEW_CSV) as f:
    for r in csv.DictReader(f):
        if r["question_id"] in questions:
            questions[r["question_id"]]["verification_status"] = r["review_status"]

print("verification_status counts:", dict(Counter(q["verification_status"] for q in questions.values())))

groups = defaultdict(list)
excluded = 0
with open(preds_path) as f:
    for p in csv.DictReader(f):
        q = questions.get(p["question_id"])
        if q is None:
            continue
        if q["question_type"] == "negative" and q["verification_status"] != "confirmed_absent":
            excluded += 1
            continue
        key = (p["model"], p["condition"], p["corruption"], p["severity"], p["restoration_method"])
        groups[key].append((q["expected_answer"].strip(), p["parsed_answer"].strip()))

print(f"Excluded {excluded} predictions with unverified questions\n")

def safe(a, b):
    return a / b if b else 0.0

rows_out = []
for key, pairs in sorted(groups.items()):
    tp = sum(e == "Yes" and p == "Yes" for e, p in pairs)
    fn = sum(e == "Yes" and p != "Yes" for e, p in pairs)
    fp = sum(e == "No" and p == "Yes" for e, p in pairs)
    tn = sum(e == "No" and p == "No" for e, p in pairs)
    unknown = sum(p not in ("Yes", "No") for e, p in pairs)
    n = len(pairs)
    n_pos, n_neg = tp + fn, sum(e == "No" for e, p in pairs)
    precision, recall = safe(tp, tp + fp), safe(tp, tp + fn)
    row = {
        "model": key[0], "condition": key[1], "corruption": key[2],
        "severity": key[3], "restoration_method": key[4],
        "n": n, "accuracy": safe(tp + tn, n),
        "true_premise_accuracy": recall,
        "false_premise_acceptance": safe(fp, n_neg),
        "precision": precision, "recall": recall,
        "f1": safe(2 * precision * recall, precision + recall),
        "yes_ratio": safe(sum(p == "Yes" for e, p in pairs), n),
        "unknown": unknown, "TP": tp, "FN": fn, "FP": fp, "TN": tn,
    }
    rows_out.append(row)
    label = " / ".join(k for k in key if k) or "all"
    print(f"== {label} ==  (n={n}: {n_pos} positive, {n_neg} negative)")
    print(f"  Accuracy:                  {row['accuracy']:.3f}")
    print(f"  True-premise accuracy:     {row['true_premise_accuracy']:.3f}")
    print(f"  False-premise acceptance:  {row['false_premise_acceptance']:.3f}   <- hallucination rate")
    print(f"  Precision / Recall / F1:   {precision:.3f} / {recall:.3f} / {row['f1']:.3f}")
    print(f"  Yes-ratio:                 {row['yes_ratio']:.3f}")
    print(f"  TP={tp} FN={fn} FP={fp} TN={tn} Unknown={unknown}\n")

RESULTS_DIR.mkdir(exist_ok=True)
out_path = RESULTS_DIR / f"metrics_{preds_path.stem}.csv"
with open(out_path, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows_out[0].keys()))
    writer.writeheader()
    writer.writerows(rows_out)
print("Saved:", out_path)

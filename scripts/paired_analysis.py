
import csv
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results/final"
RESULTS.mkdir(parents=True, exist_ok=True)

rng = np.random.default_rng(42)
N_RESAMPLES = 10000


# 1. Load verified questions

questions = pd.read_csv(
    ROOT / "data/subset/questions.csv",
    dtype=str
)

review = pd.read_csv(
    ROOT / "data/subset/negative_question_review.csv",
    dtype=str
)

verified_negatives = set(
    review.loc[
        review["review_status"] == "confirmed_absent",
        "question_id"
    ]
)

questions = questions[
    (questions["question_type"] == "positive")
    | (
        (questions["question_type"] == "negative")
        & questions["question_id"].isin(verified_negatives)
    )
].copy()

questions = questions.sort_values("question_id")

qids = questions["question_id"].tolist()
expected = questions["expected_answer"].to_numpy()

assert len(qids) == 1184
assert questions["image_id"].nunique() == 300

valid_ids = set(qids)


# 2. Load predictions

groups = defaultdict(dict)
conflicts = set()

for folder in [
    ROOT / "outputs",
    ROOT / "final_experiment_outputs"
]:

    for path in sorted(folder.glob("*predictions.csv")):

        if path.name == "llava7b_all_predictions.csv":
            continue

        with path.open() as f:

            for p in csv.DictReader(f):

                qid = p["question_id"]

                if qid not in valid_ids:
                    continue

                key = tuple(
                    p[k].strip()
                    for k in [
                        "model", "condition",
                        "corruption", "severity",
                        "restoration_method"
                    ]
                )

                answer = p["parsed_answer"].strip().capitalize()

                if answer not in ("Yes", "No"):
                    answer = "Unknown"

                if (
                    qid in groups[key]
                    and groups[key][qid] != answer
                ):
                    conflicts.add(key)

                groups[key][qid] = answer

complete = {}

for key, predictions in groups.items():

    if set(predictions) == valid_ids and key not in conflicts:

        complete[key] = np.array(
            [predictions[qid] for qid in qids]
        )

print("Complete conditions:", len(complete))

assert len(complete) == 62


# 3. Image-level bootstrap setup

image_codes, image_ids = pd.factorize(
    questions["image_id"]
)

n_images = len(image_ids)

image_counts = np.bincount(
    image_codes,
    minlength=n_images
)

samples = rng.integers(
    0, n_images,
    size=(N_RESAMPLES, n_images)
)

bootstrap_denominator = image_counts[samples].sum(axis=1)


# 4. Paired comparison function

def compare(before_key, after_key, comparison):

    before = complete[before_key]
    after = complete[after_key]

    before_correct = before == expected
    after_correct = after == expected

    improved = int(np.sum(
        ~before_correct & after_correct
    ))

    worsened = int(np.sum(
        before_correct & ~after_correct
    ))

    both_correct = int(np.sum(
        before_correct & after_correct
    ))

    both_wrong = int(np.sum(
        ~before_correct & ~after_correct
    ))

    discordant = improved + worsened

    # Exact McNemar test
    p_value = (
        binomtest(
            improved,
            discordant,
            p=0.5
        ).pvalue
        if discordant else 1.0
    )

    # Accuracy difference
    differences = (
        after_correct.astype(int)
        - before_correct.astype(int)
    )

    delta = differences.mean()

    # Resample complete images, not individual questions
    image_differences = np.bincount(
        image_codes,
        weights=differences,
        minlength=n_images
    )

    bootstrap_deltas = (
        image_differences[samples].sum(axis=1)
        / bootstrap_denominator
    )

    ci_low, ci_high = np.percentile(
        bootstrap_deltas,
        [2.5, 97.5]
    )

    positives = expected == "Yes"
    negatives = expected == "No"

    return {
        "model": after_key[0],
        "comparison": comparison,
        "corruption": after_key[2],
        "severity": after_key[3],
        "restoration_method": after_key[4],

        "n_questions": len(expected),
        "n_images": n_images,

        "accuracy_before": before_correct.mean(),
        "accuracy_after": after_correct.mean(),
        "accuracy_change": delta,

        "incorrect_to_correct": improved,
        "correct_to_incorrect": worsened,
        "both_correct": both_correct,
        "both_incorrect": both_wrong,

        "hallucination_before":
            np.mean(before[negatives] == "Yes"),

        "hallucination_after":
            np.mean(after[negatives] == "Yes"),

        "recognition_failure_before":
            np.mean(before[positives] == "No"),

        "recognition_failure_after":
            np.mean(after[positives] == "No"),

        "mcnemar_p": p_value,

        "bootstrap_ci_low": ci_low,
        "bootstrap_ci_high": ci_high,

        "bootstrap_ci_excludes_zero":
            bool(ci_low > 0 or ci_high < 0)
    }


# 5. Run all paired comparisons

rows = []

for key in sorted(complete):

    model, condition, corruption, severity, method = key

    if condition == "corrupted":

        clean_key = (
            model, "clean", "", "", ""
        )

        rows.append(
            compare(
                clean_key, key,
                "clean_vs_corrupted"
            )
        )

    elif condition == "restored":

        corrupted_key = (
            model, "corrupted",
            corruption, severity, ""
        )

        rows.append(
            compare(
                corrupted_key, key,
                "corrupted_vs_restored"
            )
        )

df = pd.DataFrame(rows)

assert len(df) == 60


# 6. Holm multiple-comparison correction

p_values = df["mcnemar_p"].to_numpy()

order = np.argsort(p_values)
m = len(p_values)

adjusted_sorted = np.maximum.accumulate(
    (m - np.arange(m)) * p_values[order]
)

adjusted = np.empty(m)

adjusted[order] = np.minimum(
    adjusted_sorted, 1.0
)

df["holm_adjusted_p"] = adjusted
df["mcnemar_significant"] = adjusted < 0.05


# 7. Save results

output = RESULTS / "paired_statistical_tests.csv"

df.to_csv(output, index=False)

print("\nTotal comparisons:", len(df))

print("\nRESTORATION COMPARISONS\n")

restored = df[
    df["comparison"] == "corrupted_vs_restored"
]

for _, r in restored.iterrows():

    print(
        f"{r['model']} | "
        f"{r['restoration_method']} | "
        f"S{r['severity']} | "
        f"Delta: {r['accuracy_change'] * 100:+.2f} pp | "
        f"95% CI: "
        f"[{r['bootstrap_ci_low'] * 100:+.2f}, "
        f"{r['bootstrap_ci_high'] * 100:+.2f}] pp | "
        f"Holm p: {r['holm_adjusted_p']:.6g} | "
        f"Fixed: {r['incorrect_to_correct']} | "
        f"Broken: {r['correct_to_incorrect']}"
    )

print("\nSaved:", output)

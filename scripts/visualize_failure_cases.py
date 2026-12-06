
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.image as mpimg

ROOT = Path(__file__).resolve().parents[1]

BASE = ROOT / "results/final/failure_examples"

FIGURES = ROOT / "results/final/figures"
FIGURES.mkdir(parents=True, exist_ok=True)

examples = [
    {
        "category": "recognition_recovered",
        "title": "Recognition Recovered",
        "image_id": 58384,
        "question": "Is there a train in the image?",
        "model": "LLaVA",
        "corruption": "Low Light",
        "method": "CLAHE",
        "truth": "Yes",
        "answers": ["Yes", "No", "Yes"],
    },
    {
        "category": "hallucination_corrected",
        "title": "Hallucination Corrected",
        "image_id": 135561,
        "question": "Is there a microwave in the image?",
        "model": "LLaVA",
        "corruption": "Gaussian Noise",
        "method": "NLM",
        "truth": "No",
        "answers": ["No", "Yes", "No"],
    },
    {
        "category": "persistent_recognition_failure",
        "title": "Persistent Recognition Failure",
        "image_id": 36844,
        "question": "Is there a bicycle in the image?",
        "model": "LLaVA",
        "corruption": "Low Light",
        "method": "CLAHE",
        "truth": "Yes",
        "answers": ["Yes", "No", "No"],
    },
    {
        "category": "persistent_hallucination",
        "title": "Persistent Hallucination",
        "image_id": 567898,
        "question": "Is there a parking meter in the image?",
        "model": "LLaVA",
        "corruption": "Gaussian Noise",
        "method": "NLM",
        "truth": "No",
        "answers": ["No", "Yes", "Yes"],
    },
    {
        "category": "restoration_induced_hallucination",
        "title": "Restoration-Induced Hallucination",
        "image_id": 301061,
        "question": "Is there a dog in the image?",
        "model": "LLaVA",
        "corruption": "Gaussian Noise",
        "method": "NLM",
        "truth": "No",
        "answers": ["No", "No", "Yes"],
    },
    {
        "category": "restoration_induced_recognition_failure",
        "title": "Restoration-Induced Recognition Failure",
        "image_id": 71226,
        "question": "Is there a cat in the image?",
        "model": "LLaVA",
        "corruption": "Low Light",
        "method": "CLAHE",
        "truth": "Yes",
        "answers": ["Yes", "Yes", "No"],
    },
]

conditions = ["clean", "corrupted", "restored"]

fig, axes = plt.subplots(
    len(examples),
    3,
    figsize=(14, 27)
)

for row, example in enumerate(examples):

    for col, condition in enumerate(conditions):

        ax = axes[row, col]

        path = (
            BASE / example["category"]
            / f"{condition}.jpg"
        )

        if not path.exists():
            raise FileNotFoundError(path)

        image = mpimg.imread(path)

        ax.imshow(image)

        answer = example["answers"][col]
        correct = answer == example["truth"]

        color = "darkgreen" if correct else "darkred"

        ax.set_title(
            f"{condition.capitalize()}: {answer}",
            color=color,
            fontsize=13,
            fontweight="bold"
        )

        ax.axis("off")

    axes[row, 1].text(
        0.5,
        -0.10,
        f"{example['title']}\n"
        f"{example['question']}\n"
        f"Ground Truth: {example['truth']} | "
        f"Model: {example['model']}\n"
        f"{example['corruption']} | "
        f"{example['method']} | Severity 5 | "
        f"Image ID: {example['image_id']}",
        transform=axes[row, 1].transAxes,
        ha="center",
        va="top",
        fontsize=11,
        fontweight="normal"
    )

fig.suptitle(
    "Qualitative Analysis of VLM Failure and Recovery",
    fontsize=20,
    fontweight="bold"
)

plt.subplots_adjust(
    top=0.96,
    bottom=0.05,
    hspace=0.90,
    wspace=0.08
)

output = FIGURES / "qualitative_failure_cases.png"

plt.savefig(
    output,
    dpi=200,
    bbox_inches="tight",
    facecolor="white"
)

plt.close()

print("Saved:", output)

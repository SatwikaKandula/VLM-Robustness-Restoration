from pathlib import Path
import csv
import re
import torch
from PIL import Image
from transformers import AutoProcessor, LlavaOnevisionForConditionalGeneration

# -----------------------------
# Paths
# -----------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
QUESTIONS_CSV = PROJECT_ROOT / "data" / "subset" / "questions.csv"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

import argparse
ALL_CORRUPTIONS = ["gaussian_noise", "motion_blur", "jpeg_compression", "low_light"]
parser = argparse.ArgumentParser()
parser.add_argument("--condition", choices=["clean", "corrupted", "restored"], default="clean")
parser.add_argument("--corruptions", nargs="+", default=ALL_CORRUPTIONS)
parser.add_argument("--severities", nargs="+", type=int, default=[1, 3, 5])
parser.add_argument("--restoration-method", default="")
args = parser.parse_args()
if args.condition == "restored" and not args.restoration_method:
    parser.error("--restoration-method is required for restored")
RESTORATION = args.restoration_method if args.condition == "restored" else ""

def image_dir_for(corruption, severity):
    if args.condition == "clean":
        return PROJECT_ROOT / "data" / "subset" / "images"
    if args.condition == "corrupted":
        return PROJECT_ROOT / "data" / "corrupted" / corruption / f"s{severity}"
    return PROJECT_ROOT / "data" / "restored" / RESTORATION / corruption / f"s{severity}"

SETTINGS = [("", "")] if args.condition == "clean" else [(c, s) for c in args.corruptions for s in args.severities]
for _c, _s in SETTINGS:
    if not image_dir_for(_c, _s).is_dir():
        raise FileNotFoundError(f"Image folder not found: {image_dir_for(_c, _s)}")

_part = args.corruptions[0] if len(args.corruptions) == 1 else "all"
if args.condition == "clean":
    OUTPUT_CSV = OUTPUT_DIR / "llava7b_clean_predictions.csv"
elif args.condition == "corrupted":
    OUTPUT_CSV = OUTPUT_DIR / f"llava7b_corrupted_{_part}_predictions.csv"
else:
    OUTPUT_CSV = OUTPUT_DIR / f"llava7b_restored_{RESTORATION}_{_part}_predictions.csv"
print("Condition:", args.condition, "| Settings:", SETTINGS, "| Output:", OUTPUT_CSV)

# -----------------------------
# Model config
# -----------------------------
MODEL_ID = "llava-hf/llava-onevision-qwen2-7b-ov-hf"
MODEL_NAME = "llava-onevision-qwen2-7b"
DEVICE = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")

print("Device:", DEVICE)
print("Loading processor...")
processor = AutoProcessor.from_pretrained(MODEL_ID, use_fast=False)

print("Loading model...")
model = LlavaOnevisionForConditionalGeneration.from_pretrained(
    MODEL_ID,
    dtype=torch.bfloat16 if DEVICE == "cuda" else (torch.float16 if DEVICE == "mps" else torch.float32),
    low_cpu_mem_usage=True,
    attn_implementation="eager",
)
model = model.to(DEVICE)
model.eval()
print("Model loaded successfully!")


# -----------------------------
# Utility functions
# -----------------------------
def find_column(row, candidates, required=True):
    """
    Find the first matching column name from a list of candidates.
    Matching is case-insensitive.
    """
    lower_map = {k.lower(): k for k in row.keys()}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    if required:
        raise KeyError(f"Could not find any of these columns: {candidates}")
    return None


def parse_yes_no(answer):
    """
    Convert model output into Yes / No / Unknown
    """
    text = answer.strip().lower()

    # very common patterns
    if re.match(r"^(yes)\b", text):
        return "Yes"
    if re.match(r"^(no)\b", text):
        return "No"

    # fallback checks
    if "yes" in text and "no" not in text:
        return "Yes"
    if "no" in text and "yes" not in text:
        return "No"

    return "Unknown"


def build_image_path(image_dir, image_id):
    """
    COCO image filenames are usually zero-padded to 12 digits, e.g. 000000001000.jpg
    """
    image_id_int = int(image_id)
    stem = f"{image_id_int:012d}"

    for ext in [".jpg", ".png", ".jpeg"]:
        candidate = image_dir / f"{stem}{ext}"
        if candidate.exists():
            return candidate

    return None


def ask_llava(image_path, question):
    image = Image.open(image_path).convert("RGB")

    prompt_question = question.strip()
    if not prompt_question.lower().endswith("answer only yes or no."):
        prompt_question = prompt_question + " Answer only Yes or No."

    conversation = [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": prompt_question},
            ],
        }
    ]

    prompt = processor.apply_chat_template(
        conversation,
        add_generation_prompt=True,
        tokenize=False,
    )

    inputs = processor(
        images=image,
        text=prompt,
        return_tensors="pt",
    )

    inputs = {
        k: (v.to(DEVICE, dtype=model.dtype) if v.is_floating_point() else v.to(DEVICE)) if isinstance(v, torch.Tensor) else v
        for k, v in inputs.items()
    }

    with torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens=12,
            do_sample=False,
        )

    generated_tokens = output[:, inputs["input_ids"].shape[1]:]

    answer = processor.batch_decode(
        generated_tokens,
        skip_special_tokens=True
    )[0].strip()

    return answer


# -----------------------------
# Resume support
# -----------------------------
completed_question_ids = set()
if OUTPUT_CSV.exists():
    with open(OUTPUT_CSV, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            completed_question_ids.add((str(row["question_id"]), row["corruption"], row["severity"], row["restoration_method"]))

    print(f"Found existing output file. Will skip {len(completed_question_ids)} completed rows.")


# -----------------------------
# Read questions
# -----------------------------
with open(QUESTIONS_CSV, "r", newline="", encoding="utf-8") as f:
    reader = csv.DictReader(f)
    rows = list(reader)

if not rows:
    raise ValueError("questions.csv is empty")

sample_row = rows[0]

question_id_col = find_column(sample_row, ["question_id", "id"])
image_id_col = find_column(sample_row, ["image_id", "coco_image_id"])
question_col = find_column(sample_row, ["question", "question_text", "text"])

print("Detected columns:")
print("  question_id:", question_id_col)
print("  image_id:", image_id_col)
print("  question:", question_col)
print(f"Total questions found: {len(rows)}")


# -----------------------------
# Write output
# -----------------------------
write_header = not OUTPUT_CSV.exists()

with open(OUTPUT_CSV, "a", newline="", encoding="utf-8") as f_out:
    fieldnames = [
        "question_id",
        "image_id",
        "model",
        "condition",
        "corruption",
        "severity",
        "restoration_method",
        "raw_answer",
        "parsed_answer",
    ]
    writer = csv.DictWriter(f_out, fieldnames=fieldnames)

    if write_header:
        writer.writeheader()

    for corruption, severity in SETTINGS:
      image_dir = image_dir_for(corruption, severity)
      tag = "clean" if args.condition == "clean" else f"{corruption}/s{severity}"
      print(f"\n=== {tag} ===")
      for idx, row in enumerate(rows, start=1):
        question_id = str(row[question_id_col])

        if (question_id, str(corruption), str(severity), RESTORATION) in completed_question_ids:
            continue

        image_id = row[image_id_col]
        question = row[question_col]

        image_path = build_image_path(image_dir, image_id)
        if image_path is None:
            print(f"[{idx}/{len(rows)}] Missing image for image_id={image_id}, skipping.")
            continue

        try:
            raw_answer = ask_llava(image_path, question)
            parsed_answer = parse_yes_no(raw_answer)

            out_row = {
                "question_id": question_id,
                "image_id": image_id,
                "model": MODEL_NAME,
                "condition": args.condition,
                "corruption": corruption,
                "severity": severity,
                "restoration_method": RESTORATION,
                "raw_answer": raw_answer,
                "parsed_answer": parsed_answer,
            }

            writer.writerow(out_row)
            f_out.flush()

            print(
                f"[{tag} {idx}/{len(rows)}] "
                f"question_id={question_id} image_id={image_id} "
                f"parsed={parsed_answer} raw={raw_answer}"
            )

        except Exception as e:
            print(f"[{idx}/{len(rows)}] ERROR on question_id={question_id}: {e}")

print(f"\nDone! Predictions saved to: {OUTPUT_CSV}")
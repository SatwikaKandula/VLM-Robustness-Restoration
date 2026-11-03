import argparse
import csv
import re
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration


ROOT = Path(__file__).resolve().parents[1]
MODEL_ID = "Qwen/Qwen2.5-VL-7B-Instruct"
MODEL_NAME = "qwen2.5-vl-7b"

FIELDS = [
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


def parse_yes_no(answer):
    match = re.match(r"^\s*(yes|no)\b", answer, flags=re.IGNORECASE)
    return match.group(1).capitalize() if match else "Unknown"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "outputs" / "qwen7b_clean_predictions.csv",
    )
    args = parser.parse_args()

    if args.limit < 0:
        raise ValueError("--limit must be zero or positive.")

    if not torch.cuda.is_available():
        raise RuntimeError("Run this script inside a CHIP GPU job.")

    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("This GPU does not support bfloat16.")

    questions_path = ROOT / "data/subset/questions.csv"
    image_dir = ROOT / "data/subset/images"
    output_path = args.output.resolve()

    with questions_path.open(newline="", encoding="utf-8-sig") as f:
        questions = list(csv.DictReader(f))

    if not questions:
        raise ValueError("questions.csv is empty.")

    required = {"question_id", "image_id", "file_name", "question"}
    if not required.issubset(questions[0]):
        raise ValueError(f"Questions must contain: {sorted(required)}")

    question_ids = [row["question_id"] for row in questions]
    if len(question_ids) != len(set(question_ids)):
        raise ValueError("Duplicate question IDs in questions.csv.")

    # Check every image before loading the model.
    missing = {
        row["file_name"]
        for row in questions
        if not (image_dir / row["file_name"]).is_file()
    }
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} images missing. Examples: {sorted(missing)[:5]}"
        )

    completed = set()
    has_output = output_path.exists() and output_path.stat().st_size > 0

    if has_output:
        with output_path.open(newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames != FIELDS:
                raise ValueError("Existing output has incompatible CSV columns.")

            for row in reader:
                if (
                    row["model"] != MODEL_NAME
                    or row["condition"] != "clean"
                    or any(
                        row[key]
                        for key in (
                            "corruption",
                            "severity",
                            "restoration_method",
                        )
                    )
                ):
                    raise ValueError("Existing output belongs to another run.")

                question_id = row["question_id"]
                if question_id in completed:
                    raise ValueError("Duplicate question IDs in output CSV.")
                completed.add(question_id)

        if not completed.issubset(set(question_ids)):
            raise ValueError("Output contains IDs absent from questions.csv.")

    pending = [
        row for row in questions
        if row["question_id"] not in completed
    ]
    if args.limit:
        pending = pending[:args.limit]

    print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)
    print(
        f"Questions: {len(questions)} | Already saved: {len(completed)}"
        f" | To run: {len(pending)}",
        flush=True,
    )

    if not pending:
        print("No remaining questions.", flush=True)
        return

    print("Loading processor...", flush=True)
    processor = AutoProcessor.from_pretrained(MODEL_ID)

    print("Loading Qwen 7B in bfloat16...", flush=True)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        MODEL_ID,
        dtype=torch.bfloat16,
        device_map={"": 0},
        attn_implementation="sdpa",
    )
    model.eval()

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if not has_output:
            writer.writeheader()
            f.flush()

        for index, row in enumerate(pending, start=1):
            question = row["question"].strip()
            if not question.lower().endswith("answer only yes or no."):
                question += " Answer only Yes or No."

            conversation = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "text", "text": question},
                    ],
                }
            ]

            prompt = processor.apply_chat_template(
                conversation,
                tokenize=False,
                add_generation_prompt=True,
            )

            with Image.open(image_dir / row["file_name"]) as source:
                image = source.convert("RGB")
                inputs = processor(
                    text=[prompt],
                    images=[image],
                    return_tensors="pt",
                )

            inputs = {
                key: (
                    value.to("cuda", dtype=model.dtype)
                    if value.is_floating_point()
                    else value.to("cuda")
                )
                if isinstance(value, torch.Tensor)
                else value
                for key, value in inputs.items()
            }

            with torch.inference_mode():
                output_ids = model.generate(
                    **inputs,
                    max_new_tokens=12,
                    do_sample=False,
                )

            generated = output_ids[:, inputs["input_ids"].shape[1]:]
            raw_answer = processor.batch_decode(
                generated,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )[0].strip()

            parsed_answer = parse_yes_no(raw_answer)

            writer.writerow(
                {
                    "question_id": row["question_id"],
                    "image_id": row["image_id"],
                    "model": MODEL_NAME,
                    "condition": "clean",
                    "corruption": "",
                    "severity": "",
                    "restoration_method": "",
                    "raw_answer": raw_answer,
                    "parsed_answer": parsed_answer,
                }
            )
            f.flush()

            print(
                f"[{index}/{len(pending)}] {row['question_id']} "
                f"parsed={parsed_answer} raw={raw_answer!r}",
                flush=True,
            )

    print(f"Predictions saved: {output_path}", flush=True)


if __name__ == "__main__":
    main()
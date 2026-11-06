
import argparse
import csv
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MODEL_ID = "Qwen/Qwen2.5-VL-7B-Instruct"
MODEL_NAME = "qwen2.5-vl-7b"

CLEAN_IMAGE_DIR = ROOT / "data" / "subset" / "images"
CLEAN_OUTPUT = ROOT / "outputs" / "qwen7b_clean_predictions.csv"
QUESTIONS_PATH = ROOT / "data" / "subset" / "questions.csv"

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
    parser = argparse.ArgumentParser(
        description="Run Qwen2.5-VL on clean, corrupted, or restored images."
    )

    parser.add_argument("--limit", type=int, default=0)

    parser.add_argument(
        "--output",
        type=Path,
        default=CLEAN_OUTPUT,
        help="CSV prediction output (use a separate file for each experiment).",
    )

    parser.add_argument(
        "--image-dir",
        type=Path,
        default=CLEAN_IMAGE_DIR,
        help="Directory containing the image filenames in questions.csv.",
    )

    parser.add_argument(
        "--condition",
        choices=["clean", "corrupted", "restored"],
        default="clean",
    )

    parser.add_argument("--corruption", default="")
    parser.add_argument("--severity", default="")
    parser.add_argument("--restoration-method", default="")

    args = parser.parse_args()

    if args.limit < 0:
        parser.error("--limit must be zero or positive.")

    image_dir = args.image_dir.resolve()
    output_path = args.output.resolve()
    clean_image_dir = CLEAN_IMAGE_DIR.resolve()
    clean_output = CLEAN_OUTPUT.resolve()

    # Protect the original clean baseline.
    if args.condition == "clean":
        if image_dir != clean_image_dir:
            parser.error(
                "Clean runs must use data/subset/images as --image-dir."
            )

        if args.corruption or args.severity or args.restoration_method:
            parser.error(
                "Clean runs cannot have corruption or restoration metadata."
            )

    else:
        if output_path == clean_output:
            parser.error(
                "Non-clean runs require a separate --output CSV path."
            )

        if image_dir == clean_image_dir:
            parser.error(
                "Non-clean runs require a non-clean --image-dir."
            )

        if not args.corruption or not args.severity:
            parser.error(
                "Non-clean runs require --corruption and --severity."
            )

        if args.condition == "restored" and not args.restoration_method:
            parser.error(
                "Restored runs require --restoration-method."
            )

        if args.condition == "corrupted" and args.restoration_method:
            parser.error(
                "Corrupted runs must not set --restoration-method."
            )

    # Check input files.
    if not image_dir.is_dir():
        raise FileNotFoundError(
            f"Image directory not found: {image_dir}"
        )

    if not QUESTIONS_PATH.is_file():
        raise FileNotFoundError(
            f"Questions file not found: {QUESTIONS_PATH}"
        )

    # Load questions.
    with QUESTIONS_PATH.open(
        newline="", encoding="utf-8-sig"
    ) as f:
        reader = csv.DictReader(f)

        required = {
            "question_id",
            "image_id",
            "file_name",
            "question",
        }

        if not reader.fieldnames or not required.issubset(
            reader.fieldnames
        ):
            raise ValueError(
                f"Questions must contain: {sorted(required)}"
            )

        questions = list(reader)

    if not questions:
        raise ValueError("questions.csv is empty.")

    # Check for duplicate question IDs.
    question_ids = [
        row["question_id"] for row in questions
    ]

    if len(question_ids) != len(set(question_ids)):
        raise ValueError(
            "Duplicate question IDs in questions.csv."
        )

    # Check whether all required images exist.
    missing = {
        row["file_name"]
        for row in questions
        if not (image_dir / row["file_name"]).is_file()
    }

    if missing:
        raise FileNotFoundError(
            f"{len(missing)} images missing. "
            f"Examples: {sorted(missing)[:5]}"
        )

    # Resume previously interrupted evaluations.
    completed = set()

    has_output = (
        output_path.exists()
        and output_path.stat().st_size > 0
    )

    if has_output:
        with output_path.open(
            newline="", encoding="utf-8-sig"
        ) as f:
            reader = csv.DictReader(f)

            if reader.fieldnames != FIELDS:
                raise ValueError(
                    "Existing output has incompatible CSV columns."
                )

            for row in reader:
                if (
                    row["model"] != MODEL_NAME
                    or row["condition"] != args.condition
                    or row["corruption"] != args.corruption
                    or row["severity"] != args.severity
                    or row["restoration_method"]
                    != args.restoration_method
                ):
                    raise ValueError(
                        "Existing output belongs to another run."
                    )

                question_id = row["question_id"]

                if question_id in completed:
                    raise ValueError(
                        "Duplicate question IDs in output CSV."
                    )

                completed.add(question_id)

        if not completed.issubset(set(question_ids)):
            raise ValueError(
                "Output contains IDs absent from questions.csv."
            )

    # Select questions that are not completed.
    pending = [
        row
        for row in questions
        if row["question_id"] not in completed
    ]

    if args.limit:
        pending = pending[:args.limit]

    print(
        f"Condition: {args.condition} "
        f"| Image directory: {image_dir}",
        flush=True,
    )

    print(
        f"Questions: {len(questions)} "
        f"| Already saved: {len(completed)} "
        f"| To run: {len(pending)}",
        flush=True,
    )

    if not pending:
        print("No remaining questions.", flush=True)
        return

    # Import GPU libraries only when inference is needed.
    import torch
    from PIL import Image
    from transformers import (
        AutoProcessor,
        Qwen2_5_VLForConditionalGeneration,
    )

    # Check GPU.
    if not torch.cuda.is_available():
        raise RuntimeError(
            "Run this script inside a CHIP GPU job."
        )

    if not torch.cuda.is_bf16_supported():
        raise RuntimeError(
            "This GPU does not support bfloat16."
        )

    print(
        f"GPU: {torch.cuda.get_device_name(0)}",
        flush=True,
    )

    # Load processor.
    print("Loading processor...", flush=True)

    processor = AutoProcessor.from_pretrained(MODEL_ID)

    # Load Qwen2.5-VL-7B.
    print(
        "Loading Qwen 7B in bfloat16...",
        flush=True,
    )

    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        MODEL_ID,
        dtype=torch.bfloat16,
        device_map={"": 0},
        attn_implementation="sdpa",
    )

    model.eval()

    # Create output directory.
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Save predictions.
    with output_path.open(
        "a",
        newline="",
        encoding="utf-8",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=FIELDS,
        )

        if not has_output:
            writer.writeheader()
            f.flush()

        # Run inference for each question.
        for index, row in enumerate(
            pending,
            start=1,
        ):

            question = row["question"].strip()

            if not question.lower().endswith(
                "answer only yes or no."
            ):
                question += " Answer only Yes or No."

            # Build Qwen conversation.
            conversation = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {
                            "type": "text",
                            "text": question,
                        },
                    ],
                }
            ]

            prompt = processor.apply_chat_template(
                conversation,
                tokenize=False,
                add_generation_prompt=True,
            )

            # Load image from selected directory.
            with Image.open(
                image_dir / row["file_name"]
            ) as source:

                image = source.convert("RGB")

                inputs = processor(
                    text=[prompt],
                    images=[image],
                    return_tensors="pt",
                )

            # Move inputs to GPU.
            inputs = {
                key: (
                    value.to(
                        "cuda",
                        dtype=model.dtype,
                    )
                    if value.is_floating_point()
                    else value.to("cuda")
                )
                if isinstance(value, torch.Tensor)
                else value
                for key, value in inputs.items()
            }

            # Generate answer.
            with torch.inference_mode():
                output_ids = model.generate(
                    **inputs,
                    max_new_tokens=12,
                    do_sample=False,
                )

            generated = output_ids[
                :,
                inputs["input_ids"].shape[1]:,
            ]

            raw_answer = processor.batch_decode(
                generated,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )[0].strip()

            parsed_answer = parse_yes_no(
                raw_answer
            )

            # Save prediction with evaluation metadata.
            writer.writerow(
                {
                    "question_id": row["question_id"],
                    "image_id": row["image_id"],
                    "model": MODEL_NAME,
                    "condition": args.condition,
                    "corruption": args.corruption,
                    "severity": args.severity,
                    "restoration_method":
                        args.restoration_method,
                    "raw_answer": raw_answer,
                    "parsed_answer": parsed_answer,
                }
            )

            f.flush()

            print(
                f"[{index}/{len(pending)}] "
                f"{row['question_id']} "
                f"parsed={parsed_answer} "
                f"raw={raw_answer!r}",
                flush=True,
            )

    print(
        f"Predictions saved: {output_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()

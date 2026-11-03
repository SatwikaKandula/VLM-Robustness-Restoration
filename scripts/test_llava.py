from pathlib import Path
import torch
from PIL import Image
from transformers import AutoProcessor, LlavaOnevisionForConditionalGeneration

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]
IMAGE_DIR = PROJECT_ROOT / "data" / "subset" / "images"

MODEL_ID = "llava-hf/llava-onevision-qwen2-0.5b-ov-hf"
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"

print("Device:", DEVICE)
print("Loading LLaVA-OneVision model...")

processor = AutoProcessor.from_pretrained(MODEL_ID)

model = LlavaOnevisionForConditionalGeneration.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.float16 if DEVICE == "mps" else torch.float32,
    low_cpu_mem_usage=True,
    attn_implementation="eager",
)

model = model.to(DEVICE)
model.eval()

print("Model loaded successfully!")

# Select one existing COCO image
images = sorted(
    list(IMAGE_DIR.glob("*.jpg")) +
    list(IMAGE_DIR.glob("*.png"))
)

if not images:
    raise FileNotFoundError(f"No images found in {IMAGE_DIR}")

image_path = images[0]
image = Image.open(image_path).convert("RGB")

question = "Is there a person in this image? Answer only Yes or No."

print("Image:", image_path.name)
print("Question:", question)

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
    add_generation_prompt=True,
    tokenize=False,
)

inputs = processor(
    images=image,
    text=prompt,
    return_tensors="pt",
)

inputs = {
    key: value.to(DEVICE) if isinstance(value, torch.Tensor) else value
    for key, value in inputs.items()
}

print("Running inference...")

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

print("\n--- RESULT ---")
print("Image:", image_path.name)
print("Question:", question)
print("LLaVA Answer:", answer)

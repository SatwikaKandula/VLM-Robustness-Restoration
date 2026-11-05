import argparse
from pathlib import Path
import cv2
from restore_images import restore_image

parser = argparse.ArgumentParser()
parser.add_argument("--severity", type=int, choices=[1, 3, 5], required=True)
parser.add_argument("--strength", type=float, default=25.0)
args = parser.parse_args()

root = Path(__file__).resolve().parents[1]

input_dir = Path(
    f"/umbc/class/cmsc472fa26/common/corrupted/"
    f"gaussian_noise/s{args.severity}"
)

output_dir = (
    root / "data" / "restored_shared" /
    "gaussian_noise" / f"s{args.severity}" / "opencv_nlm"
)

output_dir.mkdir(parents=True, exist_ok=True)

images = sorted(
    p for p in input_dir.iterdir()
    if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
)

if len(images) != 300:
    raise RuntimeError(f"Expected 300 images, found {len(images)}")

cv2.setNumThreads(4)

print(f"Input: {input_dir}", flush=True)
print(f"Output: {output_dir}", flush=True)
print(f"Strength: {args.strength}", flush=True)

for i, image in enumerate(images, 1):
    restore_image(
        image,
        output_dir / image.name,
        args.strength,
    )

    if i % 25 == 0 or i == len(images):
        print(f"Restored {i}/{len(images)}", flush=True)

print("Restoration completed!", flush=True)

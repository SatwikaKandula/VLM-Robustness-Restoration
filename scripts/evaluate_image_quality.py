
import csv
from pathlib import Path

import cv2
import numpy as np

from skimage.metrics import (
    peak_signal_noise_ratio,
    structural_similarity
)

ROOT = Path(__file__).resolve().parents[1]

CLEAN = ROOT / "data/subset/images"
CORRUPTED = ROOT / "data/corrupted"
RESTORED = ROOT / "data/restored"

RESULTS = ROOT / "results/final"
RESULTS.mkdir(parents=True, exist_ok=True)

METHODS = {
    "opencv_nlm": "gaussian_noise",
    "gamma": "low_light",
    "clahe": "low_light",
    "zero_dce": "low_light",
    "restormer": "motion_blur",
    "sharpening": "motion_blur",
}

SEVERITIES = [1, 3, 5]

cv2.setNumThreads(4)


def load_image(path):

    image = cv2.imread(str(path))

    if image is None:
        raise RuntimeError(f"Cannot read image: {path}")

    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def quality(reference, image):

    if reference.shape != image.shape:
        raise ValueError(
            f"Shape mismatch: "
            f"{reference.shape} vs {image.shape}"
        )

    psnr = peak_signal_noise_ratio(
        reference,
        image,
        data_range=255
    )

    ssim = structural_similarity(
        reference,
        image,
        channel_axis=2,
        data_range=255
    )

    return psnr, ssim


clean_images = sorted(
    p for p in CLEAN.iterdir()
    if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
)

assert len(clean_images) == 300

rows = []
input_cache = {}

for method, corruption in METHODS.items():

    for severity in SEVERITIES:

        print(
            f"\nProcessing {method} / "
            f"{corruption} / s{severity}",
            flush=True
        )

        for i, clean_path in enumerate(clean_images, 1):

            filename = clean_path.name

            corrupted_path = (
                CORRUPTED / corruption
                / f"s{severity}" / filename
            )

            restored_path = (
                RESTORED / method / corruption
                / f"s{severity}" / filename
            )

            clean = load_image(clean_path)

            cache_key = (
                corruption,
                severity,
                filename
            )

            if cache_key not in input_cache:

                corrupted = load_image(corrupted_path)

                input_cache[cache_key] = quality(
                    clean,
                    corrupted
                )

            input_psnr, input_ssim = input_cache[cache_key]

            restored = load_image(restored_path)

            psnr, ssim = quality(clean, restored)

            rows.append({
                "image_id": int(clean_path.stem),
                "corruption": corruption,
                "severity": severity,
                "restoration_method": method,

                "input_psnr": input_psnr,
                "input_ssim": input_ssim,

                "psnr": psnr,
                "ssim": ssim,

                "psnr_improvement": psnr - input_psnr,
                "ssim_improvement": ssim - input_ssim,

                "output_path": str(
                    restored_path.relative_to(ROOT)
                )
            })

            if i % 50 == 0:
                print(
                    f"Processed {i}/300",
                    flush=True
                )


assert len(rows) == 5400

output = RESULTS / "final_image_quality.csv"

with output.open("w", newline="") as f:

    writer = csv.DictWriter(
        f,
        fieldnames=list(rows[0].keys())
    )

    writer.writeheader()
    writer.writerows(rows)

print("\nTotal image measurements:", len(rows))
print("Saved:", output)

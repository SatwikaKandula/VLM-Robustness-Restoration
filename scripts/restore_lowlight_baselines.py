from pathlib import Path
import csv

import cv2
import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


ROOT = Path(__file__).resolve().parent.parent

CLEAN_DIR = ROOT / "data/subset/images"
INPUT_DIR = ROOT / "data/corrupted/low_light"

SEVERITIES = ["s1", "s3", "s5"]
EXPECTED_IMAGES = 300

GAMMA = 0.6
CLAHE_CLIP_LIMIT = 2.0
CLAHE_TILE_GRID = (8, 8)


def calculate_metrics(reference, image):
    psnr = peak_signal_noise_ratio(
        reference, image, data_range=255
    )
    ssim = structural_similarity(
        reference, image, channel_axis=2, data_range=255
    )
    return float(psnr), float(ssim)


def apply_gamma(image):
    lookup_table = np.array(
        [((i / 255.0) ** GAMMA) * 255 for i in range(256)],
        dtype=np.uint8
    )
    return cv2.LUT(image, lookup_table)


def apply_clahe(image):
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    lightness, a, b = cv2.split(lab)

    clahe = cv2.createCLAHE(
        clipLimit=CLAHE_CLIP_LIMIT,
        tileGridSize=CLAHE_TILE_GRID
    )

    enhanced_lightness = clahe.apply(lightness)
    enhanced_lab = cv2.merge((enhanced_lightness, a, b))

    return cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2BGR)


def main():
    methods = {
        "gamma": apply_gamma,
        "clahe": apply_clahe,
    }

    output_dirs = {
        method: ROOT / "data/restored" / method / "low_light"
        for method in methods
    }

    for output_dir in output_dirs.values():
        for severity in SEVERITIES:
            (output_dir / severity).mkdir(parents=True, exist_ok=True)

    all_rows = {method: [] for method in methods}
    new_counts = {method: 0 for method in methods}

    total = 0

    for severity in SEVERITIES:
        input_dir = INPUT_DIR / severity
        input_files = sorted(
            p for p in input_dir.iterdir()
            if p.is_file() and p.suffix.lower() in
            {".jpg", ".jpeg", ".png"}
        )

        if len(input_files) != EXPECTED_IMAGES:
            raise RuntimeError(
                f"Expected {EXPECTED_IMAGES} images in {input_dir}, "
                f"found {len(input_files)}"
            )

        print(f"\nProcessing {severity}...")

        for input_path in input_files:
            clean_path = CLEAN_DIR / input_path.name

            if not clean_path.exists():
                raise FileNotFoundError(
                    f"Missing clean reference: {clean_path}"
                )

            corrupted = cv2.imread(str(input_path))
            clean = cv2.imread(str(clean_path))

            if corrupted is None or clean is None:
                raise RuntimeError(
                    f"Could not read image: {input_path}"
                )

            if corrupted.shape != clean.shape:
                raise RuntimeError(
                    f"Image dimensions differ: {input_path.name}"
                )

            input_psnr, input_ssim = calculate_metrics(clean, corrupted)

            for method, restore_function in methods.items():
                output_path = (
                    output_dirs[method] / severity / input_path.name
                )

                restored = None

                if output_path.exists():
                    restored = cv2.imread(str(output_path))

                    if restored is None or restored.shape != clean.shape:
                        restored = None

                if restored is None:
                    restored = restore_function(corrupted)
                    if not cv2.imwrite(str(output_path), restored):
                        raise RuntimeError(
                            f"Could not save {output_path}"
                        )
                    new_counts[method] += 1

                restored_psnr, restored_ssim = calculate_metrics(
                    clean, restored
                )

                all_rows[method].append({
                    "image_id": input_path.stem,
                    "corruption": "low_light",
                    "severity": severity,
                    "restoration_method": method,
                    "input_psnr": input_psnr,
                    "input_ssim": input_ssim,
                    "psnr": restored_psnr,
                    "ssim": restored_ssim,
                    "output_path": str(
                        output_path.relative_to(ROOT)
                    ),
                })

            total += 1

            if total % 25 == 0:
                print(
                    f"Progress: {total}/900 "
                    f"({total / 900 * 100:.1f}%) | "
                    f"New gamma: {new_counts['gamma']} | "
                    f"New CLAHE: {new_counts['clahe']}"
                )

    columns = [
        "image_id", "corruption", "severity",
        "restoration_method", "input_psnr", "input_ssim",
        "psnr", "ssim", "output_path"
    ]

    for method, rows in all_rows.items():
        csv_path = ROOT / "results" / f"{method}_metrics.csv"
        csv_path.parent.mkdir(parents=True, exist_ok=True)

        with csv_path.open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)

        print(f"{method} metrics saved: {csv_path}")

    print("\n========== LOW-LIGHT BASELINES COMPLETE ==========")
    print(f"Images evaluated per method: {total}")
    print(f"New gamma images generated: {new_counts['gamma']}")
    print(f"New CLAHE images generated: {new_counts['clahe']}")
    print("Existing valid outputs were reused.")


if __name__ == "__main__":
    main()

from pathlib import Path
import sys
import csv

import cv2
import numpy as np
import torch
from skimage.metrics import structural_similarity

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models.zero_dce_arch import enhance_net_nopool

CLEAN_DIR = ROOT / "data/subset/images"
INPUT_DIR = ROOT / "data/corrupted/low_light"
OUTPUT_DIR = ROOT / "data/restored/zero_dce/low_light"
CHECKPOINT = ROOT / "pretrained/zero_dce/Epoch99.pth"
METRICS_FILE = ROOT / "results/zero_dce_metrics.csv"

SEVERITIES = ["s1", "s3", "s5"]
EXTENSIONS = {".jpg", ".jpeg", ".png"}


def calculate_metrics(clean, restored):
    psnr = cv2.PSNR(clean, restored)
    ssim = structural_similarity(
        clean, restored,
        channel_axis=2,
        data_range=255
    )
    return float(psnr), float(ssim)


def main():
    clean_images = {
        p.name: p for p in CLEAN_DIR.iterdir()
        if p.is_file() and p.suffix.lower() in EXTENSIONS
    }

    # Verify all 900 inputs and their clean references before starting.
    files_by_severity = {}

    for severity in SEVERITIES:
        folder = INPUT_DIR / severity
        files = sorted(
            p for p in folder.iterdir()
            if p.is_file() and p.suffix.lower() in EXTENSIONS
        )

        if len(files) != 300:
            raise RuntimeError(
                f"Expected 300 images in {folder}, found {len(files)}"
            )

        missing = [p.name for p in files if p.name not in clean_images]
        if missing:
            raise RuntimeError(
                f"Missing clean references for {severity}: {missing[:5]}"
            )

        files_by_severity[severity] = files

    # Load Zero-DCE.
    device = torch.device("cpu")
    print(f"Loading Zero-DCE on {device}...")

    model = enhance_net_nopool().to(device)
    checkpoint = torch.load(
        CHECKPOINT,
        map_location=device,
        weights_only=True
    )
    model.load_state_dict(checkpoint, strict=True)
    model.eval()

    rows = []
    total = 900
    processed = 0

    for severity in SEVERITIES:
        print(f"\nProcessing low_light/{severity}...")

        output_folder = OUTPUT_DIR / severity
        output_folder.mkdir(parents=True, exist_ok=True)

        for path in files_by_severity[severity]:
            corrupted_bgr = cv2.imread(str(path))
            clean_bgr = cv2.imread(str(clean_images[path.name]))

            if corrupted_bgr is None or clean_bgr is None:
                raise RuntimeError(f"Could not read {path.name}")

            if corrupted_bgr.shape[:2] != clean_bgr.shape[:2]:
                corrupted_bgr = cv2.resize(
                    corrupted_bgr,
                    (clean_bgr.shape[1], clean_bgr.shape[0])
                )

            corrupted_rgb = cv2.cvtColor(
                corrupted_bgr, cv2.COLOR_BGR2RGB
            )
            clean_rgb = cv2.cvtColor(
                clean_bgr, cv2.COLOR_BGR2RGB
            )

            tensor = torch.from_numpy(
                corrupted_rgb.astype(np.float32) / 255.0
            ).permute(2, 0, 1).unsqueeze(0).to(device)

            with torch.inference_mode():
                _, enhanced, _ = model(tensor)

            enhanced_rgb = (
                enhanced.squeeze(0)
                .clamp(0, 1)
                .permute(1, 2, 0)
                .cpu()
                .numpy()
            )
            enhanced_rgb = np.rint(
                enhanced_rgb * 255
            ).astype(np.uint8)

            if enhanced_rgb.shape[:2] != clean_rgb.shape[:2]:
                enhanced_rgb = cv2.resize(
                    enhanced_rgb,
                    (clean_rgb.shape[1], clean_rgb.shape[0])
                )

            output_path = output_folder / path.name
            enhanced_bgr = cv2.cvtColor(
                enhanced_rgb, cv2.COLOR_RGB2BGR
            )

            if not cv2.imwrite(
                str(output_path),
                enhanced_bgr,
                [cv2.IMWRITE_JPEG_QUALITY, 95]
                if output_path.suffix.lower() in {".jpg", ".jpeg"}
                else []
            ):
                raise RuntimeError(f"Could not save {output_path}")

            # Evaluate the actual saved image.
            saved_bgr = cv2.imread(str(output_path))
            saved_rgb = cv2.cvtColor(
                saved_bgr, cv2.COLOR_BGR2RGB
            )

            input_psnr, input_ssim = calculate_metrics(
                clean_rgb, corrupted_rgb
            )
            restored_psnr, restored_ssim = calculate_metrics(
                clean_rgb, saved_rgb
            )

            rows.append({
                "image_id": path.stem,
                "corruption": "low_light",
                "severity": severity,
                "restoration_method": "zero_dce",
                "input_psnr": input_psnr,
                "input_ssim": input_ssim,
                "psnr": restored_psnr,
                "ssim": restored_ssim,
                "output_path": str(output_path.relative_to(ROOT))
            })

            processed += 1

            if processed % 25 == 0:
                print(f"Progress: {processed}/{total}")

    # Write a fresh, dedicated CSV to avoid duplicate rows on reruns.
    METRICS_FILE.parent.mkdir(parents=True, exist_ok=True)

    fields = [
        "image_id", "corruption", "severity",
        "restoration_method", "input_psnr", "input_ssim",
        "psnr", "ssim", "output_path"
    ]

    with METRICS_FILE.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    print("\nZero-DCE restoration completed!")
    print(f"Processed: {processed}/{total}")
    print(f"Images: {OUTPUT_DIR}")
    print(f"Metrics: {METRICS_FILE}")

    for severity in SEVERITIES:
        subset = [r for r in rows if r["severity"] == severity]

        print(f"\n{severity} averages:")
        for metric in ["input_psnr", "psnr", "input_ssim", "ssim"]:
            average = np.mean([r[metric] for r in subset])
            print(f"{metric}: {average:.4f}")


if __name__ == "__main__":
    main()

import sys
import csv
from pathlib import Path

import cv2
import yaml
import torch
import numpy as np
import torch.nn.functional as F
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

ROOT = Path(__file__).resolve().parents[1]
RESTORMER_DIR = ROOT / "third_party" / "Restormer"
CONFIG_PATH = (
    RESTORMER_DIR / "Motion_Deblurring" / "Options"
    / "Deblurring_Restormer.yml"
)
CHECKPOINT_PATH = ROOT / "pretrained" / "restormer" / "motion_deblurring.pth"
REFERENCE_DIR = ROOT / "data" / "subset" / "images"
CORRUPTED_DIR = ROOT / "data" / "corrupted" / "motion_blur"
RESTORED_DIR = ROOT / "data" / "restored"
RESULTS_DIR = ROOT / "results"

SEVERITIES = ("s1", "s3", "s5")
EXPECTED_IMAGES_PER_SEVERITY = 300
JPEG_QUALITY = 95

# Select the available accelerator.
if torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
elif torch.cuda.is_available():
    DEVICE = torch.device("cuda")
else:
    DEVICE = torch.device("cpu")

print(f"Using device: {DEVICE}", flush=True)


def load_rgb(path):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"Could not read image: {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def save_rgb(path, image):
    path.parent.mkdir(parents=True, exist_ok=True)
    image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

    extension = path.suffix.lower()
    if extension in (".jpg", ".jpeg"):
        success = cv2.imwrite(
            str(path),
            image_bgr,
            [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY]
        )
    else:
        success = cv2.imwrite(str(path), image_bgr)

    if not success:
        raise RuntimeError(f"Could not save image: {path}")


def calculate_metrics(prediction, reference):
    pred_float = prediction.astype(np.float32) / 255.0
    ref_float = reference.astype(np.float32) / 255.0

    psnr = peak_signal_noise_ratio(
        ref_float, pred_float, data_range=1.0
    )
    ssim = structural_similarity(
        ref_float,
        pred_float,
        channel_axis=2,
        data_range=1.0
    )
    return float(psnr), float(ssim)


def sharpen(image):
    smooth = cv2.GaussianBlur(image, (0, 0), sigmaX=1.0)
    return cv2.addWeighted(image, 1.5, smooth, -0.5, 0)


def load_restormer():
    sys.path.insert(0, str(RESTORMER_DIR))

    from basicsr.models.archs.restormer_arch import Restormer

    with open(CONFIG_PATH, "r") as f:
        config = yaml.safe_load(f)

    network_config = config["network_g"].copy()
    network_config.pop("type", None)

    model = Restormer(**network_config)

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location="cpu",
        weights_only=False
    )
    state_dict = checkpoint.get("params", checkpoint)
    model.load_state_dict(state_dict, strict=True)

    model.to(DEVICE)
    model.eval()

    print("Restormer checkpoint loaded successfully.", flush=True)
    return model


def restore_with_restormer(model, image):
    height, width = image.shape[:2]

    tensor = torch.from_numpy(
        np.ascontiguousarray(image.transpose(2, 0, 1))
    ).float().unsqueeze(0).to(DEVICE) / 255.0

    # Restormer requires spatial dimensions divisible by 8.
    pad_h = (8 - height % 8) % 8
    pad_w = (8 - width % 8) % 8

    if pad_h or pad_w:
        tensor = F.pad(
            tensor,
            (0, pad_w, 0, pad_h),
            mode="reflect"
        )

    with torch.inference_mode():
        output = model(tensor)

    output = output[:, :, :height, :width].clamp(0, 1)
    output = output.squeeze(0).cpu().numpy().transpose(1, 2, 0)

    return np.clip(output * 255.0, 0, 255).astype(np.uint8)


def find_reference(image_stem):
    matches = []
    for extension in (".jpg", ".jpeg", ".png"):
        candidate = REFERENCE_DIR / f"{image_stem}{extension}"
        if candidate.exists():
            matches.append(candidate)

    if not matches:
        raise FileNotFoundError(
            f"Clean reference missing for image: {image_stem}"
        )

    return matches[0]


def write_metrics_row(writer, image_path, severity, method,
                      input_psnr, input_ssim, output_psnr, output_ssim,
                      output_path):
    writer.writerow({
        "image_id": image_path.stem,
        "corruption": "motion_blur",
        "severity": severity,
        "restoration_method": method,
        "input_psnr": input_psnr,
        "input_ssim": input_ssim,
        "psnr": output_psnr,
        "ssim": output_ssim,
        "output_path": str(output_path.relative_to(ROOT))
    })


def main():
    # Check required files and dataset before starting.
    for required_path in (CONFIG_PATH, CHECKPOINT_PATH, REFERENCE_DIR):
        if not required_path.exists():
            raise FileNotFoundError(f"Required path not found: {required_path}")

    image_lists = {}
    for severity in SEVERITIES:
        folder = CORRUPTED_DIR / severity
        if not folder.is_dir():
            raise FileNotFoundError(f"Missing input folder: {folder}")

        paths = sorted(
            p for p in folder.iterdir()
            if p.suffix.lower() in (".jpg", ".jpeg", ".png")
        )

        if len(paths) != EXPECTED_IMAGES_PER_SEVERITY:
            raise RuntimeError(
                f"{severity}: expected {EXPECTED_IMAGES_PER_SEVERITY} images, "
                f"found {len(paths)}. Stopping before processing."
            )

        image_lists[severity] = paths

    total_images = sum(len(paths) for paths in image_lists.values())
    print(f"Validated {total_images} motion-blur images.", flush=True)

    model = load_restormer()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    restormer_csv = RESULTS_DIR / "restormer_metrics.csv"
    sharpening_csv = RESULTS_DIR / "sharpening_metrics.csv"

    columns = [
        "image_id",
        "corruption",
        "severity",
        "restoration_method",
        "input_psnr",
        "input_ssim",
        "psnr",
        "ssim",
        "output_path"
    ]

    processed = 0
    rest_generated = 0
    sharp_generated = 0

    # Rebuild complete CSVs, reusing existing restored images.
    with open(restormer_csv, "w", newline="") as rest_file, \
         open(sharpening_csv, "w", newline="") as sharp_file:

        rest_writer = csv.DictWriter(rest_file, fieldnames=columns)
        sharp_writer = csv.DictWriter(sharp_file, fieldnames=columns)
        rest_writer.writeheader()
        sharp_writer.writeheader()

        for severity in SEVERITIES:
            print(f"\\nProcessing {severity}...", flush=True)

            rest_output_dir = (
                RESTORED_DIR / "restormer" / "motion_blur" / severity
            )
            sharp_output_dir = (
                RESTORED_DIR / "sharpening" / "motion_blur" / severity
            )
            rest_output_dir.mkdir(parents=True, exist_ok=True)
            sharp_output_dir.mkdir(parents=True, exist_ok=True)

            for image_path in image_lists[severity]:
                reference_path = find_reference(image_path.stem)

                corrupted = load_rgb(image_path)
                clean = load_rgb(reference_path)

                if corrupted.shape != clean.shape:
                    raise ValueError(
                        f"Dimension mismatch for {image_path.name}: "
                        f"input {corrupted.shape}, reference {clean.shape}"
                    )

                input_psnr, input_ssim = calculate_metrics(corrupted, clean)

                rest_path = rest_output_dir / image_path.name
                sharp_path = sharp_output_dir / image_path.name

                # Reuse an existing Restormer result whenever possible.
                if rest_path.exists():
                    try:
                        saved_restored = load_rgb(rest_path)
                        if saved_restored.shape != clean.shape:
                            raise ValueError("Incorrect output dimensions")
                    except Exception:
                        print(
                            f"Regenerating invalid Restormer output: "
                            f"{rest_path.name}",
                            flush=True
                        )
                        rest_path.unlink()
                        saved_restored = None
                else:
                    saved_restored = None

                if saved_restored is None:
                    restormer_image = restore_with_restormer(
                        model, corrupted
                    )
                    save_rgb(rest_path, restormer_image)
                    saved_restored = load_rgb(rest_path)
                    rest_generated += 1

                # Reuse an existing sharpening result whenever possible.
                if sharp_path.exists():
                    try:
                        saved_sharpened = load_rgb(sharp_path)
                        if saved_sharpened.shape != clean.shape:
                            raise ValueError("Incorrect output dimensions")
                    except Exception:
                        print(
                            f"Regenerating invalid sharpening output: "
                            f"{sharp_path.name}",
                            flush=True
                        )
                        sharp_path.unlink()
                        saved_sharpened = None
                else:
                    saved_sharpened = None

                if saved_sharpened is None:
                    sharpening_image = sharpen(corrupted)
                    save_rgb(sharp_path, sharpening_image)
                    saved_sharpened = load_rgb(sharp_path)
                    sharp_generated += 1

                # Calculate metrics from the actual saved files.
                rest_psnr, rest_ssim = calculate_metrics(
                    saved_restored, clean
                )
                sharp_psnr, sharp_ssim = calculate_metrics(
                    saved_sharpened, clean
                )

                write_metrics_row(
                    rest_writer, image_path, severity, "restormer",
                    input_psnr, input_ssim, rest_psnr, rest_ssim, rest_path
                )
                write_metrics_row(
                    sharp_writer, image_path, severity, "sharpening",
                    input_psnr, input_ssim, sharp_psnr, sharp_ssim, sharp_path
                )

                processed += 1

                if processed % 10 == 0:
                    rest_file.flush()
                    sharp_file.flush()

                if processed % 25 == 0 or processed == total_images:
                    print(
                        f"Progress: {processed}/{total_images} "
                        f"({processed / total_images * 100:.1f}%) | "
                        f"New Restormer outputs: {rest_generated} | "
                        f"New sharpening outputs: {sharp_generated}",
                        flush=True
                    )

            rest_file.flush()
            sharp_file.flush()

    print("\\n========== RESTORATION COMPLETE ==========")
    print(f"Images evaluated per method: {processed}")
    print(f"New Restormer images generated: {rest_generated}")
    print(f"New sharpening images generated: {sharp_generated}")
    print(f"Restormer metrics: {restormer_csv}")
    print(f"Sharpening metrics: {sharpening_csv}")
    print("Existing valid outputs were reused.")


if __name__ == "__main__":
    main()

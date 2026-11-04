
import argparse
import hashlib
from pathlib import Path

import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]

INPUT_DIR = ROOT / "data" / "subset" / "images"

# Gaussian noise standard deviations for pixel values 0-255.
NOISE_LEVELS = {
    1: 10,
    2: 20,
    3: 30,
    4: 40,
    5: 50,
}


def add_gaussian_noise(image, severity, seed):
    image_array = np.asarray(
        image.convert("RGB"),
        dtype=np.float32,
    )

    rng = np.random.default_rng(seed)

    noise = rng.normal(
        loc=0,
        scale=NOISE_LEVELS[severity],
        size=image_array.shape,
    )

    corrupted = np.clip(
        image_array + noise,
        0,
        255,
    ).astype(np.uint8)

    return Image.fromarray(corrupted)


def main():
    parser = argparse.ArgumentParser(
        description="Generate Gaussian-noise corrupted images."
    )

    parser.add_argument(
        "--severity",
        type=int,
        choices=[1, 2, 3, 4, 5],
        default=1,
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Number of images to process; 0 means all.",
    )

    args = parser.parse_args()

    if args.limit < 0:
        parser.error("--limit must be zero or positive.")

    if not INPUT_DIR.is_dir():
        raise FileNotFoundError(
            f"Input folder not found: {INPUT_DIR}"
        )

    output_dir = (
        ROOT
        / "data"
        / "corrupted"
        / "gaussian_noise"
        / f"severity_{args.severity}"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    supported_extensions = {".jpg", ".jpeg", ".png"}

    images = sorted(
        path
        for path in INPUT_DIR.iterdir()
        if path.is_file()
        and path.suffix.lower() in supported_extensions
    )

    if not images:
        raise ValueError("No supported images found.")

    if args.limit:
        images = images[:args.limit]

    print(f"Input directory: {INPUT_DIR}")
    print(f"Output directory: {output_dir}")
    print(f"Corruption: Gaussian noise")
    print(f"Severity: {args.severity}")
    print(f"Images to process: {len(images)}")

    for index, image_path in enumerate(images, start=1):

        # Produce repeatable noise for each filename.
        seed_bytes = hashlib.sha256(
            image_path.name.encode("utf-8")
        ).digest()[:8]

        seed = int.from_bytes(seed_bytes, "big")

        with Image.open(image_path) as image:
            corrupted_image = add_gaussian_noise(
                image,
                severity=args.severity,
                seed=seed,
            )

        output_path = output_dir / image_path.name

        if image_path.suffix.lower() in {".jpg", ".jpeg"}:
            corrupted_image.save(
                output_path,
                quality=95,
                subsampling=0,
            )
        else:
            corrupted_image.save(output_path)

        print(
            f"[{index}/{len(images)}] Saved: {image_path.name}",
            flush=True,
        )

    print("Corruption generation completed.")
    print(f"Images saved in: {output_dir}")


if __name__ == "__main__":
    main()

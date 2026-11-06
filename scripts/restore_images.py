
import argparse
from pathlib import Path

import cv2


ROOT = Path(__file__).resolve().parents[1]

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def restore_image(image_path, output_path, strength):
    # Read the corrupted image.
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)

    if image is None:
        raise ValueError(f"Cannot read image: {image_path}")

    # Apply Non-Local Means denoising.
    restored = cv2.fastNlMeansDenoisingColored(
        image,
        None,
        h=strength,
        hColor=strength,
        templateWindowSize=7,
        searchWindowSize=21,
    )

    # Preserve filenames and save high-quality images.
    if output_path.suffix.lower() in {".jpg", ".jpeg"}:
        success = cv2.imwrite(
            str(output_path),
            restored,
            [cv2.IMWRITE_JPEG_QUALITY, 95],
        )
    else:
        success = cv2.imwrite(str(output_path), restored)

    if not success:
        raise IOError(f"Could not save: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Restore Gaussian-noise corrupted images."
    )

    parser.add_argument(
        "--severity",
        type=int,
        choices=[1, 2, 3, 4, 5],
        default=5,
    )

    parser.add_argument(
        "--strength",
        type=float,
        default=25.0,
        help="NLM denoising strength.",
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

    if args.strength <= 0:
        parser.error("--strength must be positive.")

    input_dir = (
        ROOT
        / "data"
        / "corrupted"
        / "gaussian_noise"
        / f"severity_{args.severity}"
    )

    output_dir = (
        ROOT
        / "data"
        / "restored"
        / "gaussian_noise"
        / f"severity_{args.severity}"
        / "opencv_nlm"
    )

    if not input_dir.is_dir():
        raise FileNotFoundError(
            f"Corrupted image folder not found: {input_dir}"
        )

    output_dir.mkdir(parents=True, exist_ok=True)

    images = sorted(
        path
        for path in input_dir.iterdir()
        if path.is_file()
        and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )

    if not images:
        raise ValueError("No images found.")

    if args.limit:
        images = images[:args.limit]

    print(f"Input directory: {input_dir}")
    print(f"Output directory: {output_dir}")
    print(f"Restoration method: OpenCV NLM")
    print(f"Severity: {args.severity}")
    print(f"Denoising strength: {args.strength}")
    print(f"Images to process: {len(images)}")

    for index, image_path in enumerate(images, start=1):
        output_path = output_dir / image_path.name

        restore_image(
            image_path,
            output_path,
            args.strength,
        )

        print(
            f"[{index}/{len(images)}] Restored: {image_path.name}",
            flush=True,
        )

    print("Image restoration completed.")
    print(f"Restored images saved in: {output_dir}")


if __name__ == "__main__":
    main()

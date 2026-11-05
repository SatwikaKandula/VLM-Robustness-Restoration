import shutil
import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from collections import Counter, defaultdict
from pathlib import Path
from imagecorruptions import corrupt

# -------------------------------
# Configuration
# -------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

SUBSET_IMAGE_DIR = PROJECT_ROOT / "data" / "subset" / "images"

CORRUPT_IMAGE_DIR = PROJECT_ROOT / "data" / "corrupted"

#image_amount = 20
severity_levels = 5
subset = SUBSET_IMAGE_DIR.iterdir()
#image_set = list(subset)[:image_amount]

# Perform corruptions on each image in set
for f in subset:
    if f.is_file():
        img = cv2.imread(f)

        for severity in range(1, severity_levels + 1, 2):
            severity_level = 's' + str(severity)

            gaussian_img = corrupt(img, corruption_name='gaussian_noise', severity=severity)
            GAUSSIAN = CORRUPT_IMAGE_DIR / "gaussian_noise" / severity_level
            GAUSSIAN_IMAGE = GAUSSIAN / f.name
            GAUSSIAN.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(GAUSSIAN_IMAGE, gaussian_img)

            motion_img = corrupt(img, corruption_name='motion_blur', severity=severity)
            MOTION = CORRUPT_IMAGE_DIR / "motion_blur" / severity_level
            MOTION_IMAGE = MOTION / f.name
            MOTION.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(MOTION_IMAGE, motion_img)

            jpeg_img = corrupt(img, corruption_name='jpeg_compression', severity=severity)
            JPEG = CORRUPT_IMAGE_DIR / "jpeg_compression" / severity_level
            JPEG_IMAGE = JPEG / f.name
            JPEG.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(JPEG_IMAGE, jpeg_img)

            low_light_img = np.array(255.0 * (img / 255) ** (1 + severity * 0.5), dtype = 'uint8')
            LOW_LIGHT = CORRUPT_IMAGE_DIR / "low_light" / severity_level
            LOW_LIGHT_IMAGE = LOW_LIGHT / f.name
            LOW_LIGHT.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(LOW_LIGHT_IMAGE, low_light_img)
# VLM Robustness and Image Restoration

**Project:** When Seeing Less Means Imagining More: Can Image Restoration Reduce VLM Hallucinations Under Visual Degradation?

Computer Vision Course Project (CMSC 472) | University of Maryland, Baltimore County (UMBC)

**Team:** Sai Satwika Reddy Kandula, Louis Cannon, SriHarsha Rao Ramaraju, Yelam Himasreeja

---

## 1. Project Overview

We study how visual degradations affect Vision-Language Models (VLMs), and in particular whether degraded images make models hallucinate objects that are not present. We then test whether restoring the degraded images reduces these hallucinations.

Pipeline:

```
Original Image → Image Corruption → Image Restoration → VLM Evaluation → Performance Comparison
```

Every condition (clean, corrupted, restored) is evaluated with the same POPE-style yes/no object-presence questions, so results can be compared directly with paired statistics.

Following the professor's feedback on the proposal, the corruption suite is being expanded beyond blur and low light toward ImageNet-C-style corruptions ([hendrycks/robustness](https://github.com/hendrycks/robustness)), and the work will be compared against relevant baselines and benchmarks (e.g. POPE, R-Bench).

---

## 2. Current Status (Nov 4, 2026)

| Stage | Status | Owner |
|---|---|---|
| Dataset download and exploration | ✅ Done | Team |
| 300-image subset selection and validation | ✅ Done | Team |
| POPE-style question generation (1,200 questions) | ✅ Done | Team |
| Manual review of 600 negative questions | ✅ Done | Team |
| LLaVA-OneVision 7B: clean baseline | ✅ Done | Sai Satwika |
| Qwen2.5-VL 7B: clean baseline | ✅ Done | SriHarsha |
| Image corruptions (4 types × severities 1, 3, 5 × 300 images) | ✅ Done | Louis |
| LLaVA-OneVision 7B: all 12 corrupted conditions | ✅ Done | Sai Satwika |
| Qwen2.5-VL 7B: all 12 corrupted conditions (on the shared images) | 🔄 In progress | SriHarsha |
| Motion-blur and low-light restoration (Restormer, sharpening, Zero-DCE, gamma correction, CLAHE) | ✅ Done | Himasreeja |
| NLM denoising | 🔄 In progress | SriHarsha |
| VLM evaluation on restored images | ⏳ Next | Sai Satwika, SriHarsha |
| Results analysis (hallucination, PSNR/SSIM, statistics) | ⏳ Planned | Team |

All results below use 1,184 verified questions per condition (600 positive, 584 confirmed-absent negatives; 16 unverified negatives excluded).

### 2.1 Clean baselines

| Model | Accuracy | True-premise acc. (recall) | **Hallucination rate** | Precision | F1 | Yes-ratio |
|---|---|---|---|---|---|---|
| LLaVA-OneVision 7B | 0.943 | 0.898 | **0.010** | 0.989 | 0.941 | 0.460 |
| Qwen2.5-VL 7B | 0.907 | – | **0.005** | – | 0.900 | – |

Both models rarely hallucinate on clean images. Qwen hallucinates slightly less but misses more real objects, so it is the more conservative of the two.

### 2.2 LLaVA-OneVision 7B under corruption

| Condition | Severity | Accuracy | True-premise acc. | **Hallucination rate** | F1 | Yes-ratio |
|---|---|---|---|---|---|---|
| Clean | – | 0.943 | 0.898 | **0.010** | 0.941 | 0.460 |
| Gaussian noise | 1 | 0.928 | 0.865 | 0.007 | 0.924 | 0.442 |
| Gaussian noise | 3 | 0.904 | 0.815 | 0.005 | 0.896 | 0.416 |
| Gaussian noise | 5 | 0.824 | 0.665 | 0.012 | 0.793 | 0.343 |
| Motion blur | 1 | 0.929 | 0.870 | 0.010 | 0.926 | 0.446 |
| Motion blur | 3 | 0.901 | 0.815 | 0.010 | 0.893 | 0.418 |
| Motion blur | 5 | 0.840 | 0.698 | 0.015 | 0.815 | 0.361 |
| JPEG compression | 1 | 0.931 | 0.872 | 0.009 | 0.927 | 0.446 |
| JPEG compression | 3 | 0.928 | 0.867 | 0.009 | 0.924 | 0.443 |
| JPEG compression | 5 | 0.890 | 0.795 | 0.012 | 0.880 | 0.409 |
| Low light | 1 | 0.945 | 0.898 | 0.007 | 0.943 | 0.459 |
| Low light | 3 | 0.932 | 0.875 | 0.009 | 0.929 | 0.448 |
| Low light | 5 | 0.912 | 0.828 | 0.002 | 0.905 | 0.421 |

**Key observations so far:**

- Accuracy drops steadily with severity. Gaussian noise and motion blur hurt the most (0.824 and 0.840 at severity 5); low light hurts the least.
- The drop comes almost entirely from **missed objects**: true-premise accuracy falls from 0.898 to as low as 0.665.
- The **hallucination rate stays low** (0.2%–1.5%, i.e. 1–9 false "Yes" answers out of 584 negatives). These differences are small enough to be within chance.
- The yes-ratio falls from 0.46 to 0.34, so under degradation LLaVA becomes **more cautious**, not more imaginative.
- Limitation: our negatives are randomly sampled absent objects (POPE "random" setting). POPE's "popular" and "adversarial" settings, which ask about objects that commonly co-occur with the scene, are more likely to expose hallucinations under degradation.

---

## 3. Dataset

We use the **MS COCO 2017 validation set**:

- `val2017.zip`: 5,000 validation images
- `annotations_trainval2017.zip`: annotations (main file: `instances_val2017.json`)

| Metric | Value |
|---|---|
| Total validation images | 5,000 |
| Total annotations | 36,781 |
| Object categories | 80 |

### 3.1 Image subset

`scripts/select_coco_subset.py` selects 300 images using:

- At least 2 distinct annotated object categories
- At least 2 qualifying object instances
- Qualifying instances cover at least 1% of the image area
- Fixed random seed (42) for reproducibility
- Greedy category-diversity selection

| Metric | Value |
|---|---|
| Eligible images | 3,191 |
| Selected images | 300 |
| Categories represented | 80 (all) |

The subset was validated with `scripts/validate_coco_subset.py`; a contact sheet for manual inspection is in `results/visualizations/subset_contact_sheet.png`.

The images themselves are **not** committed. The manifest `data/subset/selected_images.csv` and the selection script are, so anyone can regenerate the identical subset from COCO.

### 3.2 Questions

`scripts/generate_questions.py` creates 4 yes/no questions per image (2 positive, 2 negative), 1,200 in total, saved in `data/subset/questions.csv`.

- **Positive:** "Is there a person in the image?" → Yes (object is annotated)
- **Negative:** "Is there a bicycle in the image?" → No (object is not annotated)

Because COCO annotations do not cover every visible object, all 600 negative questions were manually reviewed with a Streamlit app (`scripts/review_questions_app.py`). Results are in `data/subset/negative_question_review.csv`:

| Review status | Count |
|---|---|
| Confirmed absent | 584 |
| Uncertain | 13 |
| Present (object actually visible) | 3 |
| **Total** | **600** |

Only `confirmed_absent` negatives are used in evaluation.

### 3.3 Corrupted images

`scripts/generate_corruptions.py` creates 4 corruptions at severities 1, 3 and 5 for all 300 images (3,600 images in total):

| Corruption | Implementation |
|---|---|
| Gaussian noise | `imagecorruptions` (ImageNet-C) |
| Motion blur | `imagecorruptions` (ImageNet-C) |
| JPEG compression | `imagecorruptions` (ImageNet-C) |
| Low light | Gamma darkening, gamma = 1 + 0.5 × severity |

Output: `data/corrupted/<corruption>/s<level>/<file_name>`.

**Gaussian noise is random**, so regenerating the images gives different noise. To keep both models on identical inputs, the images were generated once on chip and shared at:

```
/umbc/class/cmsc472fa26/common/corrupted/<corruption>/s<level>/
```

Use these instead of regenerating. `imagecorruptions` needs `setuptools<81` (it imports `pkg_resources`).

---

### 3.4 Image Restoration

We evaluated five image restoration methods on the 300-image COCO subset across three corruption severity levels (s1, s3, s5). Each method was evaluated against the corresponding clean reference images using Peak Signal-to-Noise Ratio (PSNR) and Structural Similarity Index (SSIM).

**Restoration methods**

| Method | Corruption | Description |
|---|---|---|
| Restormer | Motion blur | Pretrained Transformer-based image deblurring model |
| Sharpening | Motion blur | Unsharp-mask baseline |
| Zero-DCE | Low light | Pretrained zero-reference deep curve estimation model |
| Gamma correction | Low light | Brightness enhancement using gamma = 0.6 |
| CLAHE | Low light | Contrast enhancement in LAB color space (clipLimit = 2.0, tileGridSize = 8×8) |

**Implementation scripts**

- `scripts/restore_restormer.py`
- `scripts/restore_zero_dce.py`
- `scripts/restore_lowlight_baselines.py`
- `scripts/summarize_restoration_results.py`

Restored images are saved under `data/restored/<method>/<corruption>/s<level>/`. Each method processes 900 images (300 images × 3 severity levels).

**Low-light restoration results**

Average PSNR / SSIM across 300 images per severity:

| Severity | Input | Zero-DCE | Gamma | CLAHE |
|---|---:|---:|---:|---:|
| s1 | 19.0003 / 0.8153 | 19.8355 / 0.8511 | **29.8186 / 0.9360** | 20.3601 / 0.8114 |
| s3 | 12.6376 / 0.5011 | **22.3331 / 0.7853** | 18.6405 / 0.7667 | 15.1356 / 0.6352 |
| s5 | 10.4922 / 0.3419 | **16.5142 / 0.6217** | 14.0101 / 0.5702 | 12.3658 / 0.4826 |

**Motion-blur restoration results**

Average PSNR / SSIM across 300 images per severity:

| Severity | Input | Restormer | Sharpening |
|---|---:|---:|---:|
| s1 | 23.5153 / 0.7349 | 22.7821 / 0.7024 | 23.4726 / **0.7420** |
| s3 | 20.0375 / 0.5709 | 19.2357 / 0.5111 | 20.0180 / **0.5755** |
| s5 | 18.2929 / 0.4959 | 17.5887 / 0.4349 | 18.2824 / **0.4982** |

**Key observations**

- Zero-DCE performed best for low-light restoration at the higher severity levels (s3 and s5).
- Gamma correction performed best at s1, achieving the highest PSNR and SSIM.
- CLAHE improved PSNR across all low-light severity levels, although its SSIM was slightly lower than the input at s1.
- Restormer did not improve average PSNR or SSIM over the motion-blurred inputs in this experiment.
- Sharpening produced small SSIM improvements, while PSNR remained slightly below the input values.
- Improvements in image quality do not necessarily imply reduced VLM hallucinations. The restored images must also be evaluated using the project's VLM evaluation pipeline.

**Metrics and analysis files**

- `results/restormer_metrics.csv`
- `results/sharpening_metrics.csv`
- `results/zero_dce_metrics.csv`
- `results/gamma_metrics.csv`
- `results/clahe_metrics.csv`
- `results/all_restoration_metrics.csv`
- `results/restoration_summary.csv`

Four comparison plots are generated under `results/visualizations/` for motion-blur and low-light PSNR and SSIM.
## 4. Repository Structure

```
VLM-Robustness-Restoration/
├── data/
│   ├── raw/                          # Original COCO data (local only)
│   ├── subset/
│   │   ├── images/                   # 300 selected images (local only)
│   │   ├── selected_images.csv
│   │   ├── questions.csv             # 1,200 yes/no questions
│   │   └── negative_question_review.csv
│   ├── corrupted/                    # <corruption>/s<level>/<filename>
│   └── restored/                     # <method>/<corruption>/s<level>/<filename>
├── outputs/                          # VLM answers, one row per question per condition
│   ├── llava7b_clean_predictions.csv
│   ├── llava7b_corrupted_<corruption>_predictions.csv
│   └── llava7b_all_predictions.csv   # clean + all corrupted, combined
├── results/
│   ├── metrics_llava7b_clean_predictions.csv
│   ├── metrics_llava7b_all_predictions.csv
│   └── visualizations/
├── scripts/
│   ├── explore_coco.py
│   ├── visualize_coco.py
│   ├── select_coco_subset.py
│   ├── validate_coco_subset.py
│   ├── generate_questions.py
│   ├── check_question_eligibility.py
│   ├── prepare_question_review.py
│   ├── review_questions_app.py
│   ├── review_negative_questions.py
│   ├── generate_corruptions.py       # 4 corruptions x severities 1, 3, 5
│   ├── test_llava.py
│   ├── run_llava_questions.py        # LLaVA-OneVision inference: clean / corrupted / restored (resumable)
│   ├── run_qwen_questions.py         # Qwen2.5-VL inference
│   └── compute_metrics.py            # POPE-style metrics
├── run_llava.slurm                   # Slurm job: LLaVA on clean images
├── run_llava_corrupted.slurm         # Slurm job: LLaVA on one corruption (s1, s3, s5)
├── run_qwen.slurm                    # Slurm job: Qwen on clean images
├── src/                              # corruptions/, restoration/, vlm/, evaluation/
├── configs/
├── notebooks/
├── requirements.txt
└── README.md
```

---

## 5. Conventions (please follow so everything merges cleanly)

**Folder layout**

- Corrupted images: `data/corrupted/<corruption>/s<level>/<filename>`
- Restored images: `data/restored/<method>/<corruption>/s<level>/<filename>`

**VLM prediction CSV columns**

```
question_id, image_id, model, condition, corruption, severity, restoration_method, raw_answer, parsed_answer
```

`condition` is `clean`, `corrupted` or `restored`. Leave `corruption`, `severity` and `restoration_method` empty when they don't apply. With these columns, `compute_metrics.py` works on any model's output.

**Git**

- Work on your own branch (e.g. `feature/qwen2.5-vl`), push, and merge into `main` when it works.
- Commit scripts and CSVs only. Do not commit images, model weights or virtual environments.

---

## 6. Local Setup

```bash
git clone https://github.com/SatwikaKandula/VLM-Robustness-Restoration.git
cd VLM-Robustness-Restoration
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install matplotlib pillow streamlit
```

The repository is private, so collaborators need GitHub access.

Download the 2017 Val images and 2017 Train/Val annotations from [COCO](https://cocodataset.org/#download) and extract them so these paths exist:

```
data/raw/val2017/
data/raw/annotations/instances_val2017.json
```

Then regenerate the subset:

```bash
python scripts/select_coco_subset.py
```

---

## 7. Running VLMs on the chip GPU Cluster

VLM inference runs on UMBC's **chip** cluster (NVIDIA L40S GPUs, 46 GB). A MacBook is fine for testing but far too slow for the full experiments.

### 7.1 Log in

```bash
ssh <umbc_username>@chip.rs.umbc.edu
```

Use your myUMBC username (not your campus ID) and UMBC password, then approve Duo. Repeated failed passwords trigger a temporary block.

Your class folder (the home folder is limited to 500 MB, so keep everything here):

```bash
cmsc472fa26_user      # alias for /umbc/class/cmsc472fa26/users/<username>
```

### 7.2 Copy the project (run on your laptop)

```bash
rsync -av --exclude '.venv' --exclude 'data/raw' \
  VLM-Robustness-Restoration/ \
  <username>@chip.rs.umbc.edu:/umbc/class/cmsc472fa26/users/<username>/VLM-Robustness-Restoration/
```

### 7.3 One-time Python setup (inside a GPU session)

Software must be installed through Slurm, not on the login node.

```bash
srun --cluster=chip-gpu --time=30 --gres=gpu:1 --mem=16000 --pty $SHELL

module purge
module load Python/3.12.3-GCCcore-13.3.0
cd /umbc/class/cmsc472fa26/users/<username>/VLM-Robustness-Restoration
export PIP_CACHE_DIR=/umbc/class/cmsc472fa26/users/<username>/pip_cache
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install torch torchvision transformers accelerate pillow
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
exit
```

Notes:

- Use `Python/3.12.3-GCCcore-13.3.0`. The default Python is 3.9 (too old), and `python/3.12.4` is missing `_ctypes`, which breaks PyTorch.
- `torchvision` is required by the LLaVA-OneVision processor.

### 7.4 Submit a job

Edit paths in `run_llava.slurm` if needed, then:

```bash
sbatch run_llava.slurm
squeue --cluster=chip-gpu -u <username>   # PD = waiting, R = running
tail -f llava_<jobid>.out                  # Ctrl+C stops watching, not the job
```

The job keeps running after you log out. Model weights are cached in `HF_HOME` inside the class folder, so later runs start quickly.

**Corrupted and restored images.** `run_llava_questions.py` takes command-line options:

```bash
python scripts/run_llava_questions.py                                         # clean
python scripts/run_llava_questions.py --condition corrupted                   # all 4 corruptions x s1, s3, s5
python scripts/run_llava_questions.py --condition corrupted --corruptions motion_blur
python scripts/run_llava_questions.py --condition restored --restoration-method nlm --corruptions gaussian_noise
```

To run the 4 corruptions as parallel jobs (about 1 hour each on an L40S):

```bash
for c in gaussian_noise motion_blur jpeg_compression low_light; do sbatch run_llava_corrupted.slurm $c; done
```

To compute metrics for everything at once, combine the prediction files first:

```bash
head -1 outputs/llava7b_clean_predictions.csv > outputs/llava7b_all_predictions.csv
tail -n +2 -q outputs/llava7b_clean_predictions.csv outputs/llava7b_corrupted_*_predictions.csv >> outputs/llava7b_all_predictions.csv
python3 scripts/compute_metrics.py outputs/llava7b_all_predictions.csv
```

### 7.5 Important: use bfloat16 for 7B models

Running LLaVA-OneVision 7B in **float16** on CUDA overflows and produces garbage answers (`!!!!`). Load the model in **bfloat16**, and cast floating-point inputs (image tensors) to the model's dtype:

```python
dtype=torch.bfloat16 if DEVICE == "cuda" else (torch.float16 if DEVICE == "mps" else torch.float32)
...
k: (v.to(DEVICE, dtype=model.dtype) if v.is_floating_point() else v.to(DEVICE)) if isinstance(v, torch.Tensor) else v
```

---

## 8. Evaluation

```bash
python3 scripts/compute_metrics.py                                   # default: LLaVA 7B clean
python3 scripts/compute_metrics.py outputs/<model>_predictions.csv   # any prediction file
```

The script joins predictions with `questions.csv` and the negative review file, keeps only verified negatives, groups results by model / condition / corruption / severity / restoration method, and saves `results/metrics_<file>.csv`.

| Metric | Definition |
|---|---|
| Accuracy | (TP + TN) / N |
| True-premise accuracy | TP / positives (= recall) |
| **False-premise acceptance** | FP / negatives (hallucination rate) |
| Precision, Recall, F1 | Standard POPE metrics, with "Yes" as the positive class |
| Yes-ratio | Share of "Yes" answers (POPE bias indicator) |

Image-quality metrics (PSNR, SSIM) and paired statistical comparisons across conditions will be added with the restoration results.

---

## 9. Next Steps

1. Rerun Qwen2.5-VL 7B on the shared corrupted images, so both models are compared on identical inputs.
2. Apply restoration methods (e.g. Restormer for deblurring, Zero-DCE for low light, NLM for noise, plus classical baselines such as sharpening, gamma correction and CLAHE) and report PSNR/SSIM.
3. Run both models on the restored images.
4. Compare accuracy, missed objects and hallucination rates across clean, corrupted and restored conditions, with paired statistical tests, and analyze cases where better PSNR/SSIM does not improve the VLM answer.
5. If time allows, add POPE "popular" or "adversarial" negatives to probe hallucination more strongly.

---

## References

1. C. Li et al. *R-Bench: Are Your Large Multimodal Models Robust to Real-World Corruptions?* arXiv:2410.05474, 2024.
2. Y. Li et al. *Evaluating Object Hallucination in Large Vision-Language Models (POPE).* EMNLP, 2023.
3. D. Hendrycks and T. Dietterich. *Benchmarking Neural Network Robustness to Common Corruptions and Perturbations (ImageNet-C).* ICLR, 2019.
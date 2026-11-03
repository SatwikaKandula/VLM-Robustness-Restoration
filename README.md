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

## 2. Current Status (Nov 3, 2026)

| Stage | Status | Owner |
|---|---|---|
| Dataset download and exploration | ✅ Done | Team |
| 300-image subset selection and validation | ✅ Done | Team |
| POPE-style question generation (1,200 questions) | ✅ Done | Team |
| Manual review of 600 negative questions | ✅ Done | Team |
| LLaVA-OneVision 7B: clean baseline | ✅ Done | Sai Satwika |
| Image corruptions (motion blur, low light, Gaussian noise, JPEG) | 🔄 In progress | Louis |
| Image restoration (deblurring, low-light enhancement, baselines) | 🔄 In progress | Himasreeja |
| Qwen2.5-VL 7B: clean baseline | 🔄 In progress | SriHarsha |
| VLM evaluation on corrupted and restored images | ⏳ Next | Sai Satwika, SriHarsha |
| Results analysis (hallucination, PSNR/SSIM, statistics) | ⏳ Planned | Team |

### First result: LLaVA-OneVision 7B on clean images

Evaluated on 1,184 verified questions (600 positive, 584 confirmed-absent negatives; 16 unverified negatives excluded).

| Metric | Value |
|---|---|
| Accuracy | 0.943 |
| True-premise accuracy (recall) | 0.898 |
| **False-premise acceptance (hallucination rate)** | **0.010** |
| Precision | 0.989 |
| F1 | 0.941 |
| Yes-ratio | 0.460 |
| TP / FN / FP / TN | 539 / 61 / 6 / 578 |

On clean images the model rarely hallucinates; most errors are missed objects (false "No") rather than invented ones. This is the reference point for the corrupted and restored conditions.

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

---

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
├── outputs/
│   └── llava7b_clean_predictions.csv # VLM answers, one row per question
├── results/
│   ├── metrics_llava7b_clean_predictions.csv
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
│   ├── test_llava.py
│   ├── run_llava_questions.py        # LLaVA-OneVision inference (resumable)
│   └── compute_metrics.py            # POPE-style metrics
├── run_llava.slurm                   # Slurm batch job for the chip GPU cluster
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

1. Generate corrupted images at multiple severity levels (motion blur, low light, Gaussian noise, JPEG compression).
2. Apply restoration methods (e.g. Restormer for deblurring, Zero-DCE for low light, plus classical baselines such as sharpening, gamma correction and CLAHE) and report PSNR/SSIM.
3. Run LLaVA-OneVision 7B and Qwen2.5-VL 7B on all corrupted and restored images.
4. Compare hallucination rates across clean, corrupted and restored conditions, and analyze cases where better PSNR/SSIM does not improve the VLM answer.

---

## References

1. C. Li et al. *R-Bench: Are Your Large Multimodal Models Robust to Real-World Corruptions?* arXiv:2410.05474, 2024.
2. Y. Li et al. *Evaluating Object Hallucination in Large Vision-Language Models (POPE).* EMNLP, 2023.
3. D. Hendrycks and T. Dietterich. *Benchmarking Neural Network Robustness to Common Corruptions and Perturbations (ImageNet-C).* ICLR, 2019.
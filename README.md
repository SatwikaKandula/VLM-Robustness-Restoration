# VLM Robustness and Image Restoration

**Project:** When Seeing Less Means Imagining More: Can Image Restoration Reduce VLM Hallucinations Under Visual Degradation?

Computer Vision Course Project | University of Maryland, Baltimore County (UMBC)

## 1. Project Overview

In this project, we are studying how visual degradations affect the responses of Vision-Language Models (VLMs), particularly whether degraded images cause models to hallucinate objects that are not actually present.

We also want to investigate whether restoring degraded images helps reduce these hallucinations.

Our experimental pipeline is:

**Original Image → Image Corruption → Image Restoration → VLM Evaluation → Performance Comparison**

We plan to compare VLM responses across original, corrupted, and restored images using identical object-presence questions.

## 2. Dataset

We are using **MS COCO 2017 (Validation Dataset)**.

We downloaded the following files from the [official COCO website](https://cocodataset.org/):

- `val2017.zip` — Contains 5,000 validation images.
- `annotations_trainval2017.zip` — Contains annotation files describing the objects present in COCO images.

The main annotation file used is `instances_val2017.json`.

COCO annotations contain three important sections:

- **images:** Image IDs, filenames, and dimensions.
- **annotations:** Object instances, category IDs, and bounding boxes.
- **categories:** Mapping of category IDs to object names.

These annotations will help us generate ground-truth answers for our object-presence questions. Since COCO annotations may not include every visible object, negative questions will require additional validation.

## 3. Work Completed So Far

### Step 1: Dataset Download and Setup — Completed

Downloaded and extracted the COCO 2017 validation images and annotations.

Created folders for the original dataset, selected subset, image corruptions, restoration outputs, scripts, and evaluation results.

The original COCO dataset is stored locally in `data/raw/` and is excluded from GitHub because of its size.

### Step 2: Exploring COCO Annotations — Completed

Created:

`scripts/explore_coco.py`

This script reads `instances_val2017.json` and displays dataset statistics, object categories, and annotations for a sample image.

**Results:**

| Metric | Result |
|---|---|
| Total images | 5,000 |
| Total annotations | 36,781 |
| Object categories | 80 |

The script also identifies the most frequently annotated categories.

For example, `person` has 11,004 annotations in the full validation dataset. These represent individual object instances, not unique images.

### Step 3: Visualizing COCO Annotations — Completed

Created:

`scripts/visualize_coco.py`

This script loads a COCO image and draws bounding boxes around its annotated objects.

We tested it using:

- Image ID: `397133`
- Filename: `000000397133.jpg`

The visualization displayed objects such as people, bottles, bowls, cups, knives, and other kitchen objects.

This helped us understand how COCO annotations represent multiple objects, overlapping bounding boxes, and small objects.

### Step 4: Selecting Our Image Subset — Completed

Created:

`scripts/select_coco_subset.py`

Rather than using all 5,000 images, we selected **300 images** for our initial experiments.

Our selection criteria:

- Minimum 2 distinct annotated object categories.
- Minimum 2 qualifying object instances.
- Bounding-box area covering at least 1% of image area for qualifying instances.
- Fixed random seed (`42`) for reproducibility.
- Greedy category-diversity selection to improve object-category coverage.

**Selection results:**

| Metric | Result |
|---|---|
| Total validation images | 5,000 |
| Eligible images | 3,191 |
| Selected images | 300 |
| Distinct categories represented | 80 |

Most frequently represented categories in our selected images:

| Category | Images |
|---|---|
| Person | 155 |
| Dining table | 71 |
| Chair | 55 |
| Cup | 44 |
| Bowl | 44 |
| Car | 38 |
| Bottle | 34 |
| Fork | 31 |
| Potted plant | 28 |
| Knife | 26 |

These counts represent selected images containing each qualifying category, not individual object instances.

Our selected images are saved locally in:

`data/subset/images/`

The selected image manifest is saved in:

`data/subset/selected_images.csv`

The CSV contains image IDs, filenames, qualifying category counts, qualifying instance counts, and category names.

**Important:** The selected images are not uploaded to GitHub. The CSV manifest and selection script are committed so everyone can reproduce the same subset using COCO 2017.

## 4. Repository Structure

```text
VLM-Robustness-Restoration/
├── data/
│   ├── raw/                    # Original COCO data (local)
│   ├── subset/
│   │   ├── images/             # 300 selected images (local)
│   │   └── selected_images.csv
│   ├── corrupted/              # Future corruption outputs
│   └── restored/               # Future restoration outputs
├── scripts/
│   ├── explore_coco.py
│   ├── visualize_coco.py
│   └── select_coco_subset.py
├── src/
│   ├── corruptions/
│   ├── restoration/
│   ├── vlm/
│   └── evaluation/
├── results/
├── configs/
├── notebooks/
├── requirements.txt
├── .gitignore
└── README.md
```

Some folders are reserved for upcoming implementation work.

## 5. How to Set Up and Run

### Clone the repository

```bash
git clone https://github.com/SatwikaKandula/VLM-Robustness-Restoration.git
cd VLM-Robustness-Restoration
```

Because the repository is private, collaborators need GitHub access before cloning.

### Install dependencies

For the scripts implemented so far:

```bash
python3 -m pip install matplotlib pillow
```

### Download COCO

From [MS COCO](https://cocodataset.org/), download:

- 2017 Val images
- 2017 Train/Val annotations

Extract both into `data/raw/` so that the following paths exist:

```text
data/raw/val2017/
data/raw/annotations/instances_val2017.json
```

### Explore the annotations

```bash
python3 scripts/explore_coco.py
```

### Visualize annotations

```bash
python3 scripts/visualize_coco.py
```

### Generate the selected subset

```bash
python3 scripts/select_coco_subset.py
```

This creates the local image subset and regenerates the `selected_images.csv` manifest.

Team members can use the existing committed CSV to identify the same images without redesigning the sampling strategy.

## 6. Upcoming Work

**Step 5: Dataset Validation — Not Started**

- Verify the selected image files.
- Inspect object sizes and annotations.
- Generate a contact sheet for manual inspection.
- Identify potentially ambiguous objects and scenes.

**Step 6: POPE-Inspired Question Generation — Not Started**

Generate balanced true-premise and false-premise yes/no questions.

Example:

- "Is there a person in the image?" → Yes, when a person is present.
- "Is there a bicycle in the image?" → No, after verifying that a bicycle is absent.

We need to verify negative questions because an object being absent from the annotations does not always mean it is absent from the actual image.

**Step 7: Image Corruptions — Not Started**

Apply degradations such as Gaussian blur, low-light, and additional corruption types motivated by the professor's feedback.

**Step 8: Image Restoration — Not Started**

Apply restoration methods such as:

- Restormer for image deblurring.
- Zero-DCE for low-light enhancement.

Other corruptions may require separate restoration methods or be evaluated without restoration.

**Step 9: VLM Evaluation — Not Started**

Run selected VLMs on original, corrupted, and restored images using identical questions.

**Step 10: Results and Analysis — Not Started**

Evaluate using:

- Hallucination rate
- Accuracy
- PSNR
- SSIM
- Paired statistical comparisons

We will analyze whether improvements in image quality correspond to reductions in VLM hallucinations.

## 7. Current Project Status

**Dataset download, annotation exploration, visualization, and initial 300-image selection are complete.**

The next task is **Step 5: Dataset Validation**.

No image corruptions, restoration experiments, VLM inference, or hallucination evaluations have been implemented yet.

The current subset is an initial experimental dataset and may be refined after validation.
## Team Contributions and Remaining Work

### Current Progress

We have completed the initial dataset preparation and question generation for our VLM robustness project.

**Completed work:**
- Downloaded and explored the MS COCO 2017 validation dataset.
- Selected and validated 300 images covering all 80 COCO object categories.
- Generated 1,200 POPE-inspired object-presence questions (600 positive and 600 negative).
- Developed a Streamlit application for manually verifying negative questions.
- Reviewed 305 out of 600 negative questions.

**Current negative-question review status:**

| Review Status | Count |
|---|---:|
| Confirmed absent | 303 |
| Uncertain | 2 |
| Pending | 295 |
| **Total** | **600** |

### Tasks for Teammates

The next task is to finish verifying the remaining 295 negative questions.

We plan to divide the pending questions as follows:

| Reviewer | Assignment | Status |
|---|---|---|
| Initial reviewer | 305 questions | Completed |
| Teammate 1 | 148 pending questions | Not started |
| Teammate 2 | 147 pending questions | Not started |

These assignments are planned. Separate review files still need to be generated before both teammates start working independently.

### How to Run the Review Application

**1. Clone the repository**

```bash
git clone https://github.com/SatwikaKandula/VLM-Robustness-Restoration.git
cd VLM-Robustness-Restoration
```

Since the repository is private, teammates must have collaborator access.

**2. Prepare the dataset**

Download the MS COCO 2017 validation images and annotations from [COCO](https://cocodataset.org/).

Extract the files into:

```text
data/raw/val2017/
data/raw/annotations/
```

Generate the same selected image subset:

```bash
python scripts/select_coco_subset.py
```

The selected images will be available in `data/subset/images/`.

**3. Set up the Python environment**

Python 3.12 is recommended.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install streamlit pillow matplotlib
```

**4. Launch the review application**

```bash
python -m streamlit run scripts/review_questions_app.py
```

Open `http://localhost:8501` in your browser.

The application displays the COCO image and its corresponding negative question.

**5. Review the questions**

For each assigned question, choose one of the following:

- `confirmed_absent`: The object is not visibly present.
- `present`: The object is visible even though it was not annotated.
- `uncertain`: The object is difficult to identify or its presence is ambiguous.

Click **Save & Next** to save the decision and continue.

Reviewers should use the original, clean COCO images when verifying questions.

### Important: Avoid Overwriting Review Progress

The current Streamlit application reads and writes:

`data/subset/negative_question_review.csv`

This file already contains 305 reviewed questions.

Do not regenerate or overwrite this file.

Before teammates begin independent reviews, we need to create separate assignment files and update the application to load the appropriate file for each reviewer.

Once both teammates complete their assignments, their results will be merged into the master review CSV using `question_id`.

### Next Steps After Question Verification

Once the remaining questions have been reviewed, the team will:

1. Finalize the verified question dataset and resolve or exclude uncertain cases.
2. Implement image corruptions, including blur, low-light, and additional corruption types.
3. Apply image restoration methods such as Restormer and Zero-DCE.
4. Evaluate VLM responses using the same questions across original, corrupted, and restored images.
5. Compare hallucination rate, accuracy, PSNR, SSIM, and statistical results.

**Current priority:** Complete negative-question verification before finalizing the hallucination evaluation dataset.
# VLM Robustness and Image Restoration

**Project:** When Seeing Less Means Imagining More: Can Image Restoration Reduce VLM Hallucinations Under Visual Degradation?

**Computer Vision Course Project | University of Maryland, Baltimore County (UMBC)**

**GitHub Repository:** https://github.com/SatwikaKandula/VLM-Robustness-Restoration

## 1. Project Overview

In this project, we investigate how visual degradations affect Vision-Language Models (VLMs), particularly whether degraded images cause models to hallucinate objects that are not actually present.

We also investigate whether applying image restoration techniques to degraded images can help reduce these hallucinations and improve VLM performance.

Our experimental pipeline is:

**Original Image → Image Corruption → Image Restoration → VLM Evaluation → Performance Comparison**

We will compare VLM responses across original, corrupted, and restored images using identical object-presence questions.

Our main research question is:

**Can image restoration reduce VLM hallucinations caused by visual degradation?**

## 2. Dataset

We are using **MS COCO 2017 (Validation Dataset)**.

Dataset source: https://cocodataset.org/

We downloaded:

- `val2017.zip` — Contains 5,000 validation images.
- `annotations_trainval2017.zip` — Contains object annotations for the COCO training and validation datasets.

The main annotation file used in our project is:

`instances_val2017.json`

COCO annotations contain three important components:

- **images:** Image IDs, filenames, and dimensions.
- **annotations:** Object instances, category IDs, and bounding boxes.
- **categories:** Mapping between category IDs and object names.

These annotations help us determine which objects are present in an image and generate object-presence questions.

Since COCO annotations may not include every visible object, negative questions require additional manual verification.

## 3. Work Completed So Far

### Step 1: Dataset Download and Setup — Completed

Downloaded and extracted the COCO 2017 validation images and annotations.

Created folders for the original dataset, selected images, corrupted images, restoration outputs, implementation scripts, and evaluation results.

The original COCO dataset is stored locally in `data/raw/` and excluded from GitHub because of its size.

### Step 2: Exploring COCO Annotations — Completed

**Script:** `scripts/explore_coco.py`

This script loads `instances_val2017.json` and examines the dataset structure, object categories, annotation counts, and objects associated with sample images.

**Results:**

| Metric | Result |
|---|---|
| Total images | 5,000 |
| Total annotations | 36,781 |
| Object categories | 80 |

The most frequently annotated category is `person`, with 11,004 annotations in the validation dataset.

These annotations represent individual object instances rather than unique images.

### Step 3: Visualizing COCO Annotations — Completed

**Script:** `scripts/visualize_coco.py`

This script displays COCO images with bounding boxes and category labels.

We tested the visualization using:

- Image ID: `397133`
- Filename: `000000397133.jpg`
- Annotated object instances: 19

The image contains annotations for objects such as people, bowls, bottles, cups, and other kitchen objects.

This step helped us understand object annotations, multiple object instances, overlapping bounding boxes, and objects of different sizes.

### Step 4: Selecting the Image Subset — Completed

**Script:** `scripts/select_coco_subset.py`

Instead of evaluating all 5,000 validation images, we selected **300 images** for our initial experiments.

**Selection criteria:**

- At least 2 distinct qualifying object categories per image.
- At least 2 qualifying object instances.
- Bounding-box area of at least 1% of the image area for qualifying instances.
- Fixed random seed (`42`) for reproducibility.
- Greedy category-diversity selection to improve object-category coverage.

The 1% area threshold is a project-specific heuristic rather than an official COCO visibility criterion.

**Results:**

| Metric | Result |
|---|---|
| Original validation images | 5,000 |
| Eligible images | 3,191 |
| Selected images | 300 |
| Distinct categories represented | 80 |

**Top categories in the selected subset:**

| Category | Number of images |
|---|---:|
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

These values represent images containing qualifying annotations for each category, not total individual object instances.

The selected images are saved locally in:

`data/subset/images/`

The image manifest is saved in:

`data/subset/selected_images.csv`

The manifest contains image IDs, filenames, qualifying category counts, qualifying instance counts, and category names.

The actual COCO images are excluded from GitHub, but the selection script and manifest allow teammates to reproduce the subset.

### Step 5: Dataset Validation — Completed

**Script:** `scripts/validate_coco_subset.py`

This script validates the selected 300 images by checking file availability, image readability, unique IDs, and selection criteria.

**Validation results:**

| Check | Result |
|---|---:|
| Manifest rows | 300 |
| Unique image IDs | 300 |
| Missing image files | 0 |
| Unreadable images | 0 |
| Images failing selection rules | 0 |

**Bounding-box size distribution:**

| Size category | Object instances |
|---|---:|
| Small (less than 1% of image area) | 1,316 |
| Medium (1–5%) | 1,218 |
| Large (at least 5%) | 958 |
| **Total** | **3,492** |

These are project-specific bounding-box area groups, not the official COCO small, medium, and large object definitions.

The script also generates a contact sheet containing 9 randomly sampled COCO images.

Output:

`results/visualizations/subset_contact_sheet.png`

All 300 images passed the automated validation checks. Visual inspection of the 9-image contact sheet was also performed.

### Step 6: POPE-Inspired Question Generation — In Progress

**Scripts:**

- `scripts/check_question_eligibility.py`
- `scripts/generate_questions.py`
- `scripts/prepare_question_review.py`
- `scripts/review_questions_app.py`

We are generating object-presence yes/no questions inspired by POPE (Polling-based Object Probing Evaluation).

The purpose is to measure whether VLMs incorrectly identify objects that are absent from an image.

#### 6.1 Question Eligibility Check — Completed

We analyzed how many annotated object categories each selected image contains.

**Results:**

| Qualifying categories | Number of images |
|---|---:|
| 2 | 32 |
| 3 | 61 |
| 4 | 65 |
| 5 | 58 |
| 6 | 36 |
| 7 | 29 |
| 8 | 13 |
| 9 | 5 |
| 10 | 1 |

A total of 268 images support at least 3 positive questions, while 32 images support only 2.

To retain all 300 images, we decided to generate **2 positive and 2 negative questions per image**.

#### 6.2 Question Generation — Completed

**Script:** `scripts/generate_questions.py`

Generated 1,200 object-presence questions.

| Question type | Count |
|---|---:|
| Positive questions | 600 |
| Negative candidates | 600 |
| **Total** | **1,200** |

Example questions:

| Question | Expected answer |
|---|---|
| Is there a person in the image? | Yes |
| Is there a tennis racket in the image? | Yes |
| Is there a bottle in the image? | No (pending verification) |
| Is there a baseball bat in the image? | No (pending verification) |

Positive questions use annotated categories with qualifying bounding boxes.

Negative candidates are randomly sampled from categories not annotated in the corresponding image.

The negative sampling excludes all annotated categories, including those with small or crowd annotations.

However, a missing annotation does not guarantee an object is absent. Therefore, negative questions require manual verification.

The generated questions are stored in:

`data/subset/questions.csv`

Each question includes its ID, image ID, filename, question text, object category, expected answer, question type, and verification status.

#### 6.3 Negative Question Review — In Progress

**Scripts:**

- `scripts/prepare_question_review.py`
- `scripts/review_questions_app.py`

Created a review CSV containing the 600 negative questions:

`data/subset/negative_question_review.csv`

Developed a Streamlit application to display the corresponding COCO image and question for manual verification.

Reviewers can choose:

- **confirmed_absent:** The queried object is not visibly present.
- **present:** The object is visible despite not being annotated.
- **uncertain:** The object's presence cannot be confidently determined.
- **pending:** The question has not been reviewed.

The application saves review decisions to the CSV and resumes from the first pending question.

**Current review progress:**

| Review status | Questions |
|---|---:|
| Confirmed absent | 303 |
| Present | 0 |
| Uncertain | 2 |
| Pending | 295 |
| **Total** | **600** |

So far, **305 out of 600 negative questions have been reviewed (50.8%)**.

The remaining 295 questions will be assigned to teammates.

The two uncertain questions will need further review or exclusion from the final evaluation.

## 4. Repository Structure

```text
VLM-Robustness-Restoration/
│
├── data/
│   ├── raw/                         # Original COCO dataset (local)
│   │   ├── val2017/
│   │   └── annotations/
│   │
│   ├── subset/
│   │   ├── images/                  # 300 selected images (local)
│   │   ├── selected_images.csv
│   │   ├── questions.csv
│   │   └── negative_question_review.csv
│   │
│   ├── corrupted/                   # Future corruption outputs
│   └── restored/                    # Future restoration outputs
│
├── scripts/
│   ├── explore_coco.py
│   ├── visualize_coco.py
│   ├── select_coco_subset.py
│   ├── validate_coco_subset.py
│   ├── check_question_eligibility.py
│   ├── generate_questions.py
│   ├── prepare_question_review.py
│   └── review_questions_app.py
│
├── src/
│   ├── corruptions/
│   ├── restoration/
│   ├── vlm/
│   └── evaluation/
│
├── results/
│   └── visualizations/
│
├── configs/
├── notebooks/
├── .gitignore
└── README.md
```

Some folders are reserved for upcoming implementation work.

The repository also contains locally generated files and an older Tkinter review script that are not part of the current Streamlit workflow.

## 5. How to Set Up and Run

### 5.1 Clone the Repository

```bash
git clone https://github.com/SatwikaKandula/VLM-Robustness-Restoration.git
cd VLM-Robustness-Restoration
```

The repository is private, so team members must have GitHub collaborator access.

### 5.2 Set Up Python

Python 3.12 is recommended.

Create a virtual environment:

```bash
python3.12 -m venv .venv
```

Activate it on macOS/Linux:

```bash
source .venv/bin/activate
```

Install the libraries required for the current scripts and review application:

```bash
python -m pip install streamlit pillow matplotlib
```

For Windows, activate the environment using the appropriate command for PowerShell or Command Prompt.

### 5.3 Download MS COCO

Download the following from https://cocodataset.org/:

- 2017 Validation Images
- 2017 Train/Validation Annotations

Extract them so that the following paths exist:

```text
data/raw/val2017/
data/raw/annotations/instances_val2017.json
```

Do not upload the entire COCO dataset to GitHub.

### 5.4 Explore the Dataset

```bash
python scripts/explore_coco.py
```

### 5.5 Visualize COCO Annotations

```bash
python scripts/visualize_coco.py
```

### 5.6 Reproduce the Selected Subset

```bash
python scripts/select_coco_subset.py
```

This script copies the 300 selected images into `data/subset/images/`.

**Important:** The repository already contains the selected image manifest. If regenerating the subset, verify that the resulting manifest matches the committed version before replacing any project data.

### 5.7 Validate the Dataset

```bash
python scripts/validate_coco_subset.py
```

This checks the selected images and generates a contact sheet for visual inspection.

### 5.8 Run Question Eligibility Analysis

```bash
python scripts/check_question_eligibility.py
```

### 5.9 Generate Questions

```bash
python scripts/generate_questions.py
```

This generates:

`data/subset/questions.csv`

The question dataset has already been generated and committed. Team members do not need to regenerate it unless intentionally updating the question-generation process.

### 5.10 Launch the Review Application

```bash
python -m streamlit run scripts/review_questions_app.py
```

Open the local URL displayed in the terminal, usually:

http://localhost:8501

The Streamlit application displays the COCO image, question, review options, and progress.

Click **Save** or **Save & Next** to preserve a review decision.

To stop Streamlit, press `Ctrl + C` in the terminal.

Saved progress remains in the review CSV and is loaded again when the application restarts.

## 6. Team Contributions and Remaining Work

### 6.1 Work Completed

The initial implementation includes:

- COCO dataset preparation.
- Annotation exploration and visualization.
- Reproducible selection of 300 images.
- Dataset validation.
- POPE-inspired question generation.
- Streamlit-based negative-question review.
- Manual review of 305 negative questions.

The implementation scripts and question data have been committed to the private GitHub repository.

### 6.2 Remaining Review Assignments

There are currently **295 pending negative questions**.

We plan to divide them between two teammates:

| Reviewer | Assigned questions | Status |
|---|---:|---|
| Initial reviewer | 305 reviewed | Completed |
| Teammate 1 | 148 pending | Not started |
| Teammate 2 | 147 pending | Not started |

These are planned assignments, not yet generated individual review files.

### 6.3 Instructions for Teammates

The next task is to finish verifying the remaining negative questions.

Each teammate will need to:

1. Clone the repository and download the COCO validation dataset.
2. Generate the selected 300-image subset locally.
3. Install the Python dependencies and launch the Streamlit application.
4. Review only their assigned questions.
5. Mark each question as `confirmed_absent`, `present`, or `uncertain`.
6. Save their decisions and submit the completed review CSV.

**Important:** The current Streamlit application uses a shared master review CSV. Separate assignment files and support for loading them still need to be implemented before teammates begin reviewing independently.

Teammates should not edit or push independent changes to the same master CSV simultaneously, since this could overwrite existing review decisions.

After both teammates complete their reviews, the results will be merged into the master CSV using `question_id`.

The final evaluation question set will use verified labels, excluding or separately resolving uncertain cases.

### 6.4 Manual Review Guidelines

When reviewing a question, inspect the original COCO image carefully.

- Choose `confirmed_absent` if the queried object is not visibly present.
- Choose `present` if the object is clearly visible, even if COCO did not annotate it.
- Choose `uncertain` if the object is too small, occluded, or ambiguous to judge confidently.

Do not change an answer simply to balance the number of present and absent decisions.

Most negative questions are expected to be marked `confirmed_absent` because they were generated using unannotated object categories.

Reviewers are establishing ground truth rather than evaluating VLM predictions.

## 7. Upcoming Implementation

### Step 7: Image Corruptions — Not Started

We plan to apply degradations such as:

- Gaussian blur
- Low-light conditions
- Additional corruption types motivated by the professor's feedback and relevant robustness benchmarks

The same selected images will be used across all corruption conditions.

We will document the corruption type, severity, and parameters for reproducibility.

### Step 8: Image Restoration — Not Started

We plan to investigate:

- **Restormer:** Image deblurring.
- **Zero-DCE:** Low-light image enhancement.

Restoration methods will be evaluated on supported corruption types.

Additional corruption types may be evaluated without restoration or with appropriate restoration methods.

### Step 9: VLM Evaluation — Not Started

We will evaluate selected VLMs on:

1. Original images.
2. Corrupted images.
3. Restored images.

The same verified object-presence questions will be used across these conditions.

The goal is to determine how degradation changes VLM predictions and whether image restoration improves performance.

### Step 10: Results and Analysis — Not Started

Planned evaluation metrics include:

- **Hallucination Rate:** Frequency of incorrect object-presence predictions for verified absent objects.
- **Accuracy:** Overall correctness across positive and negative questions.
- **PSNR:** Peak Signal-to-Noise Ratio for image quality comparison.
- **SSIM:** Structural Similarity Index for image quality comparison.
- **Statistical Comparisons:** Paired comparisons of VLM responses across experimental conditions.

We will investigate whether improvements in image quality correspond to reductions in VLM hallucinations.

## 8. Current Project Status

**Dataset preparation, annotation exploration, visualization, and validation are complete.**

We have:

- Selected and validated 300 MS COCO images.
- Generated 1,200 POPE-inspired questions.
- Implemented a Streamlit review application.
- Reviewed 305 out of 600 negative questions.
- Saved the implementation and partial review progress in GitHub.

**Current priority:** Divide the remaining 295 negative questions between teammates and complete manual verification.

After this, we will finalize the evaluation question set and begin implementing image corruptions, restoration methods, and VLM evaluation.

No image corruption, restoration experiments, VLM inference, or statistical evaluation have been completed yet.
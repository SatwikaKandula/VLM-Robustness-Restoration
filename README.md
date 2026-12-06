# VLM Robustness and Image Restoration

**Project:** When Seeing Less Means Imagining More: Can Image Restoration Reduce VLM Hallucinations Under Visual Degradation?

Computer Vision Course Project (CMSC 472) | University of Maryland, Baltimore County (UMBC)

**Team:** Sai Satwika Reddy Kandula, Louis Cannon, SriHarsha Rao Ramaraju, Yelam Himasreeja

---

## 1. Project Overview

Vision-Language Models (VLMs) have demonstrated strong visual understanding capabilities. However, real-world images frequently contain degradations such as noise, motion blur, low illumination and compression artifacts.

This project investigates how visual degradation affects VLM performance and whether image restoration can recover their visual understanding capabilities.

Our original hypothesis was that visual degradation increases object hallucinations. However, our experimental results indicate that recognition failures, rather than hallucinations, are the dominant source of performance degradation in our benchmark.

We further investigate whether traditional image-quality metrics such as PSNR and SSIM reliably reflect improvements in VLM performance.

### Research Questions

1. How does visual degradation affect VLM accuracy?
2. Does visual degradation increase hallucinations or recognition failures?
3. Can image restoration recover VLM performance?
4. Do improvements in PSNR and SSIM correspond to improvements in semantic understanding?
5. Can restoration introduce new recognition failures or hallucinations?

### Experimental Pipeline

Original Image → Image Corruption → Image Restoration → VLM Evaluation → Statistical Analysis → Performance Comparison

Every experimental condition is evaluated using the same verified POPE-style object-presence questions, allowing paired comparisons across clean, corrupted and restored images.

---

## 2. Dataset and Question Generation

We use a subset of 300 images from the MS COCO 2017 validation dataset.

For each image, four POPE-style yes/no object-presence questions were generated.

| Dataset Component | Count |
|---|---:|
| Selected COCO images | 300 |
| Original questions | 1,200 |
| Positive questions | 600 |
| Original negative questions | 600 |
| Verified negative questions | 584 |
| Excluded negative questions | 16 |
| Final evaluation questions | 1,184 |

Negative questions were manually reviewed to confirm that the queried objects were absent from the images. Unverified negative questions were excluded consistently across all experimental conditions.

---

## 3. Vision-Language Models

Two pretrained 7B vision-language models were evaluated without task-specific fine-tuning.

| Model | Hugging Face Model ID |
|---|---|
| LLaVA-OneVision 7B | llava-hf/llava-onevision-qwen2-7b-ov-hf |
| Qwen2.5-VL 7B | Qwen/Qwen2.5-VL-7B-Instruct |

Inference was performed on UMBC's chip GPU cluster using NVIDIA L40S GPUs and bfloat16 precision.

---

## 4. Image Corruptions and Restoration

### 4.1 Image Corruptions

Four corruption types were evaluated at severity levels 1, 3 and 5.

| Corruption | Severity Levels |
|---|---|
| Gaussian noise | 1, 3, 5 |
| Motion blur | 1, 3, 5 |
| Low light | 1, 3, 5 |
| JPEG compression | 1, 3, 5 |

A total of 3,600 corrupted images were generated.

### 4.2 Restoration Methods

Both classical image-processing techniques and deep-learning-based restoration methods were evaluated.

| Corruption | Restoration Method | Type |
|---|---|---|
| Gaussian noise | OpenCV Non-Local Means (NLM) | Classical |
| Motion blur | Sharpening | Classical |
| Motion blur | Restormer | Deep learning |
| Low light | Gamma correction | Classical |
| Low light | CLAHE | Classical |
| Low light | Zero-DCE | Deep learning |

A total of 5,400 restored images were evaluated across 18 restoration conditions.

JPEG compression was evaluated for robustness but did not have a corresponding restoration experiment.

---

## 5. Experimental Scale

| Component | Count |
|---|---:|
| VLMs | 2 |
| Clean conditions | 2 |
| Corrupted conditions | 24 |
| Restored conditions | 36 |
| Total experimental conditions | 62 |
| Verified questions per condition | 1,184 |
| Total evaluated predictions | 73,408 |
| Paired statistical comparisons | 60 |
| Image-quality measurements | 5,400 |
| Image-level quality-performance comparisons | 10,800 |

---

## 6. Evaluation Metrics

We distinguish object hallucinations from failures to recognize existing objects.

| Ground Truth | Model Prediction | Classification |
|---|---|---|
| Yes | Yes | True Positive |
| No | No | True Negative |
| No | Yes | False Positive — Object Hallucination |
| Yes | No | False Negative — Recognition Failure |

### VLM Metrics

- Accuracy
- Precision
- Recall
- F1 score
- Yes-ratio
- Object hallucination rate
- Recognition failure rate
- Unknown response rate

Object hallucination rate is calculated as the number of false positive predictions divided by the total number of verified negative questions.

Recognition failure rate is calculated as the number of explicit false negative predictions divided by the total number of positive questions.

Unparseable responses are tracked separately and counted as incorrect for overall accuracy.

### Image-Quality Metrics

- Peak Signal-to-Noise Ratio (PSNR)
- Structural Similarity Index Measure (SSIM)

Both corrupted and restored images are compared against the corresponding clean reference images.

### Statistical Analysis

- Exact McNemar's test for paired prediction comparisons.
- Holm correction across 60 McNemar comparisons.
- Image-level bootstrap confidence intervals using 10,000 resamples.
- Paired correct-to-incorrect and incorrect-to-correct transition analysis.
- Spearman rank correlation between image-quality changes and image-level VLM accuracy changes.

Image-level bootstrapping accounts for multiple questions associated with the same image. McNemar tests are reported with the limitation that question pairs within an image may not be independent.

---

## 7. Experimental Results

### 7.1 Clean Baselines

| Model | Accuracy | Recognition Failure | Hallucination Rate |
|---|---:|---:|---:|
| LLaVA-OneVision 7B | 94.34% | 10.17% | 1.03% |
| Qwen2.5-VL 7B | 90.71% | 17.83% | 0.51% |

Both models exhibit low object hallucination rates on clean images. Qwen produces fewer false-positive responses but misses more existing objects.

### 7.2 Robustness Under Severe Visual Degradation

Accuracy at severity level 5:

| Condition | LLaVA | Qwen |
|---|---:|---:|
| Clean | 94.34% | 90.71% |
| Gaussian noise | 82.43% | 73.73% |
| Motion blur | 83.95% | 78.46% |
| Low light | 91.22% | 87.33% |
| JPEG compression | 89.02% | 83.95% |

Gaussian noise and motion blur produce the largest observed accuracy reductions among the tested corruption settings. LLaVA maintains higher absolute accuracy than Qwen across the evaluated corrupted conditions.

![VLM Robustness](results/final/figures/01_corruption_accuracy.png)

### 7.3 Hallucination Versus Recognition Failure

Contrary to our original hypothesis, visual degradation primarily increases failures to recognize existing objects.

Under severe Gaussian noise:

| Model | Clean Recognition Failure | Corrupted Recognition Failure | Clean Hallucination | Corrupted Hallucination |
|---|---:|---:|---:|---:|
| LLaVA | 10.17% | 33.50% | 1.03% | 1.20% |
| Qwen | 17.83% | 50.83% | 0.51% | 1.03% |

The models generally become more conservative under visual degradation rather than consistently producing more hallucinations.

These findings emphasize the importance of distinguishing false positives from false negatives when evaluating VLM robustness.

![Hallucination vs Recognition Failure](results/final/figures/02_hallucination_vs_recognition.png)

### 7.4 Restoration Performance

Accuracy changes after restoration at severity level 5, relative to the corresponding corrupted condition:

| Restoration Method | LLaVA | Qwen |
|---|---:|---:|
| NLM | +0.25 pp | +1.10 pp |
| Gamma correction | +1.60 pp | +2.53 pp |
| CLAHE | +0.34 pp | -0.51 pp |
| Zero-DCE | +1.60 pp | +1.69 pp |
| Restormer | +7.69 pp | +8.36 pp |
| Sharpening | +0.17 pp | 0.00 pp |

pp = percentage points.

Restoration does not consistently improve VLM performance. Its effectiveness depends on the corruption type, severity, restoration method and VLM.

![Restoration Improvement](results/final/figures/03_restoration_improvement_heatmap.png)

### 7.5 Statistical Reliability

The same questions were compared before and after restoration, allowing analysis of recovered predictions and newly introduced errors.

For Qwen under severe motion blur, Restormer produced:

| Metric | Result |
|---|---:|
| Incorrect-to-correct predictions | 122 |
| Correct-to-incorrect predictions | 23 |
| Net corrected predictions | 99 |
| Accuracy improvement | +8.36 pp |
| Image-level bootstrap 95% CI | [+6.42, +10.28] pp |
| Holm-adjusted McNemar p-value | 9.54 × 10^-16 |

The bootstrap confidence interval excludes zero, supporting a positive accuracy improvement across images.

Bootstrap confidence intervals are reported individually and are not adjusted for multiple comparisons.

![Confidence Intervals](results/final/figures/04_restoration_confidence_intervals.png)

### 7.6 Restormer Under Motion Blur

Restormer produces the largest observed accuracy improvements among the evaluated restoration-condition combinations.

| Model | Severe Motion Blur | Restormer Restored | Improvement |
|---|---:|---:|---:|
| LLaVA | 83.95% | 91.64% | +7.69 pp |
| Qwen | 78.46% | 86.82% | +8.36 pp |

The improvements are larger at higher motion-blur severity levels.

![Restormer Recovery](results/final/figures/05_restormer_recovery.png)

---

## 8. Image Quality Versus VLM Performance

### 8.1 PSNR and SSIM Results

Changes in mean image quality at severity level 5:

| Method | PSNR Change (dB) | SSIM Change |
|---|---:|---:|
| NLM | +3.5538 | +0.1808 |
| Gamma correction | +3.5389 | +0.2338 |
| CLAHE | +1.8793 | +0.1411 |
| Zero-DCE | +6.0247 | +0.2798 |
| Restormer | -0.7292 | -0.0621 |
| Sharpening | -0.0099 | +0.0021 |

Restormer improves VLM accuracy despite reducing traditional pixel-fidelity metrics.

This demonstrates that higher PSNR and SSIM do not necessarily guarantee better downstream object recognition.

### 8.2 Spearman Correlation Analysis

| Model | PSNR vs Accuracy Change | SSIM vs Accuracy Change |
|---|---:|---:|
| LLaVA | -0.0603 | -0.0616 |
| Qwen | -0.0372 | -0.0447 |

The correlation coefficients are close to zero, indicating very weak monotonic associations between image-quality improvements and VLM accuracy improvements in the evaluated dataset.

These pooled correlations are descriptive because the same images appear in multiple experimental conditions. Nominal pooled p-values should not be interpreted as independent-sample significance.

![Image Quality vs Semantic Performance](results/final/figures/07_quality_vs_semantic_performance.png)

### 8.3 Interpretation

Traditional image-quality metrics measure similarity to the original reference image. VLM performance depends on the visual information that the model can use to answer questions.

A restoration method may recover useful object-related information without improving overall pixel fidelity. This is a possible explanation for Restormer's performance, although internal feature-level analysis would be needed to verify the mechanism.

---

## 9. Failure and Recovery Analysis

We analyzed prediction transitions across clean, corrupted and restored images.

| Failure or Recovery Pattern | Occurrences |
|---|---:|
| Persistent recognition failure | 1,420 |
| Recognition recovered | 763 |
| Restoration-induced recognition failure | 374 |
| Persistent hallucination | 37 |
| Restoration-induced hallucination | 30 |
| Hallucination corrected | 29 |

These counts represent question-condition occurrences across both models, restoration methods and severities. They are restricted to selected Yes/No transition patterns where the clean prediction was correct.

They do not represent unique images or independent observations.

The results demonstrate that restoration can recover previously incorrect predictions but can also introduce new errors.

![Failure Recovery Patterns](results/final/figures/06_failure_recovery_patterns.png)

Candidate qualitative examples are stored in the failure-case CSVs for further visual verification.

---

## 10. Repository Structure

- `data/subset/`: Selected image metadata, generated questions and negative-question review.
- `data/corrupted/`: Generated corrupted images (excluded from Git).
- `data/restored/`: Restored images (excluded from Git).
- `scripts/`: Dataset preparation, corruption, restoration, model inference and evaluation scripts.
- `outputs/`: Original model predictions.
- `final_experiment_outputs/`: Additional completed prediction CSVs.
- `results/final/`: Final evaluation metrics, statistical results and image-quality analysis.
- `results/final/figures/`: Final quantitative visualizations.

### Prediction CSV Format

question_id, image_id, model, condition, corruption, severity, restoration_method, raw_answer, parsed_answer

The condition field is clean, corrupted or restored. Non-applicable corruption, severity and restoration fields are left empty.

---

## 11. Setup and Reproduction

Clone the private repository using an authorized GitHub account:

```bash
git clone https://github.com/SatwikaKandula/VLM-Robustness-Restoration.git
cd VLM-Robustness-Restoration
```

Create a Python environment:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install numpy pandas scipy matplotlib pillow opencv-python scikit-image streamlit
```

For model inference, install the additional dependencies:

```bash
python -m pip install torch torchvision transformers accelerate einops
```

Deep-learning restoration methods require their corresponding source implementations, pretrained checkpoints and dependencies.

### 11.1 Dataset

Download the COCO 2017 validation images and train/validation annotations from:

https://cocodataset.org/#download

Extract the dataset under:

- data/raw/val2017/
- data/raw/annotations/instances_val2017.json

Use the existing selected image metadata and reviewed questions to reproduce the final benchmark. Do not replace the verified questions with newly generated questions when reproducing the reported results.

### 11.2 GPU Cluster

Full model inference was performed on UMBC's chip GPU cluster.

Use the appropriate university account and class directory. Store model weights, datasets and Python environments outside the limited home-directory storage.

Load the Python module:

```bash
module purge
module load Python/3.12.3-GCCcore-13.3.0
```

Install packages through an allocated compute session or Slurm job rather than performing heavy work on the login node.

LLaVA-OneVision 7B and Qwen2.5-VL 7B were evaluated using bfloat16 precision on CUDA. Float16 caused numerical overflow during earlier LLaVA experiments.

Existing Slurm scripts may require account-specific path changes before execution.

### 11.3 Reproduce Final Analysis

Using the existing prediction and image-quality CSV files, run:

```bash
python scripts/evaluate_final.py
python scripts/paired_analysis.py
python scripts/extract_failure_cases.py
python scripts/analyze_quality_correlation.py
python scripts/generate_final_figures.py
```

The analysis scripts validate complete experimental conditions, exclude unverified questions and generate the final numerical results and quantitative graphs.

No GPU is required to reproduce the analysis from the saved CSV files.

---

## 12. Final Output Files

| File | Description |
|---|---|
| final_metrics.csv | Descriptive metrics for all 62 experimental conditions |
| paired_statistical_tests.csv | 60 paired statistical comparisons |
| final_image_quality.csv | 5,400 PSNR/SSIM measurements |
| image_quality_vlm_comparison.csv | 10,800 matched image-level comparisons |
| quality_correlations.csv | Spearman correlation results |
| quality_semantic_summary.csv | Restoration-level quality and accuracy summaries |
| quality_semantic_contradictions.csv | Conditions with lower fidelity but improved VLM accuracy |
| all_failure_cases.csv | Extracted failure and recovery transitions |
| selected_failure_cases.csv | Candidate qualitative examples |

All files are available under `results/final/`.

---

## 13. Project Status and Contributions

| Stage | Status | Owner |
|---|---|---|
| Dataset exploration and subset preparation | Completed | Team |
| Question generation and manual validation | Completed | Team |
| LLaVA clean and corrupted inference | Completed | Sai Satwika |
| Qwen clean and corrupted inference | Completed | SriHarsha |
| Image corruption generation | Completed | Louis |
| Motion-blur and low-light restoration | Completed | Himasreeja |
| NLM denoising | Completed | SriHarsha |
| Restored-image inference and experimental integration | Completed | Sai Satwika, SriHarsha |
| Final evaluation and statistical analysis | Completed | Team |
| PSNR/SSIM evaluation and correlation analysis | Completed | Team |
| Quantitative visualizations | Completed | Team |
| Qualitative example extraction | Completed | Team |
| Final qualitative visual verification | Partial | Team |

---

## 14. Limitations

- The dataset contains only 300 images from MS COCO.
- Only two pretrained 7B VLMs were evaluated.
- The benchmark uses binary object-presence questions rather than open-ended visual reasoning.
- Negative questions follow a random POPE-style setting. Popular and adversarial negative settings were not evaluated.
- Corruption severity settings are synthetic and may not fully represent real-world degradations.
- Restoration methods address different corruption types, so cross-method comparisons are not controlled head-to-head evaluations.
- McNemar's test assumes independent question pairs. Image-level bootstrap intervals are included to account for within-image dependence.
- Pooled Spearman correlations are descriptive because images are repeated across restoration conditions.
- Qwen's NLM predictions and LLaVA's NLM predictions use the same documented restoration script and strength of 25 on the shared corrupted dataset. However, the restored images were generated separately, and byte-for-byte equivalence could not be verified because of cluster directory permissions.
- Some qualitative examples require additional annotation verification.
- JPEG restoration was not investigated.

---

## 15. Conclusion

This project systematically evaluates the robustness of two vision-language models under visual degradation and investigates the effectiveness of image restoration.

Our results show that visual degradation primarily increases recognition failures rather than object hallucinations in the evaluated benchmark. Restoration can recover model performance, particularly under severe motion blur, but it does not consistently improve every experimental condition.

Restormer provides the largest observed accuracy improvements, increasing accuracy by 7.69 percentage points for LLaVA and 8.36 percentage points for Qwen under severe motion blur.

Importantly, these improvements occur despite reductions in PSNR and SSIM. The weak observed correlations between traditional image-quality metrics and VLM accuracy improvements suggest that pixel fidelity alone is insufficient for evaluating restoration methods intended for downstream visual understanding.

Future work should investigate task-aware restoration, stronger hallucination benchmarks, additional VLM architectures and real-world visual degradations.

---

## References

1. C. Li et al. *R-Bench: Are Your Large Multimodal Models Robust to Real-World Corruptions?* arXiv:2410.05474, 2024.
2. Y. Li et al. *Evaluating Object Hallucination in Large Vision-Language Models.* EMNLP, 2023.
3. D. Hendrycks and T. Dietterich. *Benchmarking Neural Network Robustness to Common Corruptions and Perturbations.* ICLR, 2019.
4. S. W. Zamir et al. *Restormer: Efficient Transformer for High-Resolution Image Restoration.* CVPR, 2022.
5. C. Guo et al. *Zero-Reference Deep Curve Estimation for Low-Light Image Enhancement.* CVPR, 2020.
6. T.-Y. Lin et al. *Microsoft COCO: Common Objects in Context.* ECCV, 2014.
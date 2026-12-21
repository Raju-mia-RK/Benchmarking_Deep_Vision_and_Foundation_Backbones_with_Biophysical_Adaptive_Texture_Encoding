# Benchmarking Deep Vision and Foundation Backbones with Biophysical Adaptive Texture Encoding for Brain Tumor Classification

<p align="center">
  <strong>A Dual-Stream Biophysical Adaptive Framework for Four-Class Brain MRI Classification</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Task-Brain%20Tumor%20Classification-blue" alt="Task">
  <img src="https://img.shields.io/badge/Framework-PyTorch-orange" alt="Framework">
  <img src="https://img.shields.io/badge/Best%20Test%20Accuracy-99.54%25-success" alt="Test accuracy">
  <img src="https://img.shields.io/badge/Classes-4-informational" alt="Classes">
</p>

## Overview

This research presents a controlled benchmark of ten pretrained deep vision and foundation backbones for four-class brain tumor classification from magnetic resonance imaging (MRI). It also proposes a **Dual-Stream Biophysical Adaptive Framework (DSF)** that combines global semantic representations from a pretrained backbone with localized directional texture and boundary representations learned by a **Biophysical Adaptive Directional Texture (BADT)** block.

The framework is evaluated on a balanced dataset of 7,200 MRI images across four classes: **Glioma, Meningioma, Pituitary, and No Tumor**. The DenseNet121-based DSF configuration achieves **99.54% test accuracy and 99.54% test F1-score** under the reported experimental protocol.

> **Research scope:** These results are specific to the evaluated dataset, split, and experimental setup. They do not establish clinical readiness or generalization to unseen hospitals, scanners, or patient populations.

## Key Contributions

- Benchmarked ten pretrained deep vision and foundation backbones under a unified experimental protocol.
- Proposed a dual-stream architecture integrating global semantic features and local directional texture/boundary representations.
- Designed the BADT block using directional convolutions at 0°, 45°, 90°, and 135°, together with Sobel- and Laplacian-based operators.
- Used gated fusion to adaptively combine the semantic and BADT feature streams.
- Conducted stream ablations to examine the contribution of each stream.
- Evaluated the framework with accuracy, precision, recall, and F1-score.

## Proposed Method

The proposed DSF consists of the following stages:

1. **MRI preprocessing:** Resize images to 224 × 224 and apply Contrast Limited Adaptive Histogram Equalization (CLAHE).
2. **ROI generation:** Apply Otsu thresholding to generate a binary mask and extract the region of interest (ROI) for the BADT stream.
3. **Global semantic stream:** Process the preprocessed three-channel MRI using a pretrained backbone.
4. **BADT stream:** Process the one-channel ROI using directional convolutions and gradient/boundary operators.
5. **Feature projection:** Project the semantic and BADT representations into a common 512-dimensional feature space.
6. **Gated fusion:** Learn sample-specific weights to combine the two feature streams.
7. **Classification:** Use a compact classification head to predict one of the four classes.

### Architecture

The workflow below summarizes the method. It is a conceptual representation of the architecture described in the paper.

```text
                         Input Brain MRI
                                |
                     Resize to 224 × 224
                                |
                              CLAHE
                                |
                  +-------------+-------------+
                  |                           |
          Global semantic stream        ROI generation
          (pretrained backbone)         (Otsu thresholding)
                  |                           |
          Deep semantic features       One-channel tumor ROI
                  |                           |
          Feature projection                 BADT block
          to 512 dimensions                   |
                  |                 +---------+----------+
                  |                 |                    |
                  |          Directional convolutions  Sobel &
                  |          (0°, 45°, 90°, 135°)     Laplacian
                  |                 |                    |
                  |                 +---------+----------+
                  |                           |
                  |                  BADT feature vector
                  |                           |
                  |                 Feature projection
                  |                 to 512 dimensions
                  |                           |
                  +-------------+-------------+
                                |
                         Gated fusion
                                |
                       Fused representation
                                |
                     Classification head
                                |
             +------------------+------------------+
             |                  |                  |
           Glioma           Meningioma         Pituitary
                                |
                             No Tumor
```

## Dataset

The study uses a balanced four-class brain MRI dataset containing 7,200 images.

| Class | Total | Training | Validation | Test |
|---|---:|---:|---:|---:|
| Glioma | 1,800 | 1,260 | 270 | 270 |
| Meningioma | 1,800 | 1,260 | 270 | 270 |
| Pituitary | 1,800 | 1,260 | 270 | 270 |
| No Tumor | 1,800 | 1,260 | 270 | 270 |
| **Total** | **7,200** | **5,040** | **1,080** | **1,080** |

- Training split: 70%
- Validation split: 15%
- Test split: 15%

**Dataset source cited in the paper:** [Brain Tumor MRI Dataset — Kaggle](https://www.kaggle.com/dsv/14832123)

The dataset does not provide reliable patient identifiers; therefore, patient-level independence across the splits could not be verified. This is an important limitation when interpreting the results.

## Backbone Benchmark

Ten pretrained backbones were evaluated:

1. ResNet-18
2. ResNet-50
3. ResNet-101
4. MobileNet-V3-Small
5. MobileNet-V3-Large
6. DenseNet121
7. VGG19
8. Xception
9. ConvNeXt-Tiny
10. RAD-DINO

### Standalone backbone test performance

| Backbone | Test Accuracy | Test F1-score |
|---|---:|---:|
| ResNet-18 | 99.07% | 99.07% |
| MobileNet-V3-Small | 98.43% | 98.43% |
| ResNet-101 | 98.98% | 98.98% |
| DenseNet121 | 98.80% | 98.80% |
| VGG19 | 97.22% | 97.22% |
| MobileNet-V3-Large | 98.15% | 98.15% |
| Xception | 98.70% | 98.70% |
| ResNet-50 | 99.26% | 99.26% |
| ConvNeXt-Tiny | 98.15% | 98.15% |
| RAD-DINO | 98.98% | 98.98% |

## Main Results: Dual-Stream Framework

The DSF was evaluated with four backbones.

| Configuration | Baseline Test Accuracy | DSF Test Accuracy | DSF Test F1-score |
|---|---:|---:|---:|
| DenseNet121 + DSF | 98.80% | **99.54%** | **99.54%** |
| VGG19 + DSF | 97.22% | 99.07% | 99.07% |
| ResNet-50 + DSF | 99.26% | 98.70% | 98.70% |
| ConvNeXt-Tiny + DSF | 98.15% | 98.61% | 98.61% |

The DSF improves three of the four evaluated backbones. The ResNet-50 result shows that the effect of adding the dual-stream framework is architecture-dependent.

## Ablation Study

The stream ablation study was conducted using the DenseNet121-based configuration.

| Configuration | Test Accuracy | Test F1-score |
|---|---:|---:|
| BADT Only | 87.59% | 87.51% |
| Deep Stream Only (DenseNet121) | 98.98% | 98.98% |
| **Proposed DSF (DenseNet121 + BADT)** | **99.54%** | **99.54%** |

The proposed DSF improves test accuracy by **0.56 percentage points** over the Deep Stream Only configuration. BADT alone also provides discriminative information, although it performs less effectively than the pretrained semantic stream on its own.

## Experimental Configuration

| Parameter | Setting |
|---|---|
| Input resolution | 224 × 224 |
| Framework | PyTorch |
| Optimizer | AdamW |
| Learning rate | 1 × 10⁻⁴ |
| Batch size | 16 |
| Epochs | 50 |
| Weight decay | 1 × 10⁻² |
| Loss function | Label-smoothed cross-entropy |
| Classification head | 512 → 256 → 4 |
| Dropout | 0.2 |
| CLAHE clip limit | 2.0 |
| CLAHE tile grid | 8 × 8 |
| Test-time augmentation | 3 variants |
| TTA variants | Original, horizontal flip, vertical flip |
| Reported GPU | NVIDIA Tesla T4 |
| Execution environment | Google Colab |

## Evaluation Metrics

The study reports:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion matrices
- Training and validation curves

## Repository Structure

A suggested organization for releasing the implementation is:

```text
brain-tumor-badt-dsf/
├── README.md
├── requirements.txt
├── configs/
│   └── default.yaml
├── data/
│   └── README.md
├── notebooks/
│   ├── 01_data_preprocessing.ipynb
│   ├── 02_backbone_benchmark.ipynb
│   ├── 03_badt_dual_stream.ipynb
│   └── 04_ablation_study.ipynb
├── src/
│   ├── preprocessing.py
│   ├── dataset.py
│   ├── backbones.py
│   ├── badt.py
│   ├── fusion.py
│   ├── model.py
│   ├── train.py
│   └── evaluate.py
├── results/
│   ├── benchmark/
│   ├── ablation/
│   └── figures/
└── LICENSE
```

This is a recommended structure, not a claim that all these files or implementations are already included in this repository.

## Reproducibility and Limitations

- The experiments use one balanced dataset and one train/validation/test split.
- Reliable patient identifiers were unavailable, so patient-level split independence could not be verified.
- The reported results come from a single evaluation run; repeated-run statistical significance analysis was not conducted.
- External and multi-institutional validation was not performed.
- Cross-dataset and cross-scanner generalization remain future research directions.
- Comparisons with previously published methods are contextual because datasets and evaluation protocols differ.

These limitations should be considered before interpreting the reported performance as evidence of clinical generalization.

## Citation

If you use or discuss this work, please cite the original paper. Add the final bibliographic information below once the publication details are confirmed.

```bibtex
@inproceedings{mia_brain_tumor_badt_dsf,
  title     = {Benchmarking Deep Vision and Foundation Backbones with Biophysical Adaptive Texture Encoding for Brain Tumor Classification},
  author    = {Add the complete author list},
  booktitle = {Add conference or journal name},
  year      = {Add publication year},
  note      = {Add DOI when available}
}
```

## Acknowledgement

This repository accompanies research on deep learning-based brain MRI classification, backbone benchmarking, and adaptive directional texture representation.

---

**Note:** This work is a research study and not a clinically validated diagnostic system. It is not intended to replace professional medical assessment.

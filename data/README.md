
# Dataset Documentation

## MVTec Anomaly Detection (MVTec AD)

This project uses the MVTec AD dataset for industrial visual
anomaly detection and defect localization.

- Official source: https://www.mvtec.com/research-teaching/datasets/mvtec-ad
- License: CC BY-NC-SA 4.0
- Initial category: Bottle

## Dataset Preparation

Download the dataset from the official source.

If the complete dataset archive is available, extract only the
Bottle category from the project root:

```bash
tar -xf /path/to/mvtec_anomaly_detection.tar.xz -C data/ bottle/
```

## Directory Structure

```text
data/
├── README.md
└── bottle/
    ├── train/
    │   └── good/
    ├── test/
    │   ├── good/
    │   ├── broken_large/
    │   ├── broken_small/
    │   └── contamination/
    └── ground_truth/
        ├── broken_large/
        ├── broken_small/
        └── contamination/
```

## Dataset Statistics

| Partition | Images |
|---|---:|
| Normal training | 209 |
| Normal testing | 20 |
| Defective testing | 63 |
| Ground-truth masks | 63 |

## Annotation Format

Image-level defect labels are represented by directory names.

Pixel-level defect annotations are provided as binary segmentation
masks in the ground_truth directory.

Each defective test image has a corresponding mask with the
following naming convention:

```text
test/broken_large/000.png
ground_truth/broken_large/000_mask.png
```

## Dataset Verification

Dataset structure, sample counts, image-mask correspondence,
readability of defective images and masks, and spatial dimensions
have been verified in:

`notebooks/00_environment_setup.ipynb`

## Experimental Protocol

The official test partition is reserved for final evaluation.

Training and validation partitions will be established using the
official training data. Model-specific preprocessing and anomaly
threshold selection will be documented in subsequent experiments.

## Version Control

Original dataset files are excluded from Git version control.

Only dataset documentation and relevant implementation files
are maintained in this repository.
